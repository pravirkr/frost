// The cutout files (docs/user_guide/cutouts.md describes their contents).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <dmt/common/types.hpp>
#include <fmt/format.h>
#include <highfive/highfive.hpp>
#include <psrio/astro.hpp>
#include <spdlog/spdlog.h>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/common/version.hpp>
#include <frost/output/cutout.hpp>

#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/hdf5_lock.hpp"

namespace frost::output::cutout {
namespace {
/** IEEE binary16 as its bits. */
struct Float16Bits {
    uint16_t bits;
};
static_assert(sizeof(Float16Bits) == 2);
} // namespace
} // namespace frost::output::cutout

namespace HighFive {
// Little-endian binary16, spelled out: HDF5 has a name for it only from 1.14.
// Memory and file use the same type, so libhdf5 copies without converting.
template <>
inline AtomicType<frost::output::cutout::Float16Bits>::AtomicType() {
    _hid = H5Tcopy(H5T_NATIVE_FLOAT);
    const bool made =
        _hid >= 0 && H5Tset_order(_hid, H5T_ORDER_LE) >= 0 &&
        H5Tset_fields(_hid, 15, 10, 5, 0, 10) >= 0 &&
        H5Tset_precision(_hid, 16) >= 0 && H5Tset_offset(_hid, 0) >= 0 &&
        H5Tset_ebias(_hid, 15) >= 0 &&
        H5Tset_norm(_hid, H5T_NORM_IMPLIED) >= 0 &&
        H5Tset_inpad(_hid, H5T_PAD_ZERO) >= 0 && H5Tset_size(_hid, 2) >= 0;
    if (!made) {
        throw std::runtime_error("cannot describe float16 to HDF5");
    }
}
} // namespace HighFive

namespace frost::internal {
std::recursive_mutex& hdf5_mutex() noexcept {
    static std::recursive_mutex mutex;
    return mutex;
}
} // namespace frost::internal

namespace frost::output::cutout {

namespace {

namespace fs = std::filesystem;
using Clock  = std::chrono::steady_clock;

constexpr SizeType kChunk = config::CutoutConfig::kChunk;
// Rows of a /candidates column per chunk.
constexpr SizeType kColumnChunk = 1024;
// Batches between flushes of an open shard to the disk.
constexpr SizeType kFlushBatches = 32;
constexpr SizeType kIdBytes      = 96;
constexpr const char* kSchema    = "frost-cutouts-1.0";

constexpr std::array<const char*, 3> kPlaneNames{
    "data_freq_time", "data_dm_time", "data_freq_time_full"};
constexpr const char* kZeroDmName = "data_zerodm_time";

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

template <typename T>
void attribute(HighFive::File& file, const std::string& name, const T& value) {
    file.createAttribute(name, value);
}

// h5py's Dataset.dims[i].label.
void label_axes(HighFive::DataSet& data, const std::vector<std::string>& axes) {
    data.createAttribute("DIMENSION_LABELS", axes);
}

std::vector<std::string> plane_axes(SizeType plane) {
    return plane == 1 ? std::vector<std::string>{"dm", "time"}
                      : std::vector<std::string>{"time", "frequency"};
}

template <typename T>
HighFive::DataSet write_vector(HighFive::Group& group,
                               const std::string& name,
                               const std::vector<T>& values) {
    auto data =
        group.createDataSet<T>(name, HighFive::DataSpace({values.size()}));
    if (!values.empty()) {
        data.write_raw(values.data());
    }
    return data;
}

// Moves a finished file to its name; both are in one directory.
void publish(const fs::path& tmp, const fs::path& path) {
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        throw std::runtime_error(fmt::format("Cannot rename {} to {}: {}",
                                             tmp.string(), path.string(),
                                             ec.message()));
    }
}

// Where a beam points, in degrees.
struct Pointing {
    explicit Pointing(const CutoutBeam& beam)
        : ra(psrio::astro::ra_to_degrees(beam.src_raj)),
          dec(psrio::astro::dec_to_degrees(beam.src_dej)),
          galactic(galactic_position(ra, dec)) {}
    double ra, dec;
    GalacticPosition galactic;
};

// Fixed-length strings padded with zeros, as numpy's S type.
void write_strings(HighFive::Group& group,
                   const std::string& name,
                   const std::vector<std::string>& values) {
    std::size_t length = 1;
    for (const auto& value : values) {
        length = std::max(length, value.size());
    }
    std::vector<char> text(values.size() * length, '\0');
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::ranges::copy(
            values[i], text.begin() + static_cast<std::ptrdiff_t>(i * length));
    }
    const HighFive::FixedLengthStringType type(
        length, HighFive::StringPadding::NullPadded);
    group.createDataSet(name, HighFive::DataSpace({values.size()}), type)
        .write_raw(text.data(), type);
}

// One row per beam of the observation.
void write_beams(HighFive::File& file, const CutoutObservation& obs) {
    auto group        = file.createGroup("beams");
    const auto column = [&](const std::string& name, auto get) {
        std::vector<std::decay_t<decltype(get(obs.beams.front()))>> values;
        values.reserve(obs.beams.size());
        for (const auto& beam : obs.beams) {
            values.push_back(get(beam));
        }
        if constexpr (std::is_same_v<typename decltype(values)::value_type,
                                     std::string>) {
            write_strings(group, name, values);
        } else {
            write_vector(group, name, values);
        }
    };
    using B = const CutoutBeam&;
    column("beam_id", [](B b) { return static_cast<int32_t>(b.id); });
    column("source_name", [](B b) { return b.source_name; });
    column("rawdatafile", [](B b) { return b.raw_file; });
    column("tstart_mjd", [](B b) { return b.start_mjd; });
    column("src_raj", [](B b) { return b.src_raj; });
    column("src_dej", [](B b) { return b.src_dej; });
    column("ra_deg", [](B b) { return Pointing(b).ra; });
    column("dec_deg", [](B b) { return Pointing(b).dec; });
    column("gl_deg", [](B b) { return Pointing(b).galactic.longitude; });
    column("gb_deg", [](B b) { return Pointing(b).galactic.latitude; });
    column("az_start", [](B b) { return b.az_start; });
    column("za_start", [](B b) { return b.za_start; });
}

// The same of one beam, as attributes of its candidate's file.
void write_beam(HighFive::File& file, const CutoutBeam& beam) {
    const Pointing at(beam);
    attribute(file, "source_name", beam.source_name);
    attribute(file, "rawdatafile", beam.raw_file);
    attribute(file, "src_raj", beam.src_raj);
    attribute(file, "src_dej", beam.src_dej);
    attribute(file, "ra_deg", at.ra);
    attribute(file, "dec_deg", at.dec);
    attribute(file, "gl_deg", at.galactic.longitude);
    attribute(file, "gb_deg", at.galactic.latitude);
    attribute(file, "az_start", beam.az_start);
    attribute(file, "za_start", beam.za_start);
}

// What all candidates share, in every kind of file.
void write_common(HighFive::File& file,
                  const CutoutObservation& obs,
                  const config::CutoutConfig& cfg) {
    attribute(file, "subband_mode", config::to_string(cfg.subband_mode));
    attribute(file, "dmt_span_mode", config::to_string(cfg.dmt_span));
    attribute(file, "dmt_statistic", std::string("snr_z"));
    // Where every plane has its candidate.
    attribute(file, "cand_dm_row", static_cast<uint32_t>(cfg.ndm / 2));
    attribute(file, "cand_time_bin", static_cast<uint32_t>(cfg.ntime / 2));
    attribute(file, "telescope", obs.telescope);
    attribute(file, "telescope_id", obs.telescope_id);
    attribute(file, "machine_id", obs.machine_id);
    attribute(file, "barycentric", obs.barycentric);
    attribute(file, "pulsarcentric", obs.pulsarcentric);
    attribute(file, "nbeams", obs.nbeams);
    attribute(file, "frost_version", std::string(build_info().version));
    attribute(file, "frost_revision", std::string(build_info().revision));
}

void write_geometry(HighFive::File& file, const CutoutObservation& obs) {
    std::vector<double> freqs(obs.nchans);
    for (SizeType c = 0; c < obs.nchans; ++c) {
        freqs[c] = obs.fch1 + (static_cast<double>(c) * obs.foff);
    }
    auto group = file.createGroup("geometry");
    write_vector(group, "chan_freqs_mhz", freqs);
    write_vector(group, "static_kill_mask",
                 obs.static_mask.empty()
                     ? std::vector<uint8_t>(obs.nchans, uint8_t{0})
                     : obs.static_mask);
}

// Centre of the highest channel and the (negative) step of a band of `nchan`
// channels whose top edge is `f_top`.
std::pair<double, double> top_channel(const CutoutObservation& obs,
                                      double f_top) {
    const double step = std::abs(obs.foff);
    return {f_top - (0.5 * step), -step};
}

} // namespace

PlaneLayout::PlaneLayout(const config::CutoutConfig& cfg,
                         bool full_plane,
                         bool has_zerodm)
    : nplanes(full_plane ? 3 : 2),
      cell_bytes(cfg.dtype == config::CutoutDtype::kFloat16 ? 2 : 4),
      plane_cells{cfg.ntime * cfg.nfreq, cfg.ndm * cfg.ntime,
                  full_plane ? cfg.ntime * cfg.nfreq : 0},
      zerodm_cells(has_zerodm ? cfg.ntime : 0) {}

SizeType PlaneLayout::batch_bytes() const noexcept {
    return (plane_cells[0] + plane_cells[1] + plane_cells[2] + zerodm_cells) *
           cell_bytes * kChunk;
}

void PlaneLayout::assign(Batch& batch) const {
    std::byte* at = batch.memory.get();
    for (std::size_t p = 0; p < plane_cells.size(); ++p) {
        batch.planes[p] = at;
        at += plane_cells[p] * cell_bytes * kChunk;
    }
    batch.zerodm = zerodm_cells > 0 ? at : nullptr;
}

namespace {

// The mask timelines of all beams, and what a file needs of them.
class MaskTable {
public:
    MaskTable(SizeType nchans, bool descending)
        : m_nchans(nchans),
          m_descending(descending) {}

    void add(int32_t beam,
             uint32_t epoch,
             int64_t first_sample,
             std::span<const uint8_t> mask) {
        // Bits as numpy.packbits makes them: stored order, 1 = masked.
        std::vector<uint8_t> bits((m_nchans + 7) / 8, 0);
        for (SizeType c = 0; c < m_nchans; ++c) {
            const auto from = m_descending ? m_nchans - 1 - c : c;
            if (mask[from] == 0) {
                bits[c / 8] =
                    static_cast<uint8_t>(bits[c / 8] | (0x80U >> (c % 8U)));
            }
        }
        const std::string key(reinterpret_cast<const char*>(bits.data()),
                              bits.size());
        const std::scoped_lock lock(m_mu);
        auto [it, inserted] = m_mask_index.emplace(key, m_masks.size());
        if (inserted) {
            m_masks.push_back(std::move(bits));
        }
        m_epochs.push_back({.beam  = beam,
                            .epoch = epoch,
                            .first = first_sample,
                            .mask  = it->second});
    }

    // The epochs that `records` span.
    void write(HighFive::File& file, std::span<const Record> records) const {
        // Merge each beam's [epoch_first, epoch_last] spans into sorted
        // disjoint intervals so membership checks are O(log R) instead of O(R).
        std::map<int32_t, std::vector<std::pair<uint32_t, uint32_t>>> spans;
        for (const auto& r : records) {
            spans[r.beam].emplace_back(r.epoch_first, r.epoch_last);
        }
        for (auto& [beam, intervals] : spans) {
            std::ranges::sort(intervals);
            std::size_t out = 0;
            for (const auto& iv : intervals) {
                if (out > 0 && iv.first <= intervals[out - 1].second + 1U) {
                    intervals[out - 1].second =
                        std::max(intervals[out - 1].second, iv.second);
                } else {
                    intervals[out++] = iv;
                }
            }
            intervals.resize(out);
        }
        std::vector<int32_t> beams;
        std::vector<uint32_t> epochs, ids;
        std::vector<uint64_t> starts;
        std::vector<uint8_t> bits;
        std::unordered_map<std::size_t, uint32_t> kept_id;
        const std::scoped_lock lock(m_mu);
        for (const auto& e : m_epochs) {
            const auto sp = spans.find(e.beam);
            if (sp == spans.end()) {
                continue;
            }
            const auto& ivs = sp->second;
            const auto it   = std::ranges::upper_bound(
                ivs, e.epoch, {}, &std::pair<uint32_t, uint32_t>::first);
            if (it == ivs.begin() || e.epoch > std::prev(it)->second) {
                continue;
            }
            auto [id_it, added] =
                kept_id.emplace(e.mask, static_cast<uint32_t>(kept_id.size()));
            if (added) {
                bits.insert(bits.end(), m_masks[e.mask].begin(),
                            m_masks[e.mask].end());
            }
            beams.push_back(e.beam);
            epochs.push_back(e.epoch);
            starts.push_back(static_cast<uint64_t>(e.first));
            ids.push_back(id_it->second);
        }
        auto group = file.createGroup("masks");
        auto masks = group.createDataSet<uint8_t>(
            "dynamic_masks",
            HighFive::DataSpace({kept_id.size(), (m_nchans + 7) / 8}));
        if (!bits.empty()) {
            masks.write_raw(bits.data());
        }
        write_vector(group, "gulp_beam_id", beams);
        write_vector(group, "gulp_epoch", epochs);
        write_vector(group, "gulp_start_sample", starts);
        write_vector(group, "gulp_mask_id", ids);
    }

private:
    struct Epoch {
        int32_t beam     = 0;
        uint32_t epoch   = 0;
        int64_t first    = 0;
        std::size_t mask = 0;
    };
    SizeType m_nchans;
    bool m_descending;
    mutable std::mutex m_mu;
    std::vector<Epoch> m_epochs;
    std::vector<std::vector<uint8_t>> m_masks;
    std::unordered_map<std::string, std::size_t> m_mask_index;
};

// One consolidated file while it is being written. Construct, use and destroy
// it under the HDF5 lock.
class Shard {
public:
    Shard(fs::path path,
          const config::CutoutConfig& cfg,
          const CutoutObservation& obs,
          const PlaneLayout& layout)
        : m_path(std::move(path)),
          m_tmp(m_path.string() + ".tmp"),
          m_capacity(cfg.shard_size),
          m_obs(obs),
          m_layout(layout),
          m_file(m_tmp.string(), HighFive::File::Truncate) {
        write_header(cfg);
        // Whole chunks are written straight from the batch: no chunk cache.
        HighFive::DataSetAccessProps access;
        access.add(HighFive::Caching(1, 0, 1.0));
        const std::array<std::array<SizeType, 2>, 3> shapes{
            {{cfg.ntime, cfg.nfreq},
             {cfg.ndm, cfg.ntime},
             {cfg.ntime, cfg.nfreq}}};
        for (std::size_t p = 0; p < layout.nplanes; ++p) {
            const auto rows = shapes[p][0];
            const auto cols = shapes[p][1];
            HighFive::DataSetCreateProps create;
            create.add(
                HighFive::Chunking(std::vector<hsize_t>{kChunk, rows, cols}));
            const HighFive::DataSpace space({m_capacity, rows, cols});
            m_planes.push_back(
                layout.cell_bytes == 2
                    ? m_file.createDataSet<Float16Bits>(kPlaneNames[p], space,
                                                        create, access)
                    : m_file.createDataSet<float>(kPlaneNames[p], space, create,
                                                  access));
            auto axes = plane_axes(p);
            axes.insert(axes.begin(), "candidate");
            label_axes(m_planes.back(), axes);
        }
        if (layout.zerodm_cells > 0) {
            HighFive::DataSetCreateProps create;
            create.add(HighFive::Chunking(
                std::vector<hsize_t>{kChunk, layout.zerodm_cells}));
            const HighFive::DataSpace space({m_capacity, layout.zerodm_cells});
            m_zerodm = layout.cell_bytes == 2
                           ? m_file.createDataSet<Float16Bits>(
                                 kZeroDmName, space, create, access)
                           : m_file.createDataSet<float>(kZeroDmName, space,
                                                         create, access);
            label_axes(*m_zerodm, {"candidate", "time"});
        }
        m_file.createGroup("candidates");
        write_beams(m_file, obs);
        write_geometry(m_file, obs);
    }

    [[nodiscard]] SizeType rows() const noexcept { return m_records.size(); }
    [[nodiscard]] bool full() const noexcept { return rows() == m_capacity; }
    [[nodiscard]] const fs::path& path() const noexcept { return m_path; }

    void append(const Batch& batch) {
        const auto first = rows();
        const auto count = batch.records.size();
        for (std::size_t p = 0; p < m_planes.size(); ++p) {
            const auto dims  = m_planes[p].getDimensions();
            const auto bytes = m_layout.plane_cells[p] * m_layout.cell_bytes;
            // Always a whole chunk; close() cuts the blank rows off.
            std::memset(batch.planes[p] + (count * bytes), 0,
                        (kChunk - count) * bytes);
            auto rows_of =
                m_planes[p].select({first, 0, 0}, {kChunk, dims[1], dims[2]});
            if (m_layout.cell_bytes == 2) {
                rows_of.write_raw(
                    reinterpret_cast<const Float16Bits*>(batch.planes[p]));
            } else {
                rows_of.write_raw(
                    reinterpret_cast<const float*>(batch.planes[p]));
            }
        }
        if (m_zerodm) {
            const auto bytes = m_layout.zerodm_cells * m_layout.cell_bytes;
            std::memset(batch.zerodm + (count * bytes), 0,
                        (kChunk - count) * bytes);
            auto rows_of =
                m_zerodm->select({first, 0}, {kChunk, m_layout.zerodm_cells});
            if (m_layout.cell_bytes == 2) {
                rows_of.write_raw(
                    reinterpret_cast<const Float16Bits*>(batch.zerodm));
            } else {
                rows_of.write_raw(reinterpret_cast<const float*>(batch.zerodm));
            }
        }
        m_records.insert(m_records.end(), batch.records.begin(),
                         batch.records.end());
        if (++m_batches % kFlushBatches == 0) {
            write_columns();
            m_file.flush();
        }
    }

    void close(const MaskTable& masks) {
        write_columns();
        masks.write(m_file, m_records);
        for (auto& plane : m_planes) {
            auto dims = plane.getDimensions();
            dims[0]   = rows();
            plane.resize(dims);
        }
        if (m_zerodm) {
            m_zerodm->resize({rows(), m_layout.zerodm_cells});
        }
        const auto columns = m_file.getGroup("candidates");
        for (const auto& name : columns.listObjectNames()) {
            columns.getDataSet(name).resize({rows()});
        }
        m_file.flush();
    }

private:
    void write_header(const config::CutoutConfig& cfg) {
        const double f_low = std::min(
            m_obs.fch1,
            m_obs.fch1 + (static_cast<double>(m_obs.nchans - 1) * m_obs.foff));
        const double f_top =
            f_low +
            ((static_cast<double>(m_obs.nchans) - 0.5) * std::abs(m_obs.foff));
        const auto [fch1, foff] = top_channel(m_obs, f_top);
        attribute(m_file, "schema_version", std::string(kSchema));
        attribute(m_file, "layout", std::string("consolidated"));
        write_common(m_file, m_obs, cfg);
        attribute(m_file, "fch1_raw_mhz", m_obs.fch1);
        attribute(m_file, "foff_raw_mhz", m_obs.foff);
        attribute(m_file, "fch1_mhz", fch1);
        attribute(m_file, "foff_mhz", foff);
        attribute(m_file, "nchans_raw", static_cast<uint32_t>(m_obs.nchans));
        attribute(m_file, "tsamp_raw_s", m_obs.tsamp);
        attribute(m_file, "coherent_dm", m_obs.coherent_dm);
        attribute(m_file, "disp_const", dmt::kDispConst);
        attribute(m_file, "n_valid", uint64_t{0});
    }

    // One column of /candidates, for the rows not written yet.
    template <typename T, typename Get>
    void column(HighFive::Group& group, const std::string& name, Get get) {
        std::vector<T> values;
        values.reserve(rows() - m_written);
        for (SizeType i = m_written; i < rows(); ++i) {
            values.push_back(static_cast<T>(get(m_records[i])));
        }
        if (!group.exist(name)) {
            HighFive::DataSetCreateProps create;
            create.add(HighFive::Chunking(
                std::vector<hsize_t>{std::min(kColumnChunk, m_capacity)}));
            group.createDataSet<T>(name, HighFive::DataSpace({m_capacity}),
                                   create);
        }
        group.getDataSet(name)
            .select({m_written}, {values.size()})
            .write_raw(values.data());
    }

    void write_ids(HighFive::Group& group) {
        const HighFive::FixedLengthStringType type(
            kIdBytes, HighFive::StringPadding::NullPadded);
        std::vector<char> text((rows() - m_written) * kIdBytes, '\0');
        for (SizeType i = m_written; i < rows(); ++i) {
            const auto& id = m_records[i].id;
            std::memcpy(text.data() + ((i - m_written) * kIdBytes), id.data(),
                        std::min(id.size(), kIdBytes - 1));
        }
        if (!group.exist("cand_id")) {
            HighFive::DataSetCreateProps create;
            create.add(HighFive::Chunking(
                std::vector<hsize_t>{std::min(kColumnChunk, m_capacity)}));
            group.createDataSet("cand_id", HighFive::DataSpace({m_capacity}),
                                type, create);
        }
        group.getDataSet("cand_id")
            .select({m_written}, {rows() - m_written})
            .write_raw(text.data(), type);
    }

    void write_columns() {
        if (m_written == rows()) {
            return;
        }
        auto g  = m_file.getGroup("candidates");
        using R = const Record&;
        column<uint64_t>(g, "cand_uid", [](R r) { return r.uid; });
        column<uint64_t>(g, "source_row_idx", [](R r) { return r.source_row; });
        write_ids(g);
        column<int32_t>(g, "beam_id", [](R r) { return r.beam; });
        // The .cand columns.
        const auto best = [](R r) { return r.giant.strongest_location(); };
        const double dt = m_obs.tsamp;
        column<float>(g, "snr", [](R r) { return r.giant.snr; });
        column<float>(g, "snr_best", [](R r) { return r.giant.best_snr(); });
        column<uint64_t>(g, "samp_idx", [](R r) { return r.giant.samp_idx; });
        column<uint64_t>(g, "samp_idx_best",
                         [&](R r) { return best(r).samp_idx; });
        column<double>(g, "time_s", [&](R r) {
            return static_cast<double>(r.giant.samp_idx) * dt;
        });
        column<double>(g, "time_best_s", [&](R r) {
            return static_cast<double>(best(r).samp_idx) * dt;
        });
        column<uint32_t>(g, "filter_idx",
                         [](R r) { return r.giant.filter_idx; });
        column<uint32_t>(g, "dm_idx", [](R r) { return r.giant.dm_idx; });
        column<double>(g, "dm", [](R r) { return r.giant.dm; });
        column<double>(g, "dm_best", [&](R r) { return best(r).dm; });
        column<uint32_t>(g, "members", [](R r) { return r.giant.members; });
        column<uint64_t>(g, "begin", [](R r) { return r.giant.begin; });
        column<uint64_t>(g, "end", [](R r) { return r.giant.end; });
        column<double>(g, "f_low", [](R r) { return r.giant.f_low; });
        column<double>(g, "f_high", [](R r) { return r.giant.f_high; });
        column<uint32_t>(g, "chan_begin",
                         [](R r) { return r.giant.chan_begin; });
        column<uint32_t>(g, "chan_end", [](R r) { return r.giant.chan_end; });
        column<uint32_t>(g, "chan_begin_best", [](R r) {
            return r.giant.has_best_extent() ? r.giant.best_chan_begin
                                             : r.giant.chan_begin;
        });
        column<uint32_t>(g, "chan_end_best", [](R r) {
            return r.giant.has_best_extent() ? r.giant.best_chan_end
                                             : r.giant.chan_end;
        });
        column<uint32_t>(g, "n_extents", [](R r) { return r.giant.n_extents; });
        column<uint32_t>(g, "width_best",
                         [&](R r) { return best(r).filter_width; });
        column<double>(g, "f_low_best", [&](R r) { return best(r).f_low; });
        column<double>(g, "f_high_best", [&](R r) { return best(r).f_high; });
        column<uint8_t>(g, "subband_level",
                        [](R r) { return r.subband_level; });
        // Of the cutout.
        column<double>(g, "tcand_s", [](R r) { return r.top_seconds; });
        column<double>(g, "mjd_top", [](R r) { return r.top_mjd; });
        column<uint32_t>(g, "tfactor_ft", [](R r) { return r.tfactor_ft; });
        column<uint32_t>(g, "tfactor_dmt", [](R r) { return r.tfactor_dmt; });
        column<double>(g, "tsamp_ft_out_s",
                       [&](R r) { return dt * r.tfactor_ft; });
        column<double>(g, "tsamp_dmt_out_s",
                       [&](R r) { return dt * r.tfactor_dmt; });
        column<double>(g, "dm_min", [](R r) { return r.dm_first; });
        column<double>(g, "dm_max", [](R r) { return r.dm_last; });
        column<double>(g, "dm_pivot_mhz", [](R r) { return r.dm_pivot_mhz; });
        column<uint8_t>(g, "dmt_extrapolated",
                        [](R r) { return r.extrapolated; });
        column<float>(g, "masked_frac", [](R r) { return r.masked_fraction; });
        column<uint32_t>(g, "saturated_samples", [](R r) { return r.clipped; });
        column<uint32_t>(g, "mask_epoch_begin",
                         [](R r) { return r.epoch_first; });
        column<uint32_t>(g, "mask_epoch_end", [](R r) { return r.epoch_last; });
        m_written = rows();
        m_file.getAttribute("n_valid").write(static_cast<uint64_t>(m_written));
    }

    fs::path m_path, m_tmp;
    SizeType m_capacity;
    const CutoutObservation& m_obs;
    const PlaneLayout& m_layout;
    HighFive::File m_file;
    std::vector<HighFive::DataSet> m_planes;
    std::optional<HighFive::DataSet> m_zerodm;
    std::vector<Record> m_records;
    SizeType m_written = 0; // rows of the columns on file
    SizeType m_batches = 0;
};

} // namespace

class Writer::Impl {
public:
    Impl(const config::CutoutConfig& cfg,
         CutoutObservation obs,
         std::string directory,
         std::string prefix,
         bool full_plane,
         bool async,
         SizeType nbatches,
         Allocate allocate)
        : m_cfg(cfg),
          m_obs(std::move(obs)),
          m_axis(m_obs.nchans, m_obs.fch1, m_obs.foff, m_obs.tsamp),
          m_dir(std::move(directory)),
          m_prefix(std::move(prefix)),
          m_layout(cfg, full_plane, m_obs.has_zerodm),
          m_masks(m_obs.nchans, m_obs.foff < 0.0),
          m_batches(async ? std::max<SizeType>(nbatches, 1) : 1) {
        std::error_code ec;
        fs::create_directories(m_dir, ec);
        if (ec) {
            throw std::runtime_error(
                fmt::format("Cannot create cutout directory {}: {}",
                            m_dir.string(), ec.message()));
        }
        for (auto& batch : m_batches) {
            batch.memory = allocate(m_layout.batch_bytes());
            m_layout.assign(batch);
            m_free.push_back(&batch);
        }
        if (async) {
            m_thread = std::thread([this] { run(); });
        }
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;
    ~Impl() {
        stop();
        try {
            // A run that did not finish: the file keeps its temporary name.
            const std::scoped_lock lock(internal::hdf5_mutex());
            m_shard.reset();
        } catch (...) { // NOLINT(bugprone-empty-catch): nothing left to do
        }
    }

    Batch* acquire(bool wait) {
        std::unique_lock<std::mutex> lock(m_mu);
        if (wait) {
            m_cv.wait(lock, [&] { return m_error || !m_free.empty(); });
        }
        rethrow();
        if (m_free.empty()) {
            return nullptr;
        }
        auto* batch = m_free.front();
        m_free.pop_front();
        batch->records.clear();
        return batch;
    }

    void submit(Batch* batch) {
        if (!m_thread.joinable()) {
            // Free again also when writing fails, or the next acquire()
            // would wait for ever.
            m_free.push_back(batch);
            if (!batch->records.empty()) {
                write(*batch);
            }
            return;
        }
        const std::scoped_lock lock(m_mu);
        rethrow();
        m_queue.push_back(batch);
        m_cv.notify_all();
    }

    void add_epoch(int32_t beam,
                   uint32_t epoch,
                   int64_t first_sample,
                   std::span<const uint8_t> mask) {
        m_masks.add(beam, epoch, first_sample, mask);
    }

    void finish() {
        stop();
        {
            const std::scoped_lock lock(m_mu);
            rethrow();
        }
        if (m_shard) {
            const auto t = Clock::now();
            close_shard();
            const std::scoped_lock lock(m_mu);
            m_stats.seconds += seconds_since(t);
        }
        // Files of an earlier run with more shards would be taken for ours.
        if (m_cfg.layout == config::CutoutLayout::kConsolidated &&
            fs::exists(shard_path(m_next_shard))) {
            spdlog::warn("{} is from an earlier run; {} lists the files of "
                         "this one",
                         shard_path(m_next_shard).string(),
                         manifest_path().string());
        }
    }

    [[nodiscard]] WriterStats stats() const {
        const std::scoped_lock lock(m_mu);
        return m_stats;
    }
    [[nodiscard]] const PlaneLayout& layout() const noexcept {
        return m_layout;
    }

private:
    // Call with m_mu held.
    void rethrow() const {
        if (m_error) {
            std::rethrow_exception(m_error);
        }
    }

    void stop() {
        {
            const std::scoped_lock lock(m_mu);
            m_stop = true;
            m_cv.notify_all();
        }
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

    void run() {
        while (true) {
            Batch* batch = nullptr;
            {
                std::unique_lock<std::mutex> lock(m_mu);
                m_cv.wait(lock, [&] { return m_stop || !m_queue.empty(); });
                if (m_queue.empty()) {
                    return;
                }
                batch = m_queue.front();
                m_queue.pop_front();
            }
            std::exception_ptr error;
            try {
                if (!batch->records.empty()) {
                    write(*batch);
                }
            } catch (...) {
                error = std::current_exception();
            }
            const std::scoped_lock lock(m_mu);
            m_free.push_back(batch);
            if (error) {
                m_error = error;
                m_queue.clear();
            }
            m_cv.notify_all();
            if (error) {
                return;
            }
        }
    }

    void write(const Batch& batch) {
        const auto t = Clock::now();
        if (m_cfg.layout == config::CutoutLayout::kPerCandidate) {
            for (SizeType i = 0; i < batch.records.size(); ++i) {
                write_candidate(batch, i);
            }
        } else {
            {
                const std::scoped_lock lock(internal::hdf5_mutex());
                if (!m_shard) {
                    m_shard.emplace(shard_path(m_next_shard), m_cfg, m_obs,
                                    m_layout);
                }
                m_shard->append(batch);
            }
            // Renames and lists the file without the lock.
            if (m_shard->full()) {
                close_shard();
            }
        }
        const std::scoped_lock lock(m_mu);
        m_stats.written += batch.records.size();
        m_stats.seconds += seconds_since(t);
    }

    [[nodiscard]] fs::path shard_path(SizeType index) const {
        return m_dir / fmt::format("{}_cutouts_{:04d}.h5", m_prefix, index);
    }
    [[nodiscard]] fs::path manifest_path() const {
        return m_dir / fmt::format("{}_cutouts.manifest", m_prefix);
    }

    void close_shard() {
        const auto path = m_shard->path();
        const auto tmp  = fs::path(path.string() + ".tmp");
        const auto rows = m_shard->rows();
        {
            const std::scoped_lock lock(internal::hdf5_mutex());
            m_shard->close(m_masks);
            m_shard.reset();
            // Read it back before it gets its name.
            const HighFive::File check(tmp.string(), HighFive::File::ReadOnly);
            uint64_t valid = 0;
            check.getAttribute("n_valid").read(valid);
            if (valid != rows ||
                check.getDataSet(kPlaneNames[0]).getDimensions()[0] != rows) {
                throw std::runtime_error(
                    fmt::format("Cutout file {} is damaged", tmp.string()));
            }
        }
        publish(tmp, path);
        ++m_next_shard;
        m_manifest += fmt::format("{}\t{}\n", path.filename().string(), rows);
        const auto list     = manifest_path();
        const auto list_tmp = fs::path(list.string() + ".tmp");
        std::ofstream out(list_tmp);
        out << "# file\tcandidates\n" << m_manifest;
        out.close();
        if (!out) {
            throw std::runtime_error(
                fmt::format("Cannot write {}", list_tmp.string()));
        }
        publish(list_tmp, list);
        const std::scoped_lock lock(m_mu);
        ++m_stats.files;
    }

    void write_candidate(const Batch& batch, SizeType index) {
        const auto& r   = batch.records[index];
        const auto path = m_dir / (r.id + ".h5");
        const auto tmp  = fs::path(path.string() + ".tmp");
        const auto best = r.giant.strongest_location();
        const auto& own = m_obs.beam(r.beam);
        {
            const std::scoped_lock lock(internal::hdf5_mutex());
            HighFive::File file(tmp.string(), HighFive::File::Truncate);
            const bool whole =
                m_cfg.subband_mode == config::CutoutSubbandMode::kFull;
            const auto [lo, hi] =
                whole ? std::pair<SizeType, SizeType>{0, m_obs.nchans}
                      : best_channels(r.giant, m_axis);
            const auto [fch1, foff] = top_channel(m_obs, m_axis.edge(hi));
            // As `your` writes them.
            attribute(file, "cand_id", r.id);
            attribute(file, "fch1", fch1);
            attribute(file, "foff", foff);
            attribute(file, "nchans", static_cast<int64_t>(hi - lo));
            attribute(file, "tsamp", m_obs.tsamp);
            attribute(file, "tstart", own.start_mjd);
            attribute(file, "tcand", r.band_seconds);
            attribute(file, "dm", best.dm);
            attribute(file, "dm_opt", -1.0); // not optimised
            attribute(file, "snr", static_cast<double>(r.giant.best_snr()));
            attribute(file, "snr_opt", -1.0);
            attribute(file, "width", static_cast<int64_t>(best.filter_width));
            attribute(file, "ibeam", r.beam);
            write_beam(file, own);
            write_common(file, m_obs, m_cfg);
            attribute(file, "schema_version", std::string(kSchema));
            attribute(file, "layout", std::string("per-candidate"));
            attribute(file, "mjd_top", r.top_mjd);
            attribute(file, "samp_idx_best",
                      static_cast<uint64_t>(best.samp_idx));
            attribute(file, "source_row_idx", r.source_row);
            attribute(file, "tsamp_ft_out_s", m_obs.tsamp * r.tfactor_ft);
            attribute(file, "tsamp_dmt_out_s", m_obs.tsamp * r.tfactor_dmt);
            attribute(file, "dm_min", r.dm_first);
            attribute(file, "dm_max", r.dm_last);
            attribute(file, "dm_pivot_mhz", r.dm_pivot_mhz);
            attribute(file, "dmt_extrapolated", r.extrapolated);
            attribute(file, "masked_frac", r.masked_fraction);
            const std::array<std::array<SizeType, 2>, 3> shapes{
                {{m_cfg.ntime, m_cfg.nfreq},
                 {m_cfg.ndm, m_cfg.ntime},
                 {m_cfg.ntime, m_cfg.nfreq}}};
            for (std::size_t p = 0; p < m_layout.nplanes; ++p) {
                const HighFive::DataSpace space({shapes[p][0], shapes[p][1]});
                const std::byte* from =
                    batch.planes[p] +
                    (index * m_layout.plane_cells[p] * m_layout.cell_bytes);
                if (m_layout.cell_bytes == 2) {
                    auto data =
                        file.createDataSet<Float16Bits>(kPlaneNames[p], space);
                    data.write_raw(reinterpret_cast<const Float16Bits*>(from));
                    label_axes(data, plane_axes(p));
                } else {
                    auto data =
                        file.createDataSet<float>(kPlaneNames[p], space);
                    data.write_raw(reinterpret_cast<const float*>(from));
                    label_axes(data, plane_axes(p));
                }
            }
            if (m_layout.zerodm_cells > 0) {
                const HighFive::DataSpace space({m_layout.zerodm_cells});
                const std::byte* from =
                    batch.zerodm +
                    (index * m_layout.zerodm_cells * m_layout.cell_bytes);
                if (m_layout.cell_bytes == 2) {
                    auto data =
                        file.createDataSet<Float16Bits>(kZeroDmName, space);
                    data.write_raw(reinterpret_cast<const Float16Bits*>(from));
                    label_axes(data, {"time"});
                } else {
                    auto data = file.createDataSet<float>(kZeroDmName, space);
                    data.write_raw(reinterpret_cast<const float*>(from));
                    label_axes(data, {"time"});
                }
            }
            write_geometry(file, m_obs);
        }
        publish(tmp, path);
        const std::scoped_lock lock(m_mu);
        ++m_stats.files;
    }

    config::CutoutConfig m_cfg;
    CutoutObservation m_obs;
    Axis m_axis;
    fs::path m_dir;
    std::string m_prefix;
    PlaneLayout m_layout;
    MaskTable m_masks;
    std::vector<Batch> m_batches;

    // The writing thread's (the caller's without one).
    std::optional<Shard> m_shard;
    SizeType m_next_shard = 0;
    std::string m_manifest;

    mutable std::mutex m_mu;
    std::condition_variable m_cv;
    std::deque<Batch*> m_free, m_queue;
    std::exception_ptr m_error;
    WriterStats m_stats;
    bool m_stop = false;
    std::thread m_thread;
};

Writer::Writer(const config::CutoutConfig& cfg,
               CutoutObservation obs,
               std::string directory,
               std::string prefix,
               bool full_plane,
               bool async,
               SizeType nbatches,
               Allocate allocate)
    : m_impl(std::make_unique<Impl>(cfg,
                                    std::move(obs),
                                    std::move(directory),
                                    std::move(prefix),
                                    full_plane,
                                    async,
                                    nbatches,
                                    allocate)) {}
Writer::~Writer() = default;
Batch* Writer::acquire(bool wait) { return m_impl->acquire(wait); }
void Writer::submit(Batch* batch) { m_impl->submit(batch); }
void Writer::add_epoch(int32_t beam,
                       uint32_t epoch,
                       int64_t first_sample,
                       std::span<const uint8_t> mask) {
    m_impl->add_epoch(beam, epoch, first_sample, mask);
}
void Writer::finish() { m_impl->finish(); }
WriterStats Writer::stats() const { return m_impl->stats(); }
const PlaneLayout& Writer::layout() const noexcept { return m_impl->layout(); }

} // namespace frost::output::cutout
