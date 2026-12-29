// `frost cutout`: reads candidate files and cuts the candidates out of the
// recording in one pass.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <dmt/common/backend.hpp>
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <toml++/toml.h>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>
#include <frost/common/policies.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/prepare/rfi.hpp>
#include <frost/search/candidate.hpp>

#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/engine_config.hpp"
#include "lib/internal/prefetch.hpp"
#include "lib/internal/psrfits_raw.hpp"
#include "lib/internal/rfi_shared.hpp"
#ifdef FROST_ENABLE_GPU
#include "lib/internal/device.hpp"
#endif

namespace frost::output {

namespace {

using Clock = std::chrono::steady_clock;

constexpr SizeType kColumns = 23;
constexpr SizeType kMiB     = SizeType{1} << 20U;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// One row of a `.cand` file, by column (cand_writer.cpp writes them).
class Row {
public:
    Row(std::string_view line, std::string where) : m_where(std::move(where)) {
        while (true) {
            const auto tab = line.find('\t');
            if (m_count < kColumns) {
                m_fields[m_count] = line.substr(0, tab);
            }
            ++m_count;
            if (tab == std::string_view::npos) {
                break;
            }
            line.remove_prefix(tab + 1);
        }
        if (m_count != kColumns) {
            throw std::invalid_argument(fmt::format(
                "{}: {} columns, expected {}", m_where, m_count, kColumns));
        }
    }

    template <typename T> [[nodiscard]] T get(SizeType column) const {
        const auto text = m_fields[column];
        T value         = 0;
        const auto* end = text.data() + text.size();
        // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): `end` bounds it
        const auto [at, ec] = std::from_chars(text.data(), end, value);
        // NOLINTNEXTLINE(misc-const-correctness): reassigned for floats
        bool good = ec == std::errc{} && at == end && !text.empty();
        if constexpr (std::is_floating_point_v<T>) {
            good = good && is_finite(value);
        }
        if (!good) {
            throw std::invalid_argument(
                fmt::format("{}: column {} is not a number: '{}'", m_where,
                            column + 1, text));
        }
        return value;
    }

    [[noreturn]] void refuse(std::string_view why) const {
        throw std::invalid_argument(fmt::format("{}: {}", m_where, why));
    }

private:
    std::string m_where;
    std::array<std::string_view, kColumns> m_fields;
    SizeType m_count = 0;
};

search::Giant parse_row(const Row& row) {
    search::Giant g;
    g.snr             = row.get<float>(0);
    g.samp_idx        = row.get<SizeType>(1);
    g.filter_idx      = row.get<SizeType>(3);
    g.dm_idx          = row.get<SizeType>(4);
    g.dm              = row.get<double>(5);
    g.members         = row.get<SizeType>(6);
    g.begin           = row.get<SizeType>(7);
    g.end             = row.get<SizeType>(8);
    g.f_low           = row.get<float>(9);
    g.f_high          = row.get<float>(10);
    g.chan_begin      = row.get<SizeType>(11);
    g.chan_end        = row.get<SizeType>(12);
    g.snr_best        = row.get<float>(13);
    g.best_chan_begin = row.get<SizeType>(14);
    g.best_chan_end   = row.get<SizeType>(15);
    g.n_extents       = row.get<SizeType>(16);
    g.location_best   = search::CandidateLocation{
        .samp_idx     = row.get<SizeType>(17),
        .dm           = row.get<double>(19),
        .filter_width = row.get<SizeType>(20),
        .f_low        = row.get<float>(21),
        .f_high       = row.get<float>(22),
    };
    const auto& best = *g.location_best;
    if (g.chan_end < g.chan_begin || g.best_chan_end < g.best_chan_begin) {
        row.refuse("a channel range ends before it starts");
    }
    if (best.filter_width == 0 || best.filter_width > (SizeType{1} << 30U)) {
        row.refuse("width_best is out of range");
    }
    if (best.dm < 0.0) {
        row.refuse("dm_best is negative");
    }
    return g;
}

// What the pass over the file reads and keeps at one gulp length.
struct Pass {
    std::vector<SizeType> starts; // first sample of each gulp, ascending
    cutout::RingCapacity capacity{};
};

Pass plan_pass(std::span<const cutout::Geometry> geometries,
               SizeType gulp,
               SizeType nsamps) {
    Pass out;
    std::vector<uint8_t> wanted((nsamps + gulp - 1) / gulp, 0);
    for (const auto& g : geometries) {
        const auto clip = [&](int64_t sample) {
            return static_cast<SizeType>(std::clamp<int64_t>(
                sample, 0, static_cast<int64_t>(nsamps) - 1));
        };
        const auto first = clip(g.samples.first) / gulp;
        const auto last  = clip(g.samples.last - 1) / gulp;
        std::fill(wanted.begin() + static_cast<std::ptrdiff_t>(first),
                  wanted.begin() + static_cast<std::ptrdiff_t>(last) + 1,
                  uint8_t{1});
        // Cut out when its last gulp is in.
        const auto end =
            static_cast<int64_t>(std::min(nsamps, (last + 1) * gulp));
        for (int level = 0; level < cutout::kLevels; ++level) {
            const auto at    = static_cast<std::size_t>(level);
            const auto& need = g.need[at];
            if (need.empty()) {
                continue;
            }
            const auto factor = cutout::level_factor(level);
            const auto from   = std::max<int64_t>(need.first, 0) / factor;
            const auto until  = (end + factor - 1) / factor;
            out.capacity[at]  = std::max(
                out.capacity[at],
                static_cast<SizeType>(std::max<int64_t>(until - from, 1)));
        }
    }
    // A last gulp too short to be calibrated by itself uses the calibration
    // of the one before (RFICleaner).
    const auto tail = nsamps % gulp;
    if (wanted.size() > 1 && wanted.back() != 0 && tail > 0 &&
        tail < prepare::rfi::detail::kMinBlockSamps) {
        wanted[wanted.size() - 2] = 1;
    }
    for (std::size_t k = 0; k < wanted.size(); ++k) {
        if (wanted[k] != 0) {
            out.starts.push_back(k * gulp);
        }
    }
    out.capacity = cutout::round_capacity(out.capacity, gulp);
    return out;
}

// Working memory of a pass in the selected pool.
SizeType pass_bytes(const config::PipelineConfig& cfg,
                    const psrio::BlockSource& source,
                    const Pass& pass,
                    bool full_plane) {
    const auto nchans = static_cast<SizeType>(source.nchans());
    const auto ring = cutout::ring_bytes(pass.capacity, nchans, sizeof(float));
    // Input and RFI only: nothing is searched, and the cutouts are below.
    auto reading                          = cfg;
    reading.cutout.enabled                = false;
    reading.search.max_candidates         = 1;
    reading.search.max_pending_candidates = 1;
    const auto own =
        pipeline::engine::own_memory_bytes(reading, source, cfg.nsamps_gulp);
    const cutout::PlaneLayout layout(cfg.cutout, full_plane);
    const auto work =
        cfg.dedisp.device == dmt::Backend::kCPU
            ? 3 * layout.batch_bytes()
            : cutout::device_work_bytes(cfg.cutout, nchans, full_plane);
    return own + ring + work;
}

double to_gib(SizeType bytes) {
    return static_cast<double>(bytes) / 1073741824.0;
}

// Plans the pass, with a shorter gulp when the default one needs more memory
// than there is.
Pass fit_pass(config::PipelineConfig& cfg,
              const psrio::BlockSource& source,
              std::span<const cutout::Geometry> geometries,
              SizeType nsamps,
              bool full_plane,
              bool gulp_is_default) {
    const auto pool = pipeline::engine::memory_pool_bytes(cfg);
    const auto room = pool - (pool / 10);
    // Channel statistics need a few windows per gulp.
    const auto shortest = std::max<SizeType>(
        16384,
        static_cast<SizeType>(std::ceil(
            4.0 * static_cast<double>(cfg.baseline_length) / source.tsamp())));
    while (true) {
        auto pass        = plan_pass(geometries, cfg.nsamps_gulp, nsamps);
        const auto bytes = pass_bytes(cfg, source, pass, full_plane);
        spdlog::debug("Cutouts at nsamps_gulp {}: {} gulps, {:.2f} GiB",
                      cfg.nsamps_gulp, pass.starts.size(), to_gib(bytes));
        if (pool == 0 || bytes <= room) {
            return pass;
        }
        const auto next = cfg.nsamps_gulp / 2048 * 1024;
        if (!gulp_is_default || next < shortest) {
            throw std::runtime_error(fmt::format(
                "cutouts need about {:.1f} GiB at nsamps_gulp {} and {:.1f} "
                "GiB are available; set a shorter --nsamps-gulp, or cut out "
                "the highest DMs on their own (--cutout-dm-min, "
                "--cutout-dm-max)",
                to_gib(bytes), cfg.nsamps_gulp, to_gib(room)));
        }
        cfg.nsamps_gulp = next;
    }
}

config::PipelineConfig offline_config(config::PipelineConfig cfg) {
    auto& cut = cfg.cutout;
    if (cut.output_dir.empty()) {
        cut.output_dir = cfg.output.output_dir;
    }
    // Limits of a running search. Nothing is searched here, and the full
    // float waterfall is what is cut out.
    cut.max_per_gulp           = 0;
    cut.ring_mib               = 0;
    cfg.search.waterfall_nbits = 32;
    cfg.search.boxcar_max      = 1;
    cfg.validate();
    pipeline::engine::clamp_gpu_threads(cfg.dedisp);
    return cfg;
}

// Reads, cleans and stores one gulp after another.
class CleanReader {
public:
    CleanReader(const config::PipelineConfig& cfg,
                psrio::BlockSource& source,
                std::vector<SizeType> starts)
        : m_block(cfg.nsamps_gulp),
          m_stride(source.bytes_per_sample()),
          m_descending(source.foff() < 0.0),
          m_starts(starts) {
        const auto layout = pipeline::rfi_block_layout(source, m_block);
        const auto exec   = pipeline::engine::execution(cfg.dedisp);
#ifdef FROST_ENABLE_GPU
        if (exec.backend != dmt::Backend::kCPU) {
            m_queue.emplace(exec.backend, exec.device);
            m_device_rfi.emplace(exec.backend, exec.device, cfg.rfi, layout,
                                 cfg.baseline_length, false);
            if (const auto raw = pipeline::detail::psrfits_raw_layout(source)) {
                m_raw.emplace(source, exec.backend, exec.device, *raw, m_block,
                              m_device_rfi->input_float_buffer(m_block),
                              cfg.async_io, std::move(starts));
                return;
            }
        } else
#endif
        {
            m_rfi.emplace(cfg.rfi, layout, cfg.baseline_length);
        }
        const int io_threads =
            pipeline::detail::is_psrfits_source(source) ? 1 : exec.nthreads;
        m_prefetch.emplace(source, m_block, m_stride, cfg.async_io, io_threads,
                           std::move(starts));
    }

    // Stores the next gulp in `ring`; false when none is left.
    bool advance(CutoutRing& ring,
                 [[maybe_unused]] cutout::DeviceEngine* engine,
                 CutoutStats& stats) {
        if (m_next == m_starts.size()) {
            return false;
        }
        const auto start = m_starts[m_next++];
        // Excised samples get the values the search gave them.
        const auto skipped = (start / m_block) - m_blocks;
        m_blocks           = (start / m_block) + 1;
#ifdef FROST_ENABLE_GPU
        if (m_device_rfi) {
            m_device_rfi->skip_blocks(skipped);
            return advance_device(ring, *engine, start, stats);
        }
#endif
        m_rfi->skip_blocks(skipped);
        const auto gulp = m_prefetch->next();
        stats.read_s    = m_prefetch->read_seconds();
        if (gulp.nread == 0) {
            return false;
        }
        auto t               = Clock::now();
        const auto waterfall = m_rfi->execute_normalized(
            {gulp.data, m_block * m_stride}, gulp.nread);
        stats.rfi_s += seconds_since(t);
        t = Clock::now();
        ring.push(start, gulp.nread, waterfall,
                  ascending(m_rfi->channel_mask()));
        ring.push_zerodm(start, m_rfi->zero_dm_series());
        stats.ring_s += seconds_since(t);
        stats.samples_read += gulp.nread;
        return true;
    }

private:
    std::span<const uint8_t> ascending(std::span<const uint8_t> mask) {
        m_mask.assign(mask.begin(), mask.end());
        if (m_descending) {
            std::ranges::reverse(m_mask);
        }
        return m_mask;
    }

#ifdef FROST_ENABLE_GPU
    bool advance_device(CutoutRing& ring,
                        cutout::DeviceEngine& engine,
                        SizeType start,
                        CutoutStats& stats) {
        const auto stream = m_queue->stream();
        pipeline::GulpPrefetch::Gulp gulp;
        SizeType nread = 0;
        if (m_raw) {
            nread        = m_raw->take(stream);
            stats.read_s = m_raw->read_seconds();
        } else {
            gulp         = m_prefetch->next();
            nread        = gulp.nread;
            stats.read_s = m_prefetch->read_seconds();
        }
        if (nread == 0) {
            return false;
        }
        auto t = Clock::now();
        const auto cleaned =
            m_raw ? m_device_rfi->execute_device(nread, m_block, stream)
                  : m_device_rfi->execute({gulp.data, nread * m_stride},
                                          m_stride, nread, m_block, stream);
        auto& clock          = CutoutAccess::impl(ring).device_clock;
        const auto waterfall = m_device_rfi->normalize_to_fdmt(
            clock.nchans, m_block, nread, m_descending, stream);
        if (m_raw && m_next < m_starts.size()) {
            m_raw->prefetch_next(stream);
        }
        clock.advance(static_cast<int64_t>(start), nread,
                      ascending(cleaned.channel_mask));
        // The ring's first kernel waits for the RFI ones on this stream.
        stats.rfi_s += seconds_since(t);
        t = Clock::now();
        engine.push(clock, waterfall, m_block, static_cast<int64_t>(start),
                    nread, stream);
        ring.push_zerodm(start, m_device_rfi->zero_dm_series());
        stats.ring_s += seconds_since(t);
        stats.samples_read += nread;
        return true;
    }

    std::optional<pipeline::device::DeviceQueue> m_queue;
    std::optional<pipeline::device::DeviceRfi> m_device_rfi;
#endif
    SizeType m_block, m_stride;
    bool m_descending;
    std::vector<SizeType> m_starts;
    std::size_t m_next = 0;
    SizeType m_blocks  = 0; // of the recording, up to here
    std::vector<uint8_t> m_mask;
    std::optional<prepare::rfi::RFICleaner> m_rfi;
    std::optional<pipeline::GulpPrefetch> m_prefetch;
#ifdef FROST_ENABLE_GPU
    // Destroyed first: its thread writes into m_device_rfi's buffer.
    std::optional<pipeline::RawPsrfitsPrefetch> m_raw;
#endif
};

} // namespace

std::vector<search::Giant> read_candidates(std::span<const std::string> paths) {
    std::vector<search::Giant> out;
    for (const auto& path : paths) {
        std::ifstream in(path);
        if (!in) {
            throw std::invalid_argument(
                fmt::format("Cannot open candidate file {}", path));
        }
        std::string line;
        for (SizeType number = 1; std::getline(in, line); ++number) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty() || line.front() == '#') {
                continue;
            }
            out.push_back(
                parse_row(Row(line, fmt::format("{}:{}", path, number))));
        }
    }
    return out;
}

config::PipelineConfig read_provenance_config(const std::string& path) {
    toml::table record;
    try {
        record = toml::parse_file(path);
    } catch (const toml::parse_error& e) {
        throw std::invalid_argument(
            fmt::format("Cannot read {}: {}", path, e.description()));
    }
    const auto* effective = record["config_effective"].as_table();
    if (effective == nullptr) {
        throw std::invalid_argument(fmt::format(
            "{} is not a frost run.toml: it has no config_effective", path));
    }
    if (record["input"]["mode"].value_or(std::string_view{}) == "baseband") {
        throw std::invalid_argument(fmt::format(
            "{} is from `frost baseband`, whose input cannot be cut out",
            path));
    }
    std::ostringstream text;
    text << *effective;
    const auto run = config::PipelineConfig::from_toml_string(text.str());
    config::PipelineConfig out;
    out.rfi              = run.rfi;
    out.dedisp           = run.dedisp;
    out.dedisp.device    = config::PipelineConfig{}.dedisp.device;
    out.dedisp.device_id = config::PipelineConfig{}.dedisp.device_id;
    out.dedisp.nthreads  = config::PipelineConfig{}.dedisp.nthreads;
    out.search           = run.search;
    out.nsamps_gulp      = run.nsamps_gulp;
    out.baseline_length  = run.baseline_length;
    return out;
}

CutoutStats run_offline_cutouts(const config::PipelineConfig& user,
                                psrio::BlockSource& source,
                                std::span<const search::Giant> candidates,
                                bool gulp_is_default) {
    const auto start = Clock::now();
    auto cfg         = offline_config(user);
    pipeline::require_searchable(source);
    const auto exec = pipeline::engine::execution(cfg.dedisp);
    const pipeline::engine::ThreadScope threads(exec.nthreads);

    const auto nsamps = static_cast<SizeType>(source.nsamples());
    const auto nchans = static_cast<SizeType>(source.nchans());
    auto obs          = make_cutout_observation(source, cfg);
    const int beam    = obs.beams.front().id;
    std::vector<SizeType> wanted; // indices into candidates
    for (SizeType i = 0; i < candidates.size(); ++i) {
        const auto& giant = candidates[i];
        const auto best   = giant.strongest_location();
        const SizeType chan_end =
            giant.has_best_extent()
                ? std::max(giant.chan_end, giant.best_chan_end)
                : giant.chan_end;
        if (best.samp_idx >= nsamps || chan_end >= nchans) {
            throw std::invalid_argument(fmt::format(
                "a candidate at sample {} and channel {} is outside this input "
                "of {} samples and {} channels: is it from another file?",
                best.samp_idx, chan_end, nsamps, nchans));
        }
        obs.subbands =
            obs.subbands || giant.chan_begin > 0 ||
            giant.chan_end + 1 < nchans ||
            (giant.has_best_extent() &&
             (giant.best_chan_begin > 0 || giant.best_chan_end + 1 < nchans));
        if (cutout::candidate_in_limits(cfg.cutout, giant, obs.tsamp)) {
            wanted.push_back(i);
        }
    }
    if (wanted.empty()) {
        CutoutPlan plan(cfg.cutout, obs, "candidates", exec, cfg.async_io);
        auto stats           = plan.finish();
        stats.skipped_filter = candidates.size();
        return stats;
    }

    const bool full_plane =
        obs.subbands &&
        cfg.cutout.subband_mode == config::CutoutSubbandMode::kBestFull;
    const cutout::Axis axis(nchans, obs.fch1, obs.foff, obs.tsamp);
    Pass pass;
    {
        cutout::GeometryPlanner planner(cfg.cutout, axis, full_plane,
                                        obs.search_dm_max);
        std::vector<cutout::Geometry> geometries;
        geometries.reserve(wanted.size());
        for (const SizeType idx : wanted) {
            geometries.push_back(planner.plan(candidates[idx]));
        }
        pass = fit_pass(cfg, source, geometries, nsamps, full_plane,
                        gulp_is_default);
    }
    spdlog::info("Cutouts of {} candidates from {} of {} gulps", wanted.size(),
                 pass.starts.size(),
                 (nsamps + cfg.nsamps_gulp - 1) / cfg.nsamps_gulp);

    // After the pass is planned: its buffers count as used memory.
    CutoutPlan plan(cfg.cutout, obs, "candidates", exec, cfg.async_io);
    auto* engine = CutoutAccess::engine(plan);
    auto ring    = CutoutAccess::make_ring(std::make_unique<CutoutRing::Impl>(
        nchans, pass.capacity, false, engine != nullptr));
#ifdef FROST_ENABLE_GPU
    if (engine != nullptr) {
        engine->create_ring(pass.capacity);
    }
#endif
    CutoutStats read;
    {
        CleanReader reader(cfg, source, pass.starts);
        // Every candidate waits in the plan until its samples are in.
        plan.execute(ring, candidates, beam);
        while (reader.advance(ring, engine, read)) {
            plan.execute(ring, {}, beam);
        }
        plan.flush(ring, beam);
    }
    auto stats         = plan.finish();
    stats.samples_read = read.samples_read;
    stats.read_s       = read.read_s;
    stats.rfi_s        = read.rfi_s;
    stats.ring_s       = read.ring_s;
    stats.wall_s       = seconds_since(start);
    return stats;
}

std::string format_cutout_stats(const CutoutStats& stats) {
    const auto dropped = stats.dropped_evicted + stats.dropped_queue;
    std::string out =
        fmt::format("Cutouts: {} written to {} file{}", stats.written,
                    stats.files, stats.files == 1 ? "" : "s");
    if (stats.skipped_filter > 0) {
        out +=
            fmt::format(", {} outside the cutout limits", stats.skipped_filter);
    }
    if (stats.skipped_limit > 0) {
        out +=
            fmt::format(", {} beyond the limit per gulp", stats.skipped_limit);
    }
    if (dropped > 0) {
        out += fmt::format(", {} dropped ({} whose data were gone, {} with the "
                           "disk behind)",
                           dropped, stats.dropped_evicted, stats.dropped_queue);
    }
    out += '\n';
    const auto row = [&out](std::string_view name, double seconds) {
        if (seconds > 0.0) {
            out += fmt::format("  {:<14}{:>10.3f} s\n", name, seconds);
        }
    };
    row("read", stats.read_s);
    row("rfi", stats.rfi_s);
    row("ring", stats.ring_s);
    row("stage 1", stats.stage1_s);
    row("stage 2", stats.stage2_s);
    row("normalise", stats.norm_s);
    row("write", stats.write_s);
    row("total", stats.wall_s);
    out += fmt::format("  {:<14}{:>10.1f} MiB\n", "ring memory",
                       static_cast<double>(stats.ring_bytes) /
                           static_cast<double>(kMiB));
    if (stats.device_bytes > 0) {
        out += fmt::format("  {:<14}{:>10.1f} MiB\n", "device memory",
                           static_cast<double>(stats.device_bytes) /
                               static_cast<double>(kMiB));
    }
    return out;
}

} // namespace frost::output
