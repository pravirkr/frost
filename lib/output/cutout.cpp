// The cutout engine: queues candidates until their data are in the ring and
// makes and hands over their planes in batches.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <dmt/common/backend.hpp>
#include <fmt/format.h>
#include <omp.h>
#include <spdlog/spdlog.h>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/search/candidate.hpp>

#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/engine_config.hpp"
#include "lib/internal/prefetch.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::output {

namespace {

using Clock = std::chrono::steady_clock;

constexpr SizeType kChunk = CutoutConfig::kChunk;
// Batches in memory: one being filled, one written and one waiting. A live
// input cannot wait for the disk, so it gets more room.
constexpr SizeType kBatches     = 3;
constexpr SizeType kLiveBatches = 8;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::shared_ptr<std::byte> allocate_host(SizeType bytes) {
    // std::make_shared_for_overwrite needs GCC 12.
    const std::shared_ptr<std::byte[]> block =
        std::make_unique_for_overwrite<std::byte[]>(bytes);
    return {block, block.get()};
}

SizeType batch_count(bool live) { return live ? kLiveBatches : kBatches; }

// A candidate waiting for its data, and the samples it needs.
struct Queued {
    search::Giant giant;
    uint64_t row  = 0;
    int64_t first = 0;
    int64_t last  = 0;
};

// Order of extraction: by when the data are complete, then by the candidate
// itself, so that the order of the input does not matter.
bool extracted_before(const Queued& a, const Queued& b) {
    const auto key = [](const Queued& q) {
        const auto best = q.giant.strongest_location();
        return std::tuple(q.last, q.first, best.samp_idx, best.dm,
                          best.filter_width, q.giant.best_snr(),
                          q.giant.samp_idx, q.giant.dm, q.giant.chan_begin,
                          q.giant.chan_end, q.giant.snr, q.giant.members,
                          q.row);
    };
    return key(a) < key(b);
}

struct Item {
    Queued queued;
    cutout::Geometry geometry;
};

// Masked share of the samples that the frequency-time plane covers.
float masked_fraction(const cutout::RingClock& clock,
                      const cutout::Axis& axis,
                      const cutout::Band& band,
                      const cutout::Gather& gather) {
    const auto factor = cutout::level_factor(gather.level);
    const auto length = factor * gather.residual * gather.ntime;
    int64_t covered   = 0;
    int64_t masked    = 0;
    for (SizeType c = 0; c < band.nchan; ++c) {
        const auto chan = band.chan_lo + c;
        const auto from =
            cutout::first_block(gather, axis.inv_f2[chan]) * factor;
        const auto first = std::max(from, clock.begin);
        const auto last  = std::min(from + length, clock.end);
        if (first >= last) {
            continue;
        }
        covered += last - first;
        for (auto e = clock.epoch_of(first);
             e < clock.epochs.size() && clock.epochs[e].first < last; ++e) {
            if (clock.masks[clock.epochs[e].mask][chan] != 0) {
                continue;
            }
            const auto until = e + 1 < clock.epochs.size()
                                   ? std::min(last, clock.epochs[e + 1].first)
                                   : last;
            masked += until - std::max(first, clock.epochs[e].first);
        }
    }
    return covered > 0 ? static_cast<float>(static_cast<double>(masked) /
                                            static_cast<double>(covered))
                       : 0.0F;
}

} // namespace

// ---------------------------------------------------------------------------
// CutoutRing

CutoutRing::Impl::Impl(SizeType nchans,
                       const cutout::RingCapacity& capacity,
                       bool packed,
                       bool on_device) {
    if (on_device) {
        device_clock.nchans   = nchans;
        device_clock.capacity = capacity;
    } else {
        host = std::make_unique<cutout::HostRing>(nchans, capacity, packed);
    }
}

CutoutRing::CutoutRing(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}
CutoutRing::CutoutRing(CutoutRing&&) noexcept            = default;
CutoutRing& CutoutRing::operator=(CutoutRing&&) noexcept = default;
CutoutRing::~CutoutRing()                                = default;

namespace {
SizeType row_length(SizeType cells, SizeType nchans) {
    if (cells == 0 || cells % nchans != 0) {
        throw std::invalid_argument(
            "cutouts: a block needs rows of equal length per channel");
    }
    return cells / nchans;
}

cutout::HostRing& host_ring(CutoutRing::Impl& ring) {
    if (!ring.host) {
        throw std::logic_error("cutouts: this ring is on the device");
    }
    return *ring.host;
}
} // namespace

void CutoutRing::push(SizeType start,
                      SizeType nsamps,
                      std::span<const float> waterfall,
                      std::span<const uint8_t> mask) {
    auto& ring = host_ring(*m_impl);
    ring.push(static_cast<int64_t>(start), nsamps, waterfall,
              row_length(waterfall.size(), ring.clock.nchans), mask);
}

void CutoutRing::push_codes(SizeType start,
                            SizeType nsamps,
                            std::span<const uint8_t> codes,
                            std::span<const uint8_t> mask) {
    auto& ring = host_ring(*m_impl);
    ring.push(static_cast<int64_t>(start), nsamps, codes,
              row_length(codes.size(), ring.clock.nchans), mask);
}

void CutoutRing::push_zerodm(SizeType start, std::span<const float> series) {
    if (series.empty()) {
        return;
    }
    if (!m_impl->zerodm) {
        m_impl->zerodm = std::make_unique<cutout::HostRing>(
            1, std::as_const(*m_impl).clock().capacity, false);
    }
    const std::array<uint8_t, 1> mask{1U};
    m_impl->zerodm->push(static_cast<int64_t>(start), series.size(), series,
                         series.size(), mask);
}

SizeType CutoutRing::memory_bytes() const noexcept {
    const SizeType zbytes = m_impl->zerodm ? m_impl->zerodm->bytes() : 0;
    return zbytes + (m_impl->host
                         ? m_impl->host->bytes()
                         : cutout::ring_bytes(m_impl->device_clock.capacity,
                                              m_impl->device_clock.nchans,
                                              sizeof(float)));
}

CutoutRing CutoutAccess::make_ring(std::unique_ptr<CutoutRing::Impl> impl) {
    return CutoutRing(std::move(impl));
}

// ---------------------------------------------------------------------------
// CutoutPlan

class CutoutPlan::Impl {
public:
    Impl(const CutoutConfig& cfg,
         const CutoutObservation& obs,
         const std::string& prefix,
         dmt::Exec exec,
         bool async)
        : m_cfg(cfg),
          m_obs(obs),
          m_exec(exec),
          m_full_plane(obs.subbands &&
                       cfg.subband_mode ==
                           config::CutoutSubbandMode::kBestFull),
          m_planner(cfg,
                    cutout::Axis(obs.nchans, obs.fch1, obs.foff, obs.tsamp),
                    m_full_plane,
                    obs.search_dm_max) {
        cutout::Writer::Allocate allocate = allocate_host;
        if (exec.backend != dmt::Backend::kCPU) {
#ifdef FROST_ENABLE_GPU
            m_engine = std::make_unique<cutout::DeviceEngine>(
                exec.backend, exec.device, cfg, m_planner.axis(), m_full_plane);
            allocate = cutout::DeviceEngine::allocate_pinned;
#else
            throw std::invalid_argument(
                "cutouts: frost was built without a GPU backend");
#endif
        }
        // libhdf5 is locked while it reads the input: writing on another
        // thread would only take turns with it.
        const bool threaded = async && !obs.hdf5_input;
        m_writer.emplace(cfg, obs, cfg.output_dir, prefix, m_full_plane,
                         threaded, batch_count(obs.live), allocate);
        if (cfg.layout == config::CutoutLayout::kPerCandidate) {
            spdlog::info("Cutouts: one file per candidate; use the "
                         "consolidated layout for more than about 1000");
        }
    }

    [[nodiscard]] CutoutRing make_ring(const config::PipelineConfig& cfg,
                                       SizeType max_delay,
                                       SizeType search_latency) const {
        auto search      = cfg;
        search.cutout    = m_cfg;
        const auto& axis = m_planner.axis();
        auto capacity    = online_ring(search, axis, max_delay, search_latency);
        if (m_cfg.ring_mib > 0) {
            const auto limit  = m_cfg.ring_mib << 20U;
            const auto needed = cutout::ring_bytes(capacity, axis.nchans, 1);
            if (needed > limit) {
                const double share =
                    static_cast<double>(limit) / static_cast<double>(needed);
                // Levels in use keep at least one superblock.
                for (auto& blocks : capacity) {
                    if (blocks > 0) {
                        blocks = std::max<SizeType>(
                            static_cast<SizeType>(static_cast<double>(blocks) *
                                                  share),
                            1);
                    }
                }
                capacity = cutout::round_capacity(capacity, cfg.nsamps_gulp);
                spdlog::warn("Cutouts: the slowest candidates need {} MiB of "
                             "recent data per beam and the limit is {}; those "
                             "reported too late are not cut out",
                             needed >> 20U, m_cfg.ring_mib);
            }
        }
        return CutoutAccess::make_ring(std::make_unique<CutoutRing::Impl>(
            axis.nchans, capacity, true, false));
    }

    void execute(CutoutRing::Impl& ring,
                 std::span<const search::Giant> candidates,
                 int beam) {
        run(ring, candidates, beam, false);
    }
    void flush(CutoutRing::Impl& ring, int beam) { run(ring, {}, beam, true); }

    CutoutStats finish() {
        const auto start = Clock::now();
        if (m_batch != nullptr) {
            m_writer->submit(std::exchange(m_batch, nullptr));
        }
        m_writer->finish();
        m_wall += seconds_since(start);
        return stats(-1);
    }

    [[nodiscard]] CutoutStats stats(int beam) const {
        CutoutStats out;
        for (const auto& [index, state] : m_beams) {
            if (beam >= 0 && index != beam) {
                continue;
            }
            const auto& s = state.stats;
            out.written += s.written;
            out.skipped_filter += s.skipped_filter;
            out.skipped_limit += s.skipped_limit;
            out.dropped_evicted += s.dropped_evicted;
            out.dropped_queue += s.dropped_queue;
            out.ring_bytes = std::max(out.ring_bytes, s.ring_bytes);
        }
        const auto writer = m_writer->stats();
        out.files         = writer.files;
        out.write_s       = writer.seconds;
        out.stage1_s      = m_stages.stage1;
        out.stage2_s      = m_stages.stage2;
        out.norm_s        = m_stages.norm;
        out.wall_s        = m_wall;
#ifdef FROST_ENABLE_GPU
        out.device_bytes = m_engine ? m_engine->device_bytes() : 0;
#endif
        return out;
    }

    // NOLINTNEXTLINE(readability-convert-member-functions-to-static): GPU builds
    [[nodiscard]] cutout::DeviceEngine* engine() noexcept {
#ifdef FROST_ENABLE_GPU
        return m_engine.get();
#else
        return nullptr;
#endif
    }

private:
    struct Beam {
        std::vector<Queued> waiting; // in order of extraction
        uint64_t rows = 0;           // candidates seen
        CutoutStats stats;
    };

    void run(CutoutRing::Impl& ring,
             std::span<const search::Giant> candidates,
             int beam,
             bool final) {
        (void)m_obs.beam(beam); // refuses an unknown one
        const pipeline::engine::ThreadScope threads(m_exec.nthreads);
        const auto start = Clock::now();
        auto& state      = m_beams[beam];
        auto& clock      = ring.clock();
        for (; ring.epochs_sent < clock.epochs.size(); ++ring.epochs_sent) {
            const auto& epoch = clock.epochs[ring.epochs_sent];
            m_writer->add_epoch(beam, static_cast<uint32_t>(ring.epochs_sent),
                                epoch.first, clock.masks[epoch.mask]);
        }
        enqueue(state, candidates);
        extract(ring, state, beam, final);
        state.stats.ring_bytes = std::max(
            state.stats.ring_bytes,
            ring.host ? ring.host->bytes()
                      : cutout::ring_bytes(clock.capacity, clock.nchans,
                                           sizeof(float)));
        m_wall += seconds_since(start);
    }

    void enqueue(Beam& state, std::span<const search::Giant> candidates) {
        std::vector<Queued> fresh;
        for (const auto& giant : candidates) {
            const auto row = state.rows++;
            if (!cutout::candidate_in_limits(m_cfg, giant, m_obs.tsamp)) {
                ++state.stats.skipped_filter;
                continue;
            }
            fresh.push_back({.giant = giant, .row = row});
        }
        if (m_cfg.max_per_gulp > 0 && fresh.size() > m_cfg.max_per_gulp) {
            std::ranges::stable_sort(
                fresh, std::ranges::greater{},
                [](const Queued& q) { return q.giant.best_snr(); });
            state.stats.skipped_limit += fresh.size() - m_cfg.max_per_gulp;
            fresh.resize(m_cfg.max_per_gulp);
        }
        if (fresh.empty()) {
            return;
        }
        for (auto& q : fresh) {
            const auto geometry = m_planner.plan(q.giant);
            q.first             = geometry.samples.first;
            q.last              = geometry.samples.last;
        }
        std::ranges::sort(fresh, extracted_before);
        const auto middle = static_cast<std::ptrdiff_t>(state.waiting.size());
        state.waiting.insert(state.waiting.end(), fresh.begin(), fresh.end());
        std::ranges::inplace_merge(
            state.waiting, state.waiting.begin() + middle, extracted_before);
    }

    void extract(CutoutRing::Impl& ring, Beam& state, int beam, bool final) {
        const auto& clock = std::as_const(ring).clock();
        std::vector<Item> items;
        SizeType taken = 0;
        for (const auto& q : state.waiting) {
            if (!final && q.last > clock.end) {
                break;
            }
            ++taken;
            const Item item{.queued = q, .geometry = m_planner.plan(q.giant)};
            if (!clock.holds(item.geometry)) {
                ++state.stats.dropped_evicted;
                continue;
            }
            if (m_batch == nullptr) {
                m_batch = m_writer->acquire(!m_obs.live);
                if (m_batch == nullptr) {
                    ++state.stats.dropped_queue;
                    continue;
                }
            }
            items.push_back(item);
            if (m_batch->records.size() + items.size() == kChunk) {
                make_planes(ring, items, beam);
                state.stats.written += items.size();
                items.clear();
                m_writer->submit(std::exchange(m_batch, nullptr));
            }
        }
        if (!items.empty()) {
            make_planes(ring, items, beam);
            state.stats.written += items.size();
        }
        state.waiting.erase(state.waiting.begin(),
                            state.waiting.begin() +
                                static_cast<std::ptrdiff_t>(taken));
    }

    void
    make_record(const Item& item, const cutout::RingClock& clock, int beam) {
        const auto& g        = item.geometry;
        const auto n         = static_cast<int>(m_cfg.ndm);
        const auto start_mjd = m_obs.beam(beam).start_mjd;
        cutout::Record r;
        r.uid               = m_next_uid++;
        r.source_row        = item.queued.row;
        r.beam              = beam;
        r.giant             = item.queued.giant;
        const auto [lo, hi] = cutout::best_channels(r.giant, m_planner.axis());
        r.subband_level     = cutout::band_depth(hi - lo, m_obs.nchans);
        r.dm_first          = g.dm + cutout::row_offset(g.rows, 0);
        r.dm_last           = g.dm + cutout::row_offset(g.rows, n - 1);
        r.dm_pivot_mhz      = 1.0 / std::sqrt(g.rows.inv_pivot);
        r.band_seconds      = g.band_sample * m_obs.tsamp;
        r.top_seconds       = g.top_sample * m_obs.tsamp;
        r.top_mjd           = start_mjd + (r.top_seconds / 86400.0);
        r.tfactor_ft        = g.tfactor_ft;
        r.tfactor_dmt       = g.tfactor_dmt;
        r.extrapolated      = g.extrapolated;
        r.masked_fraction   = masked_fraction(
            clock, m_planner.axis(), m_planner.band(g.band), g.freq_time);
        r.epoch_first = static_cast<uint32_t>(clock.epoch_of(g.samples.first));
        r.epoch_last =
            static_cast<uint32_t>(clock.epoch_of(g.samples.last - 1));
        r.id = fmt::format("cand_tstart_{:.9f}_tcand_{:.6f}_dm_{:.3f}_snr_{:."
                           "3f}_b{:02d}_{:07d}",
                           start_mjd, r.band_seconds, g.dm, r.giant.best_snr(),
                           beam, r.uid);
        m_batch->records.push_back(std::move(r));
    }

    void
    make_planes(CutoutRing::Impl& ring, std::span<const Item> items, int beam) {
        const auto first = m_batch->records.size();
        for (const auto& item : items) {
            make_record(item, std::as_const(ring).clock(), beam);
        }
        if (m_obs.has_zerodm) {
            make_zerodm(ring, items, first);
        }
#ifdef FROST_ENABLE_GPU
        if (m_engine) {
            std::vector<cutout::DeviceItem> batch;
            batch.reserve(items.size());
            for (std::size_t i = 0; i < items.size(); ++i) {
                batch.push_back(
                    {.geometry = &items[i].geometry, .slot = first + i});
            }
            cutout::StageSeconds spent;
            if (ring.host) {
                const auto t = Clock::now();
                stage_on_host(*ring.host, items, batch, first);
                m_stages.stage1 += seconds_since(t);
                spent = m_engine->execute_staged(m_planner.bands(), batch,
                                                 *m_batch);
            } else {
                spent = m_engine->execute(m_planner.bands(), ring.device_clock,
                                          batch, *m_batch);
            }
            m_stages.stage1 += spent.stage1;
            m_stages.stage2 += spent.stage2;
            m_stages.norm += spent.norm;
            return;
        }
#endif
        make_planes_cpu(*ring.host, items, first);
    }

#ifdef FROST_ENABLE_GPU
    // Stage 1 of a running GPU search: its data are in host memory.
    void stage_on_host(const cutout::HostRing& ring,
                       std::span<const Item> items,
                       std::span<const cutout::DeviceItem> batch,
                       SizeType first) {
        const auto buffers = m_engine->staging(m_planner.bands(), batch);
        const auto& axis   = m_planner.axis();
        cutout::SumCount sub, rows;
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& g    = items[i].geometry;
            const auto& to   = buffers[i];
            const auto& band = m_planner.band(g.band);
            auto& record     = m_batch->records[first + i];
            record.clipped =
                static_cast<uint32_t>(first_planes(ring, g, band, sub, rows));
            cutout::significance_cpu(rows, to.freq_time);
            if (g.dm_time_exact) {
                cutout::exact_dm_time_cpu(ring, axis, band, g.dm_time, g.rows,
                                          to.dm_time);
            } else {
                std::ranges::copy(sub.sum, to.sum.begin());
                std::ranges::transform(
                    sub.count, to.count.begin(),
                    [](uint64_t c) { return static_cast<uint32_t>(c); });
            }
            if (g.full_band >= 0 && !g.full_is_ft) {
                cutout::gather_cpu(ring, axis, m_planner.band(g.full_band),
                                   g.full, nullptr, &rows, 0, m_cfg.ntime);
                cutout::significance_cpu(rows, to.full);
            }
        }
    }
#endif

    // 1D pre-zero-DM time series aligned to each candidate's freq-time window.
    void make_zerodm(const CutoutRing::Impl& ring,
                     std::span<const Item> items,
                     SizeType first) {
        const auto& layout    = m_writer->layout();
        const SizeType stride = layout.zerodm_cells * layout.cell_bytes;
        if (!ring.zerodm) {
            std::memset(m_batch->zerodm + (first * stride), 0,
                        items.size() * stride);
            return;
        }
        std::vector<float> curve(m_cfg.ntime);
        for (std::size_t i = 0; i < items.size(); ++i) {
            cutout::gather_zerodm_cpu(*ring.zerodm, items[i].geometry.freq_time,
                                      curve);
            cutout::normalise_cpu(curve, 1, m_cfg.ntime,
                                  cutout::PlaneOrder::kRows, m_cfg.dtype,
                                  m_batch->zerodm + ((first + i) * stride));
        }
    }

    // Stage 1 of the candidate's own band: the frequency rows and, unless
    // the DM-time plane is exact, its sub-bands. Returns the clipped samples.
    SizeType first_planes(const cutout::HostRing& ring,
                          const cutout::Geometry& g,
                          const cutout::Band& band,
                          cutout::SumCount& sub,
                          cutout::SumCount& rows) const {
        const auto& axis = m_planner.axis();
        if (g.dm_time_shares) {
            return cutout::gather_cpu(ring, axis, band, g.dm_time, &sub, &rows,
                                      static_cast<SizeType>(g.rows.pad),
                                      m_cfg.ntime);
        }
        if (!g.dm_time_exact) {
            cutout::gather_cpu(ring, axis, band, g.dm_time, &sub, nullptr, 0,
                               0);
        }
        return cutout::gather_cpu(ring, axis, band, g.freq_time, nullptr, &rows,
                                  0, m_cfg.ntime);
    }

    void make_planes_cpu(const cutout::HostRing& ring,
                         std::span<const Item> items,
                         SizeType first) {
        const auto& axis   = m_planner.axis();
        const auto& layout = m_writer->layout();
        const auto count   = static_cast<std::ptrdiff_t>(items.size());
        double stage1 = 0.0, stage2 = 0.0, norm = 0.0;
#pragma omp parallel reduction(+ : stage1, stage2, norm)
        {
            cutout::SumCount sub, rows;
            std::vector<float> ft(m_cfg.nfreq * m_cfg.ntime);
            std::vector<float> dmt(m_cfg.ndm * m_cfg.ntime);
#pragma omp for schedule(dynamic, 1)
            for (std::ptrdiff_t k = 0; k < count; ++k) {
                const auto i     = static_cast<std::size_t>(k);
                const auto& g    = items[i].geometry;
                const auto& band = m_planner.band(g.band);
                const auto slot  = first + i;
                const auto out   = [&](std::size_t plane) {
                    return m_batch->planes[plane] +
                           (slot * layout.plane_cells[plane] *
                            layout.cell_bytes);
                };
                double t       = omp_get_wtime();
                const auto lap = [&t](double& total) {
                    const double now = omp_get_wtime();
                    total += now - t;
                    t = now;
                };
                m_batch->records[slot].clipped = static_cast<uint32_t>(
                    first_planes(ring, g, band, sub, rows));
                cutout::significance_cpu(rows, ft);
                lap(stage1);
                if (g.dm_time_exact) {
                    cutout::exact_dm_time_cpu(ring, axis, band, g.dm_time,
                                              g.rows, dmt);
                } else {
                    cutout::dm_time_cpu(band, g.rows, sub, m_cfg.ntime, dmt);
                }
                lap(stage2);
                cutout::normalise_cpu(ft, m_cfg.nfreq, m_cfg.ntime,
                                      cutout::PlaneOrder::kTimeByFreqDown,
                                      m_cfg.dtype, out(0));
                cutout::normalise_cpu(dmt, m_cfg.ndm, m_cfg.ntime,
                                      cutout::PlaneOrder::kRows, m_cfg.dtype,
                                      out(1));
                if (g.full_is_ft) {
                    std::copy_n(out(0),
                                layout.plane_cells[0] * layout.cell_bytes,
                                out(2));
                }
                lap(norm);
                if (g.full_band >= 0 && !g.full_is_ft) {
                    cutout::gather_cpu(ring, axis, m_planner.band(g.full_band),
                                       g.full, nullptr, &rows, 0, m_cfg.ntime);
                    cutout::significance_cpu(rows, ft);
                    lap(stage1);
                    cutout::normalise_cpu(ft, m_cfg.nfreq, m_cfg.ntime,
                                          cutout::PlaneOrder::kTimeByFreqDown,
                                          m_cfg.dtype, out(2));
                    lap(norm);
                }
            }
        }
        // Thread time as if perfectly shared: comparable with wall time.
        const auto team = static_cast<double>(m_exec.nthreads);
        m_stages.stage1 += stage1 / team;
        m_stages.stage2 += stage2 / team;
        m_stages.norm += norm / team;
    }

    CutoutConfig m_cfg;
    CutoutObservation m_obs;
    dmt::Exec m_exec;
    bool m_full_plane;
    cutout::GeometryPlanner m_planner;
#ifdef FROST_ENABLE_GPU
    std::unique_ptr<cutout::DeviceEngine> m_engine;
#endif
    std::map<int, Beam> m_beams;
    uint64_t m_next_uid    = 0;
    cutout::Batch* m_batch = nullptr; // being filled; m_writer's
    cutout::StageSeconds m_stages;
    double m_wall = 0.0;
    std::optional<cutout::Writer> m_writer;
};

CutoutPlan::CutoutPlan(const CutoutConfig& cfg,
                       const CutoutObservation& obs,
                       const std::string& prefix,
                       dmt::Exec device,
                       bool async)
    : m_impl(std::make_unique<Impl>(cfg, obs, prefix, device, async)) {}
CutoutPlan::~CutoutPlan()                                = default;
CutoutPlan::CutoutPlan(CutoutPlan&&) noexcept            = default;
CutoutPlan& CutoutPlan::operator=(CutoutPlan&&) noexcept = default;

CutoutRing CutoutPlan::make_ring(const config::PipelineConfig& cfg,
                                 SizeType max_delay,
                                 SizeType search_latency) const {
    return m_impl->make_ring(cfg, max_delay, search_latency);
}
void CutoutPlan::execute(CutoutRing& ring,
                         std::span<const search::Giant> candidates,
                         int beam) {
    m_impl->execute(CutoutAccess::impl(ring), candidates, beam);
}
void CutoutPlan::flush(CutoutRing& ring, int beam) {
    m_impl->flush(CutoutAccess::impl(ring), beam);
}
CutoutStats CutoutPlan::finish() { return m_impl->finish(); }
CutoutStats CutoutPlan::stats(int beam) const { return m_impl->stats(beam); }

cutout::DeviceEngine* CutoutAccess::engine(CutoutPlan& plan) {
    return plan.m_impl->engine();
}

// ---------------------------------------------------------------------------
// Planning helpers

cutout::RingCapacity online_ring(const config::PipelineConfig& cfg,
                                 const cutout::Axis& axis,
                                 SizeType max_delay,
                                 SizeType search_latency) {
    const auto& s = cfg.search;
    // A tolerance of any size: far beyond this, no ring would hold it.
    const auto separation =
        std::min<SizeType>(s.cand_sep_time, SizeType{1} << 20U);
    // From a pulse's end until its row is written: the engine's latency, an
    // excursion that is still open, the wait for later members of its
    // cluster and, with sub-bands, for a wider band's row
    // (lib/search/postprocess.cpp). Under friends-of-friends chaining, an
    // open excursion or RFI chain crossing a gulp boundary can pull the
    // candidate frontier and pending bound back by several separation windows
    // before releasing.
    SizeType lag = search_latency + ((separation + 2) * s.boxcar_max);
    if (s.subband_levels > 0) {
        lag += max_delay + ((separation + 1) * s.boxcar_max);
    }
    if (s.cluster_mode == search::ClusterMode::kChain) {
        lag += 4 * (separation + 1) * s.boxcar_max;
    }
    SizeType cutout_boxcar = s.boxcar_max;
    if (cfg.cutout.width_max > 0.0) {
        const double max_samples =
            std::floor((cfg.cutout.width_max * 1.0e-3) / axis.tsamp);
        if (max_samples < static_cast<double>(cutout_boxcar)) {
            cutout_boxcar = std::max<SizeType>(
                static_cast<SizeType>(std::max(max_samples, 0.0)), 1);
        }
    }
    return cutout::plan_ring(cfg.cutout, axis,
                             {.dm_min         = cfg.dedisp.dm_min,
                              .dm_max         = cfg.dedisp.dm_max,
                              .boxcar_max     = cutout_boxcar,
                              .subband_levels = s.subband_levels,
                              .report_lag     = lag,
                              .gulp           = cfg.nsamps_gulp});
}

SizeType estimate_cutout_memory(const config::PipelineConfig& cfg,
                                const psrio::BlockSource& source) {
    if (!cfg.cutout.enabled) {
        return 0;
    }
    const cutout::Axis axis(static_cast<SizeType>(source.nchans()),
                            source.fch1(), source.foff(), source.tsamp());
    const auto max_delay = static_cast<SizeType>(std::ceil(
        static_cast<double>(cfg.dedisp.dm_max) *
        dmt::dispersion_delay(1.0, axis.edge(0), axis.edge(axis.nchans)) /
        axis.tsamp));
    // The search's latency is at most its largest delay.
    auto ring = cutout::ring_bytes(online_ring(cfg, axis, max_delay, max_delay),
                                   axis.nchans, 1);
    if (cfg.cutout.ring_mib > 0) {
        const auto smallest = cutout::ring_bytes(
            cutout::round_capacity({1, 1, 1, 1, 1, 1}, cfg.nsamps_gulp),
            axis.nchans, 1);
        ring = std::min(ring, std::max(cfg.cutout.ring_mib << 20U, smallest));
    }
    return ring + cutout::shared_batch_bytes(cfg);
}

SizeType cutout::shared_batch_bytes(const config::PipelineConfig& cfg) {
    if (!cfg.cutout.enabled) {
        return 0;
    }
    const PlaneLayout layout(cfg.cutout, cfg.search.subband_levels > 0);
    return batch_count(!cfg.input.dada_key.empty()) * layout.batch_bytes();
}

SizeType cutout::device_work_bytes(const CutoutConfig& cfg,
                                   SizeType nchans,
                                   bool full_plane) {
    const PlaneLayout layout(cfg, full_plane);
    const auto planes =
        layout.plane_cells[0] + layout.plane_cells[1] + layout.plane_cells[2];
    // Sub-bands with the padding of the longest sweep (rounded up either
    // side), significance and finished planes, channel windows and tables.
    SizeType sweep = 0;
    if (!cfg.dmt_exact) {
        sweep = cfg.dmt_span == config::DmtSpan::kZoomed
                    ? 2 * cutout::kZoomSweep
                    : cutout::kMaxPadding;
    }
    const auto sub = cutout::kSubbands * (cfg.ntime + sweep + 2) *
                     (sizeof(float) + sizeof(uint32_t));
    return (kChunk * (sub + (planes * (sizeof(float) + layout.cell_bytes)))) +
           std::max<SizeType>(kWindowBytes, nchans * sizeof(Window)) +
           (SizeType{16} << 20U);
}

const CutoutBeam& CutoutObservation::beam(int id) const {
    const auto found = std::ranges::find(beams, id, &CutoutBeam::id);
    if (found == beams.end()) {
        throw std::invalid_argument(
            fmt::format("cutouts: the observation has no beam {}", id));
    }
    return *found;
}

CutoutObservation make_cutout_observation(const psrio::BlockSource& source,
                                          const config::PipelineConfig& cfg) {
    const auto header = pipeline::observation_header(source);
    CutoutObservation out;
    out.fch1          = source.fch1();
    out.foff          = source.foff();
    out.tsamp         = source.tsamp();
    out.nchans        = static_cast<SizeType>(source.nchans());
    out.coherent_dm   = pipeline::resolve_coherent_dm(cfg.dedisp, source);
    out.telescope     = std::string(source.telescope());
    out.telescope_id  = header.telescope_id.value_or(0);
    out.machine_id    = header.machine_id.value_or(0);
    out.barycentric   = header.barycentric.value_or(0);
    out.pulsarcentric = header.pulsarcentric.value_or(0);
    out.nbeams        = header.nbeams.value_or(1);
    out.beams.push_back(
        {.id = static_cast<int>(
             pipeline::engine::resolve_beam(cfg.output, source)),
         .start_mjd   = pipeline::start_mjd(source),
         .source_name = std::string(source.source_name()),
         .raw_file    = cfg.input.files.empty() ? cfg.input.dada_key
                                                : cfg.input.files.front(),
         .src_raj     = source.raj(),
         .src_dej     = source.dej(),
         .az_start    = header.az_start.value_or(0.0),
         .za_start    = header.za_start.value_or(0.0)});
    out.static_mask = prepare::rfi::detail::static_mask(
        cfg.rfi, pipeline::rfi_block_layout(source, cfg.nsamps_gulp));
    for (auto& flag : out.static_mask) {
        flag = flag == 0 ? 1 : 0; // the file marks masked channels
    }
    out.search_dm_max = cfg.dedisp.dm_max;
    out.subbands      = cfg.search.subband_levels > 0;
    out.has_zerodm    = true;
    out.hdf5_input    = pipeline::detail::is_hdf5_source(source);
    out.live          = !cfg.input.dada_key.empty();
    return out;
}

GalacticPosition galactic_position(double ra_deg, double dec_deg) {
    // J2000 direction of the north Galactic pole and the Galactic longitude of
    // the north celestial pole.
    constexpr double kPoleRa  = 192.85948;
    constexpr double kPoleDec = 27.12825;
    constexpr double kNcpLon  = 122.93192;
    constexpr double kRad     = std::numbers::pi / 180.0;
    const double dra          = (ra_deg - kPoleRa) * kRad;
    const double dec          = dec_deg * kRad;
    const double pole         = kPoleDec * kRad;
    const double sin_b = (std::sin(pole) * std::sin(dec)) +
                         (std::cos(pole) * std::cos(dec) * std::cos(dra));
    const double y     = std::cos(dec) * std::sin(dra);
    const double x     = (std::cos(pole) * std::sin(dec)) -
                         (std::sin(pole) * std::cos(dec) * std::cos(dra));
    double lon         = kNcpLon - (std::atan2(y, x) / kRad);
    lon -= 360.0 * std::floor(lon / 360.0);
    return {.longitude = lon,
            .latitude  = std::asin(std::clamp(sin_b, -1.0, 1.0)) / kRad};
}

} // namespace frost::output
