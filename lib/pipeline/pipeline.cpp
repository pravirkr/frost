#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <dmt/algorithms/fdmt_boxcar.hpp>
#include <dmt/common/backend.hpp>
#include <dmt/common/beam_state.hpp>
#include <dmt/common/types.hpp>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <frost/output/cand_writer.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/prepare/rfi.hpp>
#include <frost/search/candidate.hpp>
#include <frost/search/postprocess.hpp>

#ifdef FROST_ENABLE_GPU
#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/device.hpp"
#endif
#include "lib/internal/engine_config.hpp"
#include "lib/internal/pipeline_access.hpp"
#include "lib/internal/prefetch.hpp"
#include "lib/internal/psrfits_raw.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void log_rfi_report(const prepare::rfi::RfiReport& r) {
    spdlog::debug("RFI: channels masked {} (zapped {}, dead {}, moments {}, "
                  "iqrm {}, grown {}); samples flagged {} (broad {}, dropout "
                  "{}, kadane {}); cells narrow {}, kadane_spectrum {}, "
                  "kadane_channel {}; fill fallbacks {}",
                  r.chans_masked, r.chans_zapped, r.chans_dead, r.chans_moments,
                  r.chans_iqrm, r.chans_grown, r.samps_flagged, r.samps_broad,
                  r.samps_dropout, r.samps_kadane, r.cells_narrow,
                  r.cells_kadane_spectrum, r.cells_kadane_channel,
                  r.fill_fallbacks);
    spdlog::debug("RFI timing (s): bandpass {:.3f}, moments {:.3f}, scan "
                  "{:.3f}, flags {:.3f}, apply {:.3f}",
                  r.t_bandpass, r.t_moments, r.t_scan, r.t_flags, r.t_apply);
}

// The calibrated waterfall as 8-bit codes (lib/internal/rfi_shared.hpp).
void quantise_waterfall(std::span<const float> waterfall,
                        std::vector<uint8_t>& codes) {
    codes.resize(waterfall.size());
    const auto n = static_cast<std::ptrdiff_t>(waterfall.size());
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        codes[static_cast<std::size_t>(i)] =
            prepare::codes::quantise(waterfall[static_cast<std::size_t>(i)]);
    }
}

} // namespace

prepare::rfi::BlockLayout
rfi_block_layout(const psrio::BlockSource& data_source, SizeType capacity) {
    prepare::rfi::BlockLayout layout;
    layout.nchans     = static_cast<SizeType>(data_source.nchans());
    layout.max_nsamps = capacity;
    layout.dtype      = to_data_type(data_source.sample_type());
    layout.tsamp      = data_source.tsamp();
    layout.f0         = data_source.fch1();
    layout.df         = data_source.foff();
    return layout;
}

double resolve_coherent_dm(const config::DedispConfig& cfg,
                           const psrio::BlockSource& data_source) {
    if (cfg.coherent_dm) {
        return *cfg.coherent_dm;
    }
    return data_source.refdm().value_or(0.0);
}

SizeType subband_plane_count(SizeType levels) {
    SizeType planes = 0;
    for (SizeType k = 0; k <= levels; ++k) {
        planes += (SizeType{2} << k) - 1;
    }
    return planes;
}

SizeType engine::search_call_capacity(const config::SearchConfig& cfg,
                                      SizeType rows) {
    if (cfg.subband_levels == 0) {
        return cfg.max_candidates;
    }
    return std::max(cfg.max_candidates, rows * cfg.max_cands_per_dm);
}

SizeType resolve_search_capacity(config::PipelineConfig& cfg,
                                 const psrio::BlockSource& data_source) {
    if (cfg.search.subband_levels == 0) {
        return cfg.search.max_candidates;
    }
    const auto plan =
        make_dmt_fdmt_plan(make_dedisp_plan_config(cfg, data_source));
    cfg.search.max_candidates =
        engine::search_call_capacity(cfg.search, engine::searched_rows(plan));
    return cfg.search.max_candidates;
}

DedispPlanConfig
make_dedisp_plan_config(const config::PipelineConfig& cfg,
                        const psrio::BlockSource& data_source) {
    DedispPlanConfig dd;
    dd.nchans               = static_cast<SizeType>(data_source.nchans());
    dd.dt                   = static_cast<float>(data_source.tsamp());
    dd.f0                   = static_cast<float>(data_source.fch1());
    dd.df                   = static_cast<float>(data_source.foff());
    dd.dm_min               = cfg.dedisp.dm_min;
    dd.dm_max               = cfg.dedisp.dm_max;
    dd.dm_pulse_width       = cfg.dedisp.dm_pulse_width;
    dd.dm_max_snr_loss      = cfg.dedisp.dm_max_snr_loss;
    dd.chan_dm              = resolve_coherent_dm(cfg.dedisp, data_source);
    dd.subband_max_snr_loss = cfg.dedisp.subband_max_snr_loss;
    dd.block_nsamps         = cfg.nsamps_gulp;
    dd.subband_depth        = cfg.search.subband_levels;
    if (!cfg.rfi.zap_chans.empty() || !cfg.rfi.zap_freqs.empty()) {
        auto mask = prepare::rfi::detail::static_mask(
            cfg.rfi, rfi_block_layout(data_source, cfg.nsamps_gulp));
        const auto active = static_cast<SizeType>(
            std::ranges::count_if(mask, [](uint8_t v) { return v != 0; }));
        if (active < mask.size() && active >= 2) {
            if (dd.df < 0.0F) {
                std::ranges::reverse(mask);
            }
            dd.kill_mask = std::move(mask);
        }
    }
    return dd;
}

namespace {
using engine::boxcar_config;
using engine::execution;
using engine::fdmt_kill_mask;
using engine::resolve_beam;

// Lower edge of the lowest channel: no candidate's band starts below it.
double band_bottom_mhz(const psrio::BlockSource& ds) {
    const auto nchans = static_cast<double>(ds.nchans());
    const double last = ds.fch1() + ((nchans - 1.0) * ds.foff());
    return std::min(ds.fch1(), last) - (0.5 * std::abs(ds.foff()));
}

// Upper edge of the highest channel (for extended .cand mjd_top).
double band_top_mhz(const psrio::BlockSource& ds) {
    const auto nchans = static_cast<double>(ds.nchans());
    const double last = ds.fch1() + ((nchans - 1.0) * ds.foff());
    return std::max(ds.fch1(), last) + (0.5 * std::abs(ds.foff()));
}

// Validate before constructing the engine and allocating gulp storage.
config::PipelineConfig validated(config::PipelineConfig cfg,
                                 const psrio::BlockSource& source,
                                 bool check_single_budget = true) {
    cfg.validate();
    require_searchable(source);
    (void)resolve_search_capacity(cfg, source);
    if (check_single_budget && cfg.memory_limit_mib) {
        (void)check_memory(cfg, source, false);
    }
    return cfg;
}

std::shared_ptr<dmt::algorithms::FDMTBoxcar>
make_search(const config::PipelineConfig& cfg,
            const psrio::BlockSource& source,
            dmt::Exec exec,
            std::span<const uint8_t> kill_mask,
            SizeType explicit_budget = 0) {
    auto plan        = make_dmt_fdmt_plan(make_dedisp_plan_config(cfg, source));
    const auto delay = engine::plan_lag(plan);
    if (cfg.nsamps_gulp <= delay + cfg.search.boxcar_max) {
        throw std::invalid_argument(fmt::format(
            "nsamps_gulp must exceed the dedispersion max_delay ({}) plus "
            "boxcar_max ({})",
            delay, cfg.search.boxcar_max));
    }
    // The selected pool less frost's own buffers in it; dmt takes its
    // fastest path inside that.
    const SizeType budget = explicit_budget != 0
                                ? explicit_budget
                                : engine_memory_budget(cfg, source);
    spdlog::debug("FDMTBoxcar memory budget {:.1f} MiB",
                  static_cast<double>(budget) / 1048576.0);
    return std::make_shared<dmt::algorithms::FDMTBoxcar>(
        std::move(plan), boxcar_config(cfg.search), true, exec, 1,
        dmt::algorithms::kFDMTAutoFuse, 0, budget, kill_mask);
}

void log_dm_grid(const config::DedispConfig& cfg,
                 const dmt::plans::FDMTPlan& plan) {
    const auto& dms      = plan.get_dm_grid_final();
    const double chan_dm = plan.get_chan_dm();
    spdlog::debug(
        "{} DM trials from {:.3f} to {:.3f} (S/N loss {:g}); coherent DM "
        "{:g}{}",
        dms.size(), dms.empty() ? 0.0F : dms.front(),
        dms.empty() ? 0.0F : dms.back(), cfg.dm_max_snr_loss, chan_dm,
        cfg.coherent_dm ? "" : " (auto)");
}

// Warn when a wide zero-DM broad-band boxcar spans a large fraction of the
// minimum-DM dispersion sweep across the active band: on high-frequency or
// narrow bands, bright astrophysical bursts can look zero-DM and be
// self-zapped.
void warn_wide_broad_boxcar(const config::PipelineConfig& cfg,
                            const psrio::BlockSource& source,
                            std::span<const uint8_t> static_mask) {
    if (!cfg.rfi.broad.enabled || cfg.rfi.broad.boxcar_max <= 1 ||
        !(cfg.dedisp.dm_min > 0.0F) || !(source.tsamp() > 0.0)) {
        return;
    }
    const auto nchans = static_cast<SizeType>(source.nchans());
    // Not infinity: -ffast-math assumes no infinities (docs/architecture.md,
    // "Numerics"). With every channel masked, f_hi > f_lo fails below.
    double f_lo = std::numeric_limits<double>::max();
    double f_hi = 0.0;
    for (SizeType c = 0; c < nchans; ++c) {
        if (!static_mask.empty() && static_mask[c] == 0) {
            continue;
        }
        const double f =
            source.fch1() + (static_cast<double>(c) * source.foff());
        f_lo = std::min(f_lo, f);
        f_hi = std::max(f_hi, f);
    }
    if (!(f_lo > 0.0) || !(f_hi > f_lo)) {
        return;
    }
    const double sweep_s = dmt::dispersion_delay(cfg.dedisp.dm_min, f_lo, f_hi);
    const double sweep_samps = sweep_s / source.tsamp();
    if (sweep_samps > 0.0 &&
        static_cast<double>(cfg.rfi.broad.boxcar_max) > 0.25 * sweep_samps) {
        spdlog::warn(
            "rfi.broad.boxcar_max ({} samples, {:.2f} ms) exceeds 25% of the "
            "minimum-DM dispersion sweep across the active band ({:.2f} ms / "
            "{:.0f} samples at DM {:g}); bright bursts can be self-zapped "
            "(consider --rfi-broad-boxcar-max 1)",
            cfg.rfi.broad.boxcar_max,
            static_cast<double>(cfg.rfi.broad.boxcar_max) * source.tsamp() *
                1.0e3,
            sweep_s * 1.0e3, sweep_samps, cfg.dedisp.dm_min);
    }
}

} // namespace

class Pipeline::Impl {
public:
    Impl(config::PipelineConfig cfg,
         psrio::BlockSource& source,
         std::shared_ptr<output::CutoutPlan> cutouts,
         int beam,
         std::shared_ptr<dmt::algorithms::FDMTBoxcar> shared_engine = {})
        : m_cfg(validated(std::move(cfg), source, shared_engine == nullptr)),
          m_source(source),
          m_nchans(source.nchans()),
          m_stride(source.bytes_per_sample()),
          m_block(m_cfg.nsamps_gulp),
          m_dt(source.tsamp()),
          m_df(source.foff()),
          m_exec(execution(m_cfg.dedisp)),
          m_rfi(m_cfg.rfi,
                rfi_block_layout(source, m_block),
                m_cfg.baseline_length),
          m_static_mask(m_rfi.channel_mask().begin(),
                        m_rfi.channel_mask().end()),
          m_shared_engine(shared_engine != nullptr),
          m_engine(shared_engine
                       ? std::move(shared_engine)
                       : make_search(
                             m_cfg,
                             source,
                             m_exec,
                             fdmt_kill_mask(m_static_mask,
                                            std::vector<uint8_t>(m_nchans, 1U),
                                            m_df < 0.0,
                                            m_fdmt_mask))),
          m_postprocess(m_cfg.search,
                        {.nchans         = m_nchans,
                         .tsamp          = m_dt,
                         .frequency_step = m_df,
                         .f_bottom_mhz   = band_bottom_mhz(source),
                         .dm_max         = m_cfg.dedisp.dm_max}) {
        engine::set_log_level(m_cfg.verbosity);
        engine::clamp_gpu_threads(m_cfg.dedisp);
        if (m_shared_engine) {
            m_beam_state.emplace(m_engine->create_beam_state());
        }
        m_max_delay = engine::plan_lag(m_engine->get_plan());
#ifdef FROST_ENABLE_GPU
        if (m_exec.backend != dmt::Backend::kCPU) {
            m_queue.emplace(m_exec.backend, m_exec.device);
            // On a GPU every block is cleaned on the device and never
            // returns to the host (docs/decisions.md).
            m_device_rfi.emplace(m_exec.backend, m_exec.device, m_cfg.rfi,
                                 rfi_block_layout(source, m_block),
                                 m_cfg.baseline_length,
                                 m_cfg.search.waterfall_nbits == 8);
            if (const auto raw = detail::psrfits_raw_layout(source)) {
                auto dev_in = m_device_rfi->input_float_buffer(m_block);
                m_raw_prefetch.emplace(source, m_exec.backend, m_exec.device,
                                       *raw, m_block, dev_in, m_cfg.async_io);
            }
        }
        if (!m_raw_prefetch)
#endif
        {
            // Keep PSRFITS host reads at 1 OpenMP thread (docs/decisions.md,
            // "RFI and calibration": multi-thread pread regresses on KVM
            // nodes while 1 thread saturates I/O).
            const int io_threads =
                detail::is_psrfits_source(source) ? 1 : m_exec.nthreads;
            m_prefetch.emplace(source, m_block, m_stride, m_cfg.async_io,
                               io_threads);
        }
        spdlog::debug("device {}; nthreads {}; FDMTBoxcar search; rfi={}{}",
                      dmt::to_string(m_exec.backend), m_exec.nthreads,
#ifdef FROST_ENABLE_GPU
                      m_device_rfi ? "device" : "host",
                      m_raw_prefetch ? "; psrfits=gpu-raw" : ""
#else
                      "host", ""
#endif
        );
        log_dm_grid(m_cfg.dedisp, m_engine->get_plan());
        warn_wide_broad_boxcar(m_cfg, source, m_static_mask);
        m_active_fdmt_mask = m_static_mask;
        if (m_df < 0.0) {
            std::ranges::reverse(m_active_fdmt_mask);
        }
        if (!m_cfg.output.per_gulp_files) {
            m_writer.emplace(
                std::filesystem::path(m_cfg.output.output_dir) /
                    "candidates.cand",
                m_dt, output::CandWriter::OpenMode::kTruncate, 0.0,
                output::CandFormatMeta{.format    = m_cfg.output.cand_format,
                                       .start_mjd = start_mjd(m_source),
                                       .f_top_mhz = band_top_mhz(m_source),
                                       .nchans    = m_nchans});
        }
#ifdef FROST_ENABLE_GPU
        if (m_raw_prefetch) {
            m_profile.input_reserved_bytes =
                m_raw_prefetch->host_pinned_bytes();
        } else
#endif
        {
            m_input_bytes = (m_block * m_stride * (m_cfg.async_io ? 2 : 1)) +
                            detail::host_read_scratch_bytes(source, m_block);
            m_profile.input_reserved_bytes = m_input_bytes;
        }
        const auto engine_memory = m_engine->get_memory_usage();
        if (m_beam_state) {
            m_profile.engine_reported_bytes =
                (beam == 1 ? engine_memory.total() : SizeType{0}) +
                m_beam_state->payload_bytes();
        } else {
            m_profile.engine_reported_bytes = engine_memory.total();
        }
        spdlog::debug(
            "FDMTBoxcar allocated {:.1f} MiB of {} memory ({:.1f} "
            "MiB more on the host), chunk {} samples, search "
            "latency {} samples{}",
            static_cast<double>(engine_memory.budgeted()) / 1048576.0,
            m_exec.backend == dmt::Backend::kCPU ? "host" : "device",
            static_cast<double>(engine_memory.host) / 1048576.0,
            m_engine->get_chunk_nsamps(), m_engine->get_search_latency(),
            m_beam_state ? fmt::format("; shared BeamState {:.1f} MiB",
                                       static_cast<double>(
                                           m_beam_state->payload_bytes()) /
                                           1048576.0)
                         : std::string());
        for (const auto& plane : m_engine->get_search_plans()) {
            m_profile.planes.push_back({.subband_level = plane.subband_level,
                                        .subband_idx   = plane.subband_idx,
                                        .staggered     = plane.staggered,
                                        .f_low_mhz     = plane.f_low_mhz,
                                        .f_high_mhz    = plane.f_high_mhz});
        }
        m_profile.postprocess_reserved_bytes = m_postprocess.memory_usage();
        m_profile.threads                    = m_exec.nthreads;
        m_profile.dm_trials = m_engine->get_plan().get_dm_grid_final().size();
        m_profile.tsamp     = static_cast<float>(m_dt);
        start_cutouts(std::move(cutouts), beam);
    }

    SizeType execute() {
        const engine::ThreadScope scope(m_exec.nthreads);
        const auto start = Clock::now();
        const auto nread = execute_block();
        m_profile.wall_s += seconds_since(start);
        if (m_owns_cutouts) {
            cut_out();
        }
        return nread;
    }
    void cut_out() {
        if (!m_cutouts) {
            return;
        }
        const auto start = Clock::now();
        m_cutouts->execute(*m_ring, m_released, m_beam);
        m_released.clear();
        if (m_flushed && !m_cutouts_flushed) {
            m_cutouts->flush(*m_ring, m_beam);
            if (m_owns_cutouts) {
                (void)m_cutouts->finish();
            }
            m_cutouts_flushed = true;
        }
        m_profile.cutouts    = m_cutouts->stats(m_beam);
        const double seconds = seconds_since(start);
        m_profile.cutout_s += seconds;
        m_profile.wall_s += seconds;
    }
    SizeType nsamps_processed() const { return m_profile.samples_searched; }
    const RunProfile& profile() const { return m_profile; }

private:
    // The recent data of this beam, and the plan unless beams share one.
    void start_cutouts(std::shared_ptr<output::CutoutPlan> shared, int beam) {
        if (!m_cfg.cutout.enabled) {
            return;
        }
        m_owns_cutouts = shared == nullptr;
        m_cutouts      = std::move(shared);
        m_beam         = beam;
        if (m_owns_cutouts) {
            auto cut = m_cfg.cutout;
            if (cut.output_dir.empty()) {
                cut.output_dir = m_cfg.output.output_dir;
            }
            m_beam    = static_cast<int>(resolve_beam(m_cfg.output, m_source));
            m_cutouts = std::make_shared<output::CutoutPlan>(
                cut, output::make_cutout_observation(m_source, m_cfg),
                "candidates", m_exec, m_cfg.async_io);
        }
        m_ring.emplace(m_cutouts->make_ring(
            m_cfg, m_max_delay,
            static_cast<SizeType>(m_engine->get_search_latency())));
#ifdef FROST_ENABLE_GPU
        if (m_exec.backend != dmt::Backend::kCPU) {
            m_code_download.emplace(m_exec.backend, m_exec.device);
        }
#endif
        spdlog::debug("Cutouts: {:.1f} MiB of recent data",
                      static_cast<double>(m_ring->memory_bytes()) / 1048576.0);
    }

    void write_candidates(std::span<const search::Giant> candidates) {
        if (m_writer) {
            m_writer->write(candidates);
            return;
        }
        // Carried peaks belong to the gulp containing the peak, including
        // when the engine closes them during a later call or EOF flush.
        std::map<SizeType, std::vector<search::Giant>> gulps;
        for (const auto& giant : candidates) {
            gulps[(giant.samp_idx / m_block) * m_block].push_back(giant);
        }
        for (const auto& [origin, rows] : gulps) {
            const auto offset = static_cast<std::time_t>(
                std::floor(static_cast<double>(origin) * m_dt));
            const auto name =
                output::cand_filename(m_source.utc_start() + offset,
                                      resolve_beam(m_cfg.output, m_source));
            // Files left by an earlier run are replaced, this run's extended.
            const bool first = m_gulp_files.insert(name).second;
            output::CandWriter writer(
                std::filesystem::path(m_cfg.output.output_dir) / name, m_dt,
                first ? output::CandWriter::OpenMode::kTruncate
                      : output::CandWriter::OpenMode::kAppend,
                0.0,
                output::CandFormatMeta{.format    = m_cfg.output.cand_format,
                                       .start_mjd = start_mjd(m_source),
                                       .f_top_mhz = band_top_mhz(m_source),
                                       .nchans    = m_nchans});
            writer.write(rows);
        }
    }

    void publish(const dmt::CandidateResultView& result, bool final = false) {
        m_profile.dropped_global += result.dropped_global;
        m_profile.dropped_per_dm += result.dropped_per_dm;
        if (result.plane_counts.size() == m_profile.planes.size()) {
            for (std::size_t i = 0; i < result.plane_counts.size(); ++i) {
                const auto& c = result.plane_counts[i];
                auto& p       = m_profile.planes[i];
                p.detected += c.total_detected;
                p.emitted += c.emitted_count;
                p.dropped_global += c.dropped_global;
                p.dropped_per_dm += c.dropped_per_dm;
            }
        }
        if (result.dropped_global > 0 && !m_overflow_warned) {
            engine::warn_gulp_limit(m_cfg.search);
            m_overflow_warned = true;
        }
        // Host results are synchronous; device results were copied back
        // (stream synchronized) before publish, so the frontier is current.
        const auto frontier =
            m_beam_state
                ? static_cast<SizeType>(m_beam_state->candidate_frontier())
                : static_cast<SizeType>(m_engine->get_candidate_frontier());
        const auto processed =
            m_postprocess.execute(result, m_profile.samples_read, final,
                                  frontier, m_active_fdmt_mask);
        spdlog::debug("Candidates: {} from FDMTBoxcar (dropped {} per DM, {} "
                      "globally), frontier {}, {} pending after "
                      "post-processing",
                      result.candidates.size(), result.dropped_per_dm,
                      result.dropped_global, frontier,
                      processed.pending_candidates);
        m_profile.cluster_s += processed.cluster_s;
        m_profile.dedup_s += processed.dedup_s;
        m_profile.peak_pending_candidates = std::max(
            m_profile.peak_pending_candidates, processed.pending_candidates);
        const auto all = processed.candidates;
        const auto t   = Clock::now();
        write_candidates(all);
        m_profile.write_s += seconds_since(t);
        if (m_cutouts) {
            m_released.insert(m_released.end(), all.begin(), all.end());
        }
        m_profile.candidates += all.size();
        engine::note_best(m_profile, all, m_dt);
    }

    void flush() {
        if (m_flushed) {
            return;
        }
        const auto t = Clock::now();
        // drain() also searches the samples still behind the skewed-window
        // search latency; flush() would leave them unsearched. It is a host
        // call: every device execute was followed by a synchronizing
        // copy_result().
        const auto result =
            m_beam_state ? m_engine->drain(*m_beam_state) : m_engine->drain();
        m_profile.dedisp_s += seconds_since(t);
        publish(result, true);
        m_flushed = true;
        if (m_profile.samples_read > 0 && m_profile.samples_searched == 0 &&
            m_profile.candidates == 0) {
            spdlog::warn("Cold prefix of {} samples left nothing to search: "
                         "read {} sample(s), searched 0",
                         m_max_delay, m_profile.samples_read);
        }
    }

    SizeType execute_block() {
        if (m_eof) {
            flush();
            return 0;
        }
        SizeType nread = 0;
        GulpPrefetch::Gulp gulp;
#ifdef FROST_ENABLE_GPU
        if (m_raw_prefetch) {
            nread            = m_raw_prefetch->take(m_queue->stream());
            m_profile.read_s = m_raw_prefetch->read_seconds();
        } else
#endif
        {
            gulp             = m_prefetch->next();
            m_profile.read_s = m_prefetch->read_seconds();
            nread            = gulp.nread;
        }
        m_eof = nread < m_block;
        if (nread == 0) {
            flush();
            return 0;
        }
        m_profile.samples_read += nread;
        ++m_profile.gulps;
        auto t = Clock::now();
        prepare::rfi::RfiReport report;
        std::span<const float> waterfall;
        // Effective channel mask of this gulp, in input channel order.
        std::span<const uint8_t> mask;
        const bool codes = m_cfg.search.waterfall_nbits == 8;
#ifdef FROST_ENABLE_GPU
        dmt::DeviceSpan<const float> device_waterfall;
        dmt::DeviceSpan<const uint8_t> device_codes;
        if (m_device_rfi) {
            const auto cleaned =
                m_raw_prefetch
                    ? m_device_rfi->execute_device(nread, m_block,
                                                   m_queue->stream())
                    : m_device_rfi->execute({gulp.data, nread * m_stride},
                                            m_stride, nread, m_block,
                                            m_queue->stream());
            report      = cleaned.report;
            m_gulp_mask = cleaned.channel_mask;
            mask        = m_gulp_mask;
            if (codes) {
                device_codes = m_device_rfi->codes_to_fdmt(
                    m_nchans, m_block, nread, m_df < 0.0, m_queue->stream(),
                    report);
            } else {
                device_waterfall = m_device_rfi->normalize_to_fdmt(
                    m_nchans, m_block, nread, m_df < 0.0, m_queue->stream());
            }
            // Sample the decoder's device buffers before the reader thread
            // wakes and may resize them.
            if (m_raw_prefetch) {
                m_raw_decode_bytes = std::max(m_raw_decode_bytes,
                                              m_raw_prefetch->device_bytes());
            }
            // DeviceRfi is done reading its raw input buffer; overlap disk
            // reads and GPU decode of the next gulp with FDMT and clustering.
            if (m_raw_prefetch && !m_eof) {
                m_raw_prefetch->prefetch_next(m_queue->stream());
            }
        } else
#endif
        {
            // Only real samples contribute to robust window statistics.
            // The normalized buffer has the full stride and a zero tail.
            waterfall = m_rfi.execute_normalized(
                {gulp.data, m_block * m_stride}, nread);
            report = m_rfi.report();
            mask   = m_rfi.channel_mask();
            if (codes) {
                quantise_waterfall(waterfall, m_codes);
                m_profile.input_reserved_bytes =
                    std::max(m_profile.input_reserved_bytes,
                             m_input_bytes + m_codes.capacity());
            }
        }
        // NOLINTNEXTLINE(misc-const-correctness): reassigned in GPU builds
        SizeType rfi_bytes = m_rfi.memory_usage();
#ifdef FROST_ENABLE_GPU
        if (m_device_rfi) {
            rfi_bytes = m_device_rfi->host_memory_usage();
            const SizeType dev_rfi_bytes =
                m_device_rfi->memory_usage() + m_raw_decode_bytes;
            m_profile.device_rfi_reserved_bytes =
                std::max(m_profile.device_rfi_reserved_bytes, dev_rfi_bytes);
        }
#endif
        m_profile.rfi_reserved_bytes =
            std::max(m_profile.rfi_reserved_bytes, rfi_bytes);
        log_rfi_report(report);
        // Replaced time samples carry data from elsewhere in every channel,
        // so a pulse crossing them loses that part of its signal.
        if (!m_rfi_flag_warned && nread > 0 &&
            report.samps_flagged * 20 > nread) {
            spdlog::warn("RFI excision replaced {:.1f}% of the time samples "
                         "of a gulp ({} broad-band); pulses crossing them "
                         "lose that signal. Check --rfi-broad-boxcar-max "
                         "and --rfi-thresh",
                         100.0 * static_cast<double>(report.samps_flagged) /
                             static_cast<double>(nread),
                         report.samps_broad);
            m_rfi_flag_warned = true;
        }
        m_profile.rfi_s += seconds_since(t);
        m_profile.rfi_bandpass_s += report.t_bandpass;
        m_profile.rfi_moments_s += report.t_moments;
        m_profile.rfi_scan_s += report.t_scan;
        m_profile.rfi_flags_s += report.t_flags;
        m_profile.rfi_apply_s += report.t_apply;
        t = Clock::now();
        // dmt leaves killed channels out of every row's noise model, so the
        // calibrated input needs no global sqrt(nchans / good) rescaling.
        const auto kill_mask =
            fdmt_kill_mask(mask, m_static_mask, m_df < 0.0, m_fdmt_mask);
        m_active_fdmt_mask.assign(mask.begin(), mask.end());
        if (m_df < 0.0) {
            std::ranges::reverse(m_active_fdmt_mask);
        }
        if (m_cutouts) {
            const auto start    = m_profile.samples_read - nread;
            const auto t_cutout = Clock::now();
#ifdef FROST_ENABLE_GPU
            if (m_queue) {
                // The one block that comes back from the device, as 8-bit
                // codes (docs/decisions.md, "Cutouts").
                auto& ring = *output::CutoutAccess::impl(*m_ring).host;
                ring.begin_push(static_cast<int64_t>(start), nread,
                                m_active_fdmt_mask);
                if (codes) {
                    m_code_download->execute(device_codes, m_block, ring,
                                             m_queue->stream());
                } else {
                    m_code_download->execute(device_waterfall, m_block, ring,
                                             m_queue->stream());
                }
                m_ring->push_zerodm(start, m_device_rfi->zero_dm_series());
            } else
#endif
                if (codes) {
                m_ring->push_codes(start, nread, m_codes, m_active_fdmt_mask);
                m_ring->push_zerodm(start, m_rfi.zero_dm_series());
            } else {
                m_ring->push(start, nread, waterfall, m_active_fdmt_mask);
                m_ring->push_zerodm(start, m_rfi.zero_dm_series());
            }
            m_profile.cutout_s += seconds_since(t_cutout);
            t = Clock::now();
        }
        dmt::CandidateResultView result;
#ifdef FROST_ENABLE_GPU
        if (m_queue) {
            if (m_beam_state) {
                result =
                    codes ? m_engine->execute(device_codes, *m_beam_state,
                                              kill_mask, m_queue->stream())
                          : m_engine->execute(device_waterfall, *m_beam_state,
                                              kill_mask, m_queue->stream());
            } else {
                if (codes) {
                    (void)m_engine->execute(device_codes, kill_mask,
                                            m_queue->stream());
                } else {
                    (void)m_engine->execute(device_waterfall, kill_mask,
                                            m_queue->stream());
                }
                result = m_engine->copy_result(m_queue->stream());
            }
        } else
#endif
        {
            if (m_beam_state) {
                result =
                    codes ? m_engine->execute(std::span<const uint8_t>(m_codes),
                                              *m_beam_state, kill_mask)
                          : m_engine->execute(waterfall, *m_beam_state,
                                              kill_mask);
            } else {
                if (codes) {
                    result = m_engine->execute(
                        std::span<const uint8_t>(m_codes), kill_mask);
                } else {
                    result = m_engine->execute(waterfall, kill_mask);
                }
            }
        }
        m_profile.dedisp_s += seconds_since(t);
        const SizeType previous = m_profile.samples_read - nread;
        m_profile.samples_searched +=
            m_profile.samples_read > m_max_delay
                ? m_profile.samples_read - std::max(previous, m_max_delay)
                : 0;
        publish(result);
        if (m_eof) {
            flush();
        }
        return nread;
    }

    config::PipelineConfig m_cfg;
    psrio::BlockSource& m_source;
    SizeType m_nchans, m_stride, m_block;
    double m_dt, m_df;
    dmt::Exec m_exec;
    prepare::rfi::RFICleaner m_rfi;
    // Static zaps in input order: the engine's constructor mask. Per-gulp
    // masks equal to it are passed as empty spans.
    std::vector<uint8_t> m_static_mask, m_fdmt_mask, m_active_fdmt_mask;
    // Host 8-bit codes of the waterfall (--waterfall-nbits 8 on the CPU).
    std::vector<uint8_t> m_codes;
    SizeType m_input_bytes = 0; // gulp and read buffers, without m_codes
    bool m_shared_engine   = false;
    std::shared_ptr<dmt::algorithms::FDMTBoxcar> m_engine;
    // Present only when m_engine is shared across beams (destroyed before it).
    std::optional<dmt::BeamState> m_beam_state;
    search::CandidatePostprocessPlan m_postprocess;
#ifdef FROST_ENABLE_GPU
    std::vector<uint8_t> m_gulp_mask;
    std::optional<device::DeviceQueue> m_queue;
    std::optional<device::DeviceRfi> m_device_rfi;
#endif
    std::optional<output::CandWriter> m_writer;
    std::shared_ptr<output::CutoutPlan> m_cutouts; // null: no cutouts
    std::optional<output::CutoutRing> m_ring;
    std::vector<search::Giant> m_released; // written, not yet cut out
    int m_beam             = 1;
    bool m_owns_cutouts    = false;
    bool m_cutouts_flushed = false;
#ifdef FROST_ENABLE_GPU
    std::optional<output::cutout::CodeDownload> m_code_download;
#endif
    std::set<std::string> m_gulp_files; // written by this run
    RunProfile m_profile;
    SizeType m_max_delay = 0;
    bool m_eof = false, m_flushed = false, m_overflow_warned = false,
         m_rfi_flag_warned = false;
    std::optional<GulpPrefetch> m_prefetch;
#ifdef FROST_ENABLE_GPU
    // Destroyed before m_device_rfi so the reader thread finishes and
    // synchronises its decode stream before DeviceRfi frees its input buffer.
    std::optional<RawPsrfitsPrefetch> m_raw_prefetch;
    SizeType m_raw_decode_bytes = 0;
#endif
};

Pipeline::Pipeline(std::unique_ptr<Impl> impl) noexcept
    : m_impl(std::move(impl)) {}

Pipeline::Pipeline(const config::PipelineConfig& cfg,
                   psrio::BlockSource& source)
    : m_impl(std::make_unique<Impl>(cfg, source, nullptr, 1)) {}
Pipeline::Pipeline(const config::PipelineConfig& cfg,
                   psrio::BlockSource& source,
                   std::shared_ptr<output::CutoutPlan> cutouts,
                   int beam)
    : m_impl(std::make_unique<Impl>(cfg, source, std::move(cutouts), beam)) {}

std::shared_ptr<dmt::algorithms::FDMTBoxcar>
PipelineAccess::make_shared_engine(const config::PipelineConfig& cfg,
                                   const psrio::BlockSource& source,
                                   dmt::Exec exec,
                                   SizeType max_memory_bytes) {
    auto valid        = validated(cfg, source, false);
    const auto nchans = static_cast<SizeType>(source.nchans());
    const auto layout = rfi_block_layout(source, valid.nsamps_gulp);
    prepare::rfi::detail::validate_cleaner(valid.rfi, layout,
                                           valid.baseline_length);
    const auto smask = prepare::rfi::detail::static_mask(valid.rfi, layout);
    std::vector<uint8_t> fdmt_mask;
    const auto kill_mask =
        fdmt_kill_mask(smask, std::vector<uint8_t>(nchans, 1U),
                       source.foff() < 0.0, fdmt_mask);
    return make_search(valid, source, exec, kill_mask, max_memory_bytes);
}

Pipeline PipelineAccess::make_with_engine(
    const config::PipelineConfig& cfg,
    psrio::BlockSource& source,
    std::shared_ptr<dmt::algorithms::FDMTBoxcar> engine,
    std::shared_ptr<output::CutoutPlan> cutouts,
    int beam) {
    return Pipeline(std::make_unique<Pipeline::Impl>(
        cfg, source, std::move(cutouts), beam, std::move(engine)));
}

Pipeline::~Pipeline()                              = default;
Pipeline::Pipeline(Pipeline&&) noexcept            = default;
Pipeline& Pipeline::operator=(Pipeline&&) noexcept = default;

SizeType Pipeline::execute() { return m_impl->execute(); }
void Pipeline::cut_out() { m_impl->cut_out(); }
SizeType Pipeline::nsamps_processed() const {
    return m_impl->nsamps_processed();
}
const RunProfile& Pipeline::profile() const { return m_impl->profile(); }

} // namespace frost::pipeline
