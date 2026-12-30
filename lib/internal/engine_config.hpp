#pragma once

// How Pipeline constructs FDMTBoxcar, shared with the memory planner so
// that FDMTBoxcar::estimate_memory() sees exactly the constructor's
// arguments.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include <dmt/common/backend.hpp>
#include <dmt/common/candidate.hpp>
#include <dmt/common/plans.hpp>
#include <fmt/format.h>
#include <omp.h>
#include <psrio/block_source.hpp>
#include <spdlog/spdlog.h>

#include <frost/common/config.hpp>
#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/profile.hpp>
#include <frost/search/candidate.hpp>

#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline::engine {

/** The memory a run may use on its selected backend: `available_bytes` (0
 * queries it), capped by memory_limit_mib. 0 when neither is known. */
SizeType memory_pool_bytes(const config::PipelineConfig& cfg,
                           SizeType available_bytes = 0);

/** Bytes of frost's own buffers in the selected pool at `gulp`, with their
 * headroom and without the search engine: input, RFI and post-processing. */
SizeType own_memory_bytes(const config::PipelineConfig& cfg,
                          const psrio::BlockSource& source,
                          SizeType gulp);

/** Result of planning N beams sharing one FDMTBoxcar engine with per-beam
 * dmt::BeamState storage inside one memory pool. */
struct SharedMultiBeamPlan {
    std::vector<MemoryCheck> checks;
    SizeType gulp_used         = 0;
    SizeType engine_bytes      = 0; // shared FDMTBoxcar in selected pool
    SizeType engine_host_bytes = 0; // GPU runs: dmt host tables + plan
    SizeType beam_state_bytes  = 0; // persistent state per beam
    SizeType engine_budget     = 0; // max_memory_bytes for shared FDMTBoxcar
};

/** Plans `beam_configs` + `sources` (same observing/search setup, size > 1)
 * sharing one FDMTBoxcar engine in `pool_bytes` (and `host_bytes` on GPU).
 * Throws if `gulp_is_default == false` and the gulp does not fit, or if even
 * the floor gulp does not fit. */
SharedMultiBeamPlan
check_shared_multibeam_memory(const config::PipelineConfig& base,
                              std::span<const config::PipelineConfig> configs,
                              std::span<psrio::BlockSource* const> sources,
                              bool gulp_is_default,
                              SizeType pool_bytes,
                              SizeType host_bytes = 0);

/** Budget (`max_memory_bytes`) to hand to one shared FDMTBoxcar serving
 * `configs` + `sources` at `configs[0].nsamps_gulp` inside `pool_bytes` (0
 * queries the backend pool). */
SizeType shared_engine_budget(std::span<const config::PipelineConfig> configs,
                              std::span<psrio::BlockSource* const> sources,
                              SizeType pool_bytes = 0);

/** Host memory this process can still allocate, from the /proc and cgroup
 * mount points given (0: unknown). */
SizeType available_host_memory(const std::filesystem::path& proc_root,
                               const std::filesystem::path& cgroup_root);

/** The trial DMs of `cfg` at `dm_max_snr_loss`. */
std::vector<float> generate_dm_list(const DedispPlanConfig& cfg);

/** Global per-call candidate capacity for a search scoring `rows` DM rows
 * over all its planes. A sub-band search keeps at most
 * max_cands_per_dm per row of every plane, so the global limit is raised to
 * that bound (rows x max_cands_per_dm): no plane's brightest detections are
 * dropped globally. Never below max_candidates. */
SizeType search_call_capacity(const config::SearchConfig& cfg, SizeType rows);

// The brightest detections survive a full buffer, split by width so that
// wide-boxcar red noise cannot evict narrow bursts on the same DM row.
inline constexpr auto kOverflowPolicy =
    dmt::OverflowPolicy::kKeepBrightestByWidth;

inline dmt::BoxcarConfig boxcar_config(const config::SearchConfig& cfg) {
    dmt::BoxcarConfig out;
    out.max_boxcar       = cfg.boxcar_max;
    out.wtsp             = cfg.wtsp;
    out.use_trapezoid    = cfg.use_trapezoid;
    out.detect_thresh    = cfg.detect_thresh;
    out.noise_sigma      = 1.0F;
    out.peak_mode        = cfg.peak_mode;
    out.max_candidates   = cfg.max_candidates;
    out.max_cands_per_dm = cfg.max_cands_per_dm;
    out.overflow_policy  = kOverflowPolicy;
    out.skip_cold_prefix = true;
    out.input_nbits      = 32;
    out.input_mean       = 0.0F;
    if (cfg.waterfall_nbits == 8) {
        // Codes of the calibrated waterfall (lib/internal/rfi_shared.hpp):
        // killed channels read the whole-number mean code.
        out.input_nbits = 8;
        out.input_mean  = prepare::codes::kMean;
        out.noise_sigma = prepare::codes::noise_sigma();
    }
    // Any gulp can pass its own kill mask (dead channels are found in every
    // run), so its noise tables are reserved and estimated up front rather
    // than charged at the first changed mask.
    out.per_call_masks = true;
    return out;
}

/** Beam number (from 1) of a single-beam run: as configured, or the input's.
 */
inline SizeType resolve_beam(const config::OutputConfig& out,
                             const psrio::BlockSource& source) {
    if (out.beam > 0) {
        return out.beam;
    }
    return source.beam() > 0 ? static_cast<SizeType>(source.beam()) : 1;
}

inline int effective_threads(const config::DedispConfig& cfg) noexcept {
    return cfg.device == dmt::Backend::kCPU ? std::max(cfg.nthreads, 1) : 1;
}

/** Keeps the strongest of `written` in the profile. Sample `s` is at
 * `t0 + s * dt`, as in the `.cand` file. */
inline void note_best(RunProfile& profile,
                      std::span<const search::Giant> written,
                      double dt,
                      double t0 = 0.0) {
    for (const auto& giant : written) {
        if (giant.best_snr() > profile.best.snr) {
            const auto at = giant.strongest_location();
            profile.best  = {.snr = giant.best_snr(),
                             .dm  = at.dm,
                             .time_s =
                                 t0 + (static_cast<double>(at.samp_idx) * dt),
                             .width      = at.filter_width,
                             .f_low_mhz  = at.f_low,
                             .f_high_mhz = at.f_high};
        }
    }
}

/** Warns that the per-gulp limit was hit. Reaching max_cands_per_dm is normal
 * near a bright source and is only counted in the profile. */
inline void warn_gulp_limit(const config::SearchConfig& cfg) {
    spdlog::warn("more than search.max_candidates = {} detections in a gulp; "
                 "only the brightest are kept",
                 cfg.max_candidates);
}

inline void set_log_level(int verbosity) {
    spdlog::set_level(verbosity <= 0   ? spdlog::level::warn
                      : verbosity == 1 ? spdlog::level::info
                                       : spdlog::level::debug);
}

// A GPU run uses one host thread (docs/decisions.md "Platform"): says so when
// more were asked for.
inline void clamp_gpu_threads(config::DedispConfig& cfg) {
    if (cfg.device != dmt::Backend::kCPU && cfg.nthreads > 1) {
        spdlog::warn("Backend {} ignores nthreads ({}); using 1 host thread",
                     dmt::to_string(cfg.device), cfg.nthreads);
        cfg.nthreads = 1;
    }
}

/** Beams of `configs` (all on one backend) that use the memory pool of beam
 * `index`, itself included: those on its device on a GPU, all on the CPU. */
inline SizeType beams_in_pool(std::span<const config::PipelineConfig> configs,
                              SizeType index) {
    const auto& own = configs[index].dedisp;
    return static_cast<SizeType>(
        std::ranges::count_if(configs, [&](const auto& cfg) {
            return own.device == dmt::Backend::kCPU ||
                   cfg.dedisp.device_id == own.device_id;
        }));
}

inline dmt::Exec execution(const config::DedispConfig& cfg) {
    return {.backend  = cfg.device,
            .nthreads = effective_threads(cfg),
            .device   = cfg.device == dmt::Backend::kCPU ? 0 : cfg.device_id};
}

// Pins this thread's OpenMP team size for the scope and restores the caller's
// count on exit, so explicit `nthreads` supersedes OMP_NUM_THREADS.
class ThreadScope {
public:
    explicit ThreadScope(int threads) noexcept
        : m_saved(omp_get_max_threads()) {
        omp_set_num_threads(std::max(threads, 1));
    }
    ~ThreadScope() { omp_set_num_threads(m_saved); }
    ThreadScope(const ThreadScope&)            = delete;
    ThreadScope& operator=(const ThreadScope&) = delete;
    ThreadScope(ThreadScope&&)                 = delete;
    ThreadScope& operator=(ThreadScope&&)      = delete;

private:
    int m_saved;
};

// Samples of history a plan needs before its first full output: the
// largest delay plus, with chan_dm, the level-0 causal delay.
inline SizeType plan_lag(const dmt::plans::FDMTPlan& plan) {
    return static_cast<SizeType>(plan.get_dt_max()) +
           static_cast<SizeType>(plan.get_level0_causal_delay());
}

// DM rows FDMTBoxcar scores over every searched plane: each sub-band's
// own trials (fewer in narrow bands), or the plan's pruned selection.
inline SizeType searched_rows(const dmt::plans::FDMTPlan& plan) {
    const auto& pc       = plan.get_container();
    const SizeType root  = plan.get_niters();
    const SizeType depth = plan.get_subband_depth();
    SizeType rows        = 0;
    for (SizeType l = root - depth; l <= root; ++l) {
        for (const auto& grid : pc.grids[l]) {
            rows +=
                grid.search_rows.empty() ? grid.ndt : grid.search_rows.size();
        }
    }
    return rows;
}

// FDMT order (low frequency first) for an RFI mask in input channel order.
// Empty when it matches `same`, so dmt keeps its constructor-mask path.
inline std::span<const uint8_t> fdmt_kill_mask(std::span<const uint8_t> mask,
                                               std::span<const uint8_t> same,
                                               bool descending,
                                               std::vector<uint8_t>& out) {
    if (std::ranges::equal(mask, same)) {
        return {};
    }
    out.assign(mask.begin(), mask.end());
    if (descending) {
        std::ranges::reverse(out);
    }
    return out;
}

} // namespace frost::pipeline::engine
