#pragma once

// How Pipeline constructs FDMTBoxcar, shared with the memory planner so
// that FDMTBoxcar::estimate_memory() sees exactly the constructor's
// arguments.

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include <dmt/common/backend.hpp>
#include <dmt/common/candidate.hpp>
#include <dmt/common/plans.hpp>
#include <omp.h>

#include <frost/config/config.hpp>

namespace frost::pipeline::engine {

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
    out.overflow_policy  = cfg.overflow_policy;
    out.skip_cold_prefix = true;
    out.input_nbits      = 32;
    out.input_mean       = 0.0F;
    return out;
}

inline dmt::Exec execution(const config::DedispConfig& cfg) {
    return {.backend  = cfg.device,
            .nthreads = std::max(omp_get_max_threads(), 1),
            .device   = cfg.device_id};
}

// Samples of history a plan needs before its first full output: the
// largest delay plus, with chan_dm, the level-0 causal delay.
inline SizeType plan_lag(const dmt::plans::FDMTPlan& plan) {
    return static_cast<SizeType>(plan.get_dt_max()) +
           static_cast<SizeType>(plan.get_level0_causal_delay());
}

// FDMT order (low frequency first) for an RFI mask in input channel order.
// Empty when it matches `same`, so dmt keeps its constructor-mask path.
inline std::span<const uint8_t> fdmt_kill_mask(std::span<const uint8_t> mask,
                                               std::span<const uint8_t> same,
                                               bool descending,
                                               std::vector<uint8_t>& out) {
    if (std::ranges::equal(mask, same))
        return {};
    out.assign(mask.begin(), mask.end());
    if (descending)
        std::ranges::reverse(out);
    return out;
}

} // namespace frost::pipeline::engine
