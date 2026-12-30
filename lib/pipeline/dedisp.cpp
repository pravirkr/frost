#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

#include <dmt/common/dm_grids.hpp>
#include <dmt/common/types.hpp>
#include <fmt/format.h>

#include <frost/common/numeric.hpp>
#include <frost/pipeline/dedisp.hpp>

#include "lib/internal/engine_config.hpp"

namespace frost::pipeline {

namespace {
// A runaway list would exhaust memory long before FDMT sees it.
constexpr SizeType kMaxDmTrials = SizeType{1} << 22U;

struct BandEdges {
    float f_min;
    float f_max;
};

// Edges of the band FDMT sees (low frequency first), in MHz.
BandEdges band_edges(const DedispPlanConfig& cfg) {
    if (cfg.nchans < 2 || !is_finite(cfg.f0) || !is_finite(cfg.df) ||
        cfg.df == 0.0F) {
        throw std::invalid_argument("FDMT requires at least two channels and a "
                                    "finite, nonzero frequency step");
    }
    const float last  = cfg.f0 + (static_cast<float>(cfg.nchans - 1) * cfg.df);
    const float f_min = std::min(cfg.f0, last) - (0.5F * std::abs(cfg.df));
    const float f_max =
        f_min + (static_cast<float>(cfg.nchans) * std::abs(cfg.df));
    if (!is_positive_finite(f_min) || !is_positive_finite(f_max) ||
        !(f_max > f_min)) {
        throw std::invalid_argument(
            "FDMT requires positive ascending frequency edges");
    }
    return {.f_min = f_min, .f_max = f_max};
}
} // namespace

std::vector<float> engine::generate_dm_list(const DedispPlanConfig& cfg) {
    if (!is_finite(cfg.dm_min) || !is_finite(cfg.dm_max) ||
        !is_finite(cfg.dm_pulse_width) || !is_finite(cfg.dt) ||
        !(cfg.dt > 0.0F) || !is_finite(cfg.chan_dm) ||
        !is_positive_finite(cfg.dm_max_snr_loss) ||
        !(cfg.dm_max_snr_loss < 1.0F)) {
        throw std::invalid_argument(
            "generate_dm_list: dm range, dt, pulse width, chan_dm and a loss "
            "in (0, 1) must be finite");
    }
    const auto edges = band_edges(cfg);
    const double max_delay =
        dmt::dispersion_delay(
            std::max(std::abs(cfg.dm_min), std::abs(cfg.dm_max)), edges.f_min,
            edges.f_max) /
        cfg.dt;
    if (!(max_delay >= 0.5)) {
        throw std::invalid_argument(fmt::format(
            "DM range {:g} to {:g} spans {:.3g} samples of dispersion delay "
            "across the band, under one: raise dm_max",
            cfg.dm_min, cfg.dm_max, max_delay));
    }
    if (!cfg.kill_mask.empty() && cfg.kill_mask.size() != cfg.nchans) {
        throw std::invalid_argument(
            "generate_dm_list: kill_mask length must match nchans");
    }
    std::vector<uint8_t> active_mask;
    if (!cfg.kill_mask.empty()) {
        const auto active = static_cast<SizeType>(std::ranges::count_if(
            cfg.kill_mask, [](uint8_t v) { return v != 0; }));
        // dmt::plans::generate_dm_grid requires at least two active channels;
        // an all-masked degenerate setup keeps the full-band grid while FDMT
        // still masks every channel.
        if (active < cfg.nchans && active >= 2) {
            active_mask = cfg.kill_mask;
        }
    }
    const dmt::plans::DMGridConfig grid = {
        .f_min        = edges.f_min,
        .f_max        = edges.f_max,
        .nchans       = cfg.nchans,
        .tsamp        = cfg.dt,
        .pulse_width  = static_cast<double>(cfg.dm_pulse_width) * 1e-6,
        .chan_dm      = cfg.chan_dm,
        .max_snr_loss = cfg.dm_max_snr_loss,
        .kill_mask    = std::move(active_mask),
    };
    const auto dms = dmt::plans::generate_dm_grid(grid, cfg.dm_min, cfg.dm_max);
    if (dms.size() > kMaxDmTrials) {
        throw std::invalid_argument(
            "generate_dm_list: more than 4M DM trials; raise dm_max_snr_loss "
            "or narrow the DM range");
    }
    std::vector<float> out;
    out.reserve(dms.size());
    for (const double dm : dms) {
        out.push_back(static_cast<float>(dm));
    }
    return out;
}

dmt::plans::FDMTPlan make_dmt_fdmt_plan(const DedispPlanConfig& cfg) {
    const auto edges = band_edges(cfg);
    // The FDMT tree has bit_width(nchans - 1) levels; sub-bands stop one
    // level short of single channels.
    const auto levels = static_cast<SizeType>(std::bit_width(cfg.nchans - 1));
    if (cfg.subband_depth > 0 && cfg.subband_depth >= levels) {
        throw std::invalid_argument(
            fmt::format("subband_levels {} is too deep for {} channels: at "
                        "most {}",
                        cfg.subband_depth, cfg.nchans, levels - 1));
    }
    return {/*f_min=*/edges.f_min,
            /*f_max=*/edges.f_max,
            /*nchans=*/cfg.nchans,
            /*nsamps=*/cfg.block_nsamps,
            /*tsamp=*/cfg.dt,
            /*dm_grid=*/engine::generate_dm_list(cfg),
            /*mode=*/"valid",
            /*subband_depth=*/cfg.subband_depth,
            /*chan_dm=*/cfg.chan_dm,
            /*subband_max_snr_loss=*/cfg.subband_max_snr_loss};
}

} // namespace frost::pipeline
