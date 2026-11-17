#pragma once

#include <vector>

#include <dmt/common/plans.hpp>

#include <frost/common/policies.hpp>

namespace frost::dedisp {

/** Observing setup and physical DM grid for a streaming FDMT plan. */
struct DedispPlanConfig {
    SizeType nchans      = 0;
    float dt             = 0.0F; // sampling interval, seconds
    float f0             = 0.0F; // frequency of channel 0, MHz
    float df             = 0.0F; // channel bandwidth, MHz (may be negative)
    float dm_min         = 0.0F;
    float dm_max         = 0.0F;
    float dm_pulse_width = 0.0F; // expected intrinsic pulse width, microseconds
    float dm_tol         = 1.25F; // smear tolerance factor between DM trials
    // 0: Levin trials at dm_tol. In (0, 1): dmt's generate_dm_grid() at this
    // S/N loss (models chan_dm; dm_tol is then not used).
    float dm_max_snr_loss = 0.0F;
    // DM the channels were coherently dedispersed to; 0 for none.
    double chan_dm = 0.0;
    // Sub-band grid loss passed to FDMTPlan (0: every sub-band trial).
    float subband_max_snr_loss = 0.0F;
    DataType dm_dtype          = DataType::kFloat32; // output DMT sample type
    // Contiguous block length for FDMT valid-mode streaming.
    SizeType block_nsamps = 0;
    // Search depth, including staggered bands across tree boundaries.
    SizeType subband_depth = 0;
};

/** Generates the trial DMs: Levin trials spaced by `dm_tol`, or dmt's
 * S/N-loss grid when `dm_max_snr_loss` is set. */
std::vector<float> generate_dm_list(const DedispPlanConfig& cfg);

/** Builds a valid-mode FDMT plan with ascending channel-edge frequencies. */
dmt::plans::FDMTPlan make_dmt_fdmt_plan(const DedispPlanConfig& cfg);

} // namespace frost::dedisp
