#pragma once

#include <cstdint>
#include <vector>

#include <dmt/common/plans.hpp>

#include <frost/common/policies.hpp>

namespace frost::pipeline {

/** Observing setup and physical DM grid for a streaming FDMT plan. */
struct DedispPlanConfig {
    SizeType nchans      = 0;
    float dt             = 0.0F; // sampling interval, seconds
    float f0             = 0.0F; // frequency of channel 0, MHz
    float df             = 0.0F; // channel bandwidth, MHz (may be negative)
    float dm_min         = 0.0F;
    float dm_max         = 0.0F;
    float dm_pulse_width = 0.0F; // expected intrinsic pulse width, microseconds
    float dm_max_snr_loss = 0.10F; // fractional S/N loss in (0, 1)
    double chan_dm        = 0.0;   // coherent DM; 0 for none
    float subband_max_snr_loss =
        0.0F;                   // sub-band loss (0: every sub-band trial)
    SizeType block_nsamps  = 0; // contiguous block length for valid-mode FDMT
    SizeType subband_depth = 0; // search depth, including staggered bands
    // Static channel mask in ascending frequency order (nonzero = keep,
    // 0 = masked); empty keeps every channel.
    std::vector<uint8_t> kill_mask;
};

/** Builds a valid-mode FDMT plan with ascending channel-edge frequencies. */
dmt::plans::FDMTPlan make_dmt_fdmt_plan(const DedispPlanConfig& cfg);

} // namespace frost::pipeline
