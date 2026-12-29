#pragma once

#include <string>
#include <vector>

#include <frost/common/policies.hpp>
#include <frost/output/cutout.hpp>

namespace frost::pipeline {

/** One searched FDMTBoxcar plane (full band or a sub-band) and its
 * candidate counters summed over the run. A plane that drops many of its
 * detections while others drop none was starved by the capacity. */
struct PlaneProfile {
    SizeType subband_level  = 0; // 0: full band
    SizeType subband_idx    = 0;
    bool staggered          = false;
    double f_low_mhz        = 0.0;
    double f_high_mhz       = 0.0;
    SizeType detected       = 0;
    SizeType emitted        = 0;
    SizeType dropped_global = 0;
    SizeType dropped_per_dm = 0;
};

/** The strongest candidate written so far, in the band it was strongest in. */
struct BestCandidate {
    float snr         = 0.0F;
    double dm         = 0.0;
    double time_s     = 0.0;
    SizeType width    = 0; // samples
    double f_low_mhz  = 0.0;
    double f_high_mhz = 0.0;
};

/**
 * Wall-clock accounting for one pipeline run. OpenMP regions are timed
 * once, not summed across threads. Stage seconds can add up to more
 * than `wall_s` when the next gulp is read while the current one is
 * searched.
 */
struct RunProfile {
    double read_s         = 0.0;
    double rfi_s          = 0.0;
    double rfi_bandpass_s = 0.0;
    double rfi_moments_s  = 0.0;
    double rfi_scan_s     = 0.0;
    double rfi_flags_s    = 0.0;
    double rfi_apply_s    = 0.0;
    double dedisp_s       = 0.0;
    double cluster_s      = 0.0;
    double dedup_s        = 0.0;
    double write_s        = 0.0;
    double cutout_s       = 0.0; // storing recent data and cutting out
    double wall_s         = 0.0;

    // Resident capacities sampled at stage boundaries, plus planning bounds.
    SizeType input_reserved_bytes         = 0;
    SizeType rfi_reserved_bytes           = 0;
    SizeType device_rfi_reserved_bytes    = 0;
    SizeType device_upload_reserved_bytes = 0;
    SizeType engine_reported_bytes =
        0; // dmt may combine host+device allocations
    SizeType postprocess_reserved_bytes = 0;
    SizeType peak_pending_candidates    = 0; // Retained raw group members.
    SizeType dropped_global             = 0;
    SizeType dropped_per_dm             = 0;
    SizeType gulps                      = 0;
    SizeType samples_read               = 0;
    SizeType samples_searched           = 0;
    SizeType dm_trials                  = 0; // full-band trial count
    SizeType candidates                 = 0;
    BestCandidate best;
    // FDMTBoxcar's searched planes, in its search order (one when the
    // search has no sub-bands).
    std::vector<PlaneProfile> planes;
    // Cutouts of this beam; the times are those of all beams together.
    output::CutoutStats cutouts;
    int threads = 1;
    float tsamp = 0.0F;
};

/** Tables of the stage times (percent of their sum, since reading overlaps
 * the search) and, for a sub-band search, of the planes. */
std::string format_run_profile(const RunProfile& profile);

} // namespace frost::pipeline
