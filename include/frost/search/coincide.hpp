#pragma once

#include <span>
#include <vector>

#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>

namespace frost::search {

/** Tolerances and RFI threshold for offline multi-beam coincidencing. */
struct CoincideConfig {
    // Events seen in more than `max_beams` distinct beams are flagged as RFI
    // (`is_rfi = true`). 0 disables RFI flagging while still grouping events.
    SizeType max_beams = 3;
    // Maximum arrival-time separation in seconds. 0 derives the tolerance from
    // `time_tol * widest_boxcar_width * tsamp` via `are_coincident`.
    double time_tol_s = 0.0;
    // Boxcar-width multiplier when `time_tol_s == 0` (matches `cand_sep_time`).
    SizeType time_tol = 3;
    // Maximum filter-index difference (matches `cand_sep_filter`).
    SizeType filter_tol = 6;
    // Maximum DM separation in pc cm^-3. 0 uses the physical DM smear gate of
    // `are_coincident` across the candidates' overlapping frequency band.
    double dm_tol = 0.0;
    // Physical DM smear multiplier when `dm_tol == 0` (matches
    // `cand_sep_dm_smear`).
    double dm_smear = 8.0;
    // Detection S/N floor for DM-smear growth (0 disables S/N scaling).
    double snr_floor = 0.0;
    // Pre-filter: ignore input candidates with `best_snr() < snr_min` (0: keep
    // all).
    float snr_min = 0.0F;
    // Reference sampling interval in seconds for sample-grid alignment when
    // `time_tol_s == 0` or `dm_tol == 0`. 0 infers it from the candidates.
    double tsamp = 0.0;
};

/** One candidate loaded from a single beam's `.cand` file. */
struct BeamCandidate {
    SizeType beam_id    = 0; // 0-based beam index (input file order)
    SizeType source_row = 0; // 0-based data-row index in that beam's file
    Giant giant{};           // parsed candidate
    double time_s = 0.0;     // aligned arrival time (seconds from epoch)
    double tsamp  = 0.0;     // beam sampling interval (seconds), 0 if unset
};

/** A group of coincident detections across one or more beams. */
struct CoincidentEvent {
    Giant representative{};     // brightest member's candidate
    SizeType primary_beam  = 0; // beam_id of the brightest member
    SizeType primary_index = 0; // index into input `candidates`
    double time_s          = 0.0;
    SizeType nbeams        = 0; // number of distinct beams in this event
    bool is_rfi = false;        // true when max_beams > 0 && nbeams > max_beams
    std::vector<SizeType> beams;   // sorted distinct beam_ids
    std::vector<SizeType> members; // sorted indices into input `candidates`
};

/**
 * Groups coincident candidates across beams without dispersion-delay shifting.
 * Cross-beam pairs whose frequency extents overlap and whose arrival time,
 * width and DM satisfy `are_coincident` (or explicit `time_tol_s` / `dm_tol`
 * bounds) are linked by union-find. Events appearing in more than
 * `cfg.max_beams` distinct beams are flagged `is_rfi = true`.
 *
 * Output events are sorted by ascending `time_s` (ties broken by descending
 * `representative.best_snr()`, then ascending `primary_beam` and
 * `primary_index`).
 */
std::vector<CoincidentEvent>
coincide_beams(std::span<const BeamCandidate> candidates,
               const CoincideConfig& cfg = {});

} // namespace frost::search
