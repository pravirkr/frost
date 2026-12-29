#pragma once
#include <memory>
#include <span>
#include <vector>

#include <dmt/common/candidate.hpp>

#include <frost/common/config.hpp>
#include <frost/search/candidate.hpp>

namespace frost::search {

struct CandidatePostprocessLayout {
    SizeType nchans       = 0;
    double tsamp          = 0.0;
    double frequency_step = 0.0;
    // Bottom edge (MHz) of the searched band. Sub-band candidates are
    // timed at their own bottom edge, so a narrow row can match a wider
    // row the engine reports up to this band's delay later; sub-band
    // dedup holds rows until then. Required when subband_levels > 0.
    double f_bottom_mhz = 0.0;
    // DM of every trial index the engine reports, in double. Empty: each
    // candidate keeps the engine's float DM. A coherent search sets it so
    // that DMs closer than float resolution stay apart.
    // Optional DM grid (baseband): keep `{}` so 4-field aggregate init avoids
    // -Wmissing-field-initializers.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<double> trial_dms{};
    // Highest DM the search tries. No row can sit above it, so sub-band dedup
    // never waits for one there. 0: unknown, no bound.
    double dm_max = 0.0;
};

/** Plan-owned output, valid until the next execute(). All members of recent
 * clusters remain pending until later peaks close, or the final call. */
struct CandidatePostprocessResult {
    std::span<const Giant> candidates;
    double cluster_s            = 0.0;
    double dedup_s              = 0.0;
    SizeType pending_candidates = 0; // Retained members, not reduced winners.
};

/** Consumes an FDMTBoxcar candidate view immediately, converts coordinates,
 * rate-limits, clusters across gulps and deduplicates sub-band extents. */
class CandidatePostprocessPlan {
public:
    CandidatePostprocessPlan(const config::SearchConfig& cfg,
                             CandidatePostprocessLayout layout);
    ~CandidatePostprocessPlan();
    CandidatePostprocessPlan(CandidatePostprocessPlan&&) noexcept;
    CandidatePostprocessPlan& operator=(CandidatePostprocessPlan&&) noexcept;
    CandidatePostprocessPlan(const CandidatePostprocessPlan&) = delete;
    CandidatePostprocessPlan&
    operator=(const CandidatePostprocessPlan&) = delete;

    /** samples_read is the real input end. final drains all pending rows at
     * EOF. candidate_frontier is FDMTBoxcar::get_candidate_frontier() after
     * this result: no later raw peak precedes it, so groups whose members all
     * end more than (cand_sep_time + 1) * boxcar_max samples before it are
     * released, however long an excursion stays open. It is ignored when
     * final. When `channel_mask` is non-empty (length `nchans`, FDMT ascending
     * channel order, 1 = active, 0 = masked), sub-band planes
     * (`subband_level > 0`) with fewer than 25% active channels are skipped.
     * The dmt view is never retained beyond this call. Input contains
     * only beam 0, positive widths no larger than boxcar_max, and inclusive
     * excursions enclosing their peaks. Invalid coordinates throw. */
    CandidatePostprocessResult
    execute(dmt::CandidateResultView result,
            SizeType samples_read,
            bool final,
            SizeType candidate_frontier,
            std::span<const uint8_t> channel_mask = {});
    /** Reserved persistent candidate bytes (excludes bounded algorithm
     * scratch). */
    [[nodiscard]] SizeType memory_usage() const noexcept;
    /** Conservative persistent+temporary bound; does not allocate. */
    static SizeType estimate_memory(const config::SearchConfig& cfg);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};
} // namespace frost::search
