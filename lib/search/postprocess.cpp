#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <dmt/common/candidate.hpp>
#include <omp.h>
#include <spdlog/spdlog.h>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>
#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>
#include <frost/search/clustering.hpp>
#include <frost/search/postprocess.hpp>
#include <frost/search/subband_dedup.hpp>

namespace frost::search {
namespace {

// A bright periodic source keeps chained clusters open across short gulps.
constexpr const char* kPendingOverflow =
    "Pending candidate capacity exceeded; increase max_pending_candidates or "
    "reduce candidate production (for a bright periodic source, a longer "
    "nsamps_gulp or cluster_mode seeded); max_pending_candidates = 0 means "
    "max_candidates, at most 1048576";

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
// One row per cluster of `labels` (one per candidate): its brightest member,
// with `members` summed over the cluster.
std::vector<Giant> merge_clusters(std::span<const Giant> candidates,
                                  std::span<const SizeType> labels) {
    // Output is ordered by label, so runs are reproducible.
    std::map<SizeType, Giant> best;
    for (SizeType i = 0; i < candidates.size(); ++i) {
        const SizeType label = labels[i];
        auto const it        = best.find(label);
        if (it == best.end()) {
            best.emplace(label, candidates[i]);
            continue;
        }
        const auto members_sum = it->second.members + candidates[i].members;
        if (candidates[i].snr > it->second.snr) {
            it->second = candidates[i];
        }
        it->second.members = members_sum;
    }

    std::vector<Giant> merged;
    merged.reserve(best.size());
    for (const auto& [label, giant] : best) {
        merged.push_back(giant);
    }
    return merged;
}

// Emits each finalized cluster's brightest member plus, when that winner is
// broad, the brightest much-narrower member whose S/N exceeds what the broad
// winner could explain by at least the search detection threshold
// (2 * snr_wide * sqrt(w_narrow / w_wide) + max(detect_thresh, 6)). This
// protects narrow bursts embedded in or chained onto broad RFI/red-noise
// clusters when cand_sep_filter is wide without splitting real broad pulses
// on single-sample noise fluctuations.
constexpr double kNarrowRescueFactor = 2.0;
constexpr double kNarrowRescueFloor  = 6.0;

bool better_narrow_rescue(const Giant& a, const Giant& b) noexcept {
    if (a.snr != b.snr) {
        return a.snr > b.snr;
    }
    return std::tie(a.samp_idx, a.dm_idx, a.filter_idx) <
           std::tie(b.samp_idx, b.dm_idx, b.filter_idx);
}

void emit_clusters_with_rescue(std::span<const Giant> work,
                               std::span<const SizeType> labels,
                               std::span<const uint8_t> skip_group,
                               double snr_floor,
                               std::vector<Giant>& out) {
    const double slack = std::max(snr_floor, kNarrowRescueFloor);
    struct Cluster {
        Giant best;
        SizeType members = 0;
        std::vector<SizeType> indices;
    };
    std::map<SizeType, Cluster> clusters;
    for (SizeType i = 0; i < work.size(); ++i) {
        const SizeType label = labels[i];
        if (!skip_group.empty() && skip_group[label] != 0) {
            continue;
        }
        auto [it, inserted] = clusters.try_emplace(label);
        auto& c             = it->second;
        if (inserted) {
            c.best = work[i];
        } else if (work[i].snr > c.best.snr) {
            c.best = work[i];
        }
        c.members += work[i].members;
        c.indices.push_back(i);
    }

    for (auto& [label, c] : clusters) {
        Giant winner   = c.best;
        winner.members = c.members;
        out.push_back(winner);

        const SizeType w_best = giant_boxcar_width(winner);
        if (w_best <= 4 || c.indices.size() <= 1) {
            continue;
        }
        bool found_rescue = false;
        Giant rescued;
        SizeType narrow_members = 0;
        for (const SizeType idx : c.indices) {
            const Giant& m     = work[idx];
            const SizeType w_m = giant_boxcar_width(m);
            if (4 * w_m >= w_best) {
                continue;
            }
            narrow_members += m.members;
            const double expected = static_cast<double>(winner.snr) *
                                    std::sqrt(static_cast<double>(w_m) /
                                              static_cast<double>(w_best));
            if (static_cast<double>(m.snr) >
                (kNarrowRescueFactor * expected) + slack) {
                if (!found_rescue || better_narrow_rescue(m, rescued)) {
                    rescued      = m;
                    found_rescue = true;
                }
            }
        }
        if (found_rescue) {
            rescued.members = std::max(narrow_members, rescued.members);
            out.push_back(rescued);
        }
    }
}

// The decimal a float trial DM stands for (411.1, not 411.100006...): the
// shortest digits that read back as the same float, as a double. The
// engine computes its trial DMs in double and stores them as float.
double float_dm(float dm) {
    std::array<char, 32> text{};
    const auto [end, ec] =
        std::to_chars(text.data(), text.data() + text.size(), dm);
    auto value = static_cast<double>(dm);
    if (ec == std::errc{}) {
        std::from_chars(text.data(), end, value);
    }
    return value;
}
// Default ceiling for carried-over pending candidates when
// max_pending_candidates == 0. Sub-band searches raise max_candidates to
// rows * max_cands_per_dm (millions) so dmt does not drop across planes,
// whereas pending candidates only hold open boundary/dedup groups (measured
// <= 258k on skewed-window UWL and < 1k on UBB). Explicit
// max_pending_candidates values are honoured verbatim.
constexpr SizeType kDefaultPendingCap = 1'048'576;
// A sub-band plane (subband_level > 0) whose band has fewer active channels
// than 1/kMinActiveDenominator is skipped: narrow zap-edge slivers emit
// single-channel artefacts. The full band (level 0) is never skipped.
constexpr SizeType kMinActiveDenominator = 4;

SizeType pending_limit(const config::SearchConfig& cfg) {
    return (cfg.max_pending_candidates != 0U)
               ? cfg.max_pending_candidates
               : std::min<SizeType>(cfg.max_candidates, kDefaultPendingCap);
}
SizeType combined_limit(const config::SearchConfig& cfg) {
    const auto pending = pending_limit(cfg);
    if (cfg.max_candidates == 0 ||
        pending > std::numeric_limits<SizeType>::max() - cfg.max_candidates) {
        throw std::invalid_argument(
            "Invalid candidate post-processing capacity");
    }
    const auto total = cfg.max_candidates + pending;
    if (total >
        std::numeric_limits<SizeType>::max() / ((6 * sizeof(Giant)) + 192)) {
        throw std::invalid_argument("Candidate workspace byte count overflows");
    }
    return total;
}
} // namespace
class CandidatePostprocessPlan::Impl {
public:
    Impl(const config::SearchConfig& cfg, CandidatePostprocessLayout layout)
        : m_cfg(cfg),
          m_layout(std::move(layout)),
          m_cluster(cfg.cluster_mode),
          m_dedup(cfg.cluster_mode) {
        if (m_layout.nchans < 2 || !is_positive_finite(m_layout.tsamp) ||
            !is_finite(m_layout.frequency_step) ||
            m_layout.frequency_step == 0 || cfg.boxcar_max == 0 ||
            !is_finite(m_layout.dm_max) || m_layout.dm_max < 0.0) {
            throw std::invalid_argument(
                "Invalid candidate post-processing layout");
        }
        if (holds_for_dedup() && !is_positive_finite(m_layout.f_bottom_mhz)) {
            throw std::invalid_argument(
                "Sub-band post-processing needs the band's bottom edge");
        }
        const auto total = combined_limit(cfg);
        m_incoming.reserve(cfg.max_candidates);
        m_work.reserve(total);
        m_ready.reserve(total);
        m_pending.reserve(pending_limit(cfg));
        m_next_pending.reserve(pending_limit(cfg));
        if (holds_for_dedup()) {
            m_held.reserve(pending_limit(cfg));
        }
    }
    CandidatePostprocessResult execute(dmt::CandidateResultView result,
                                       SizeType samples_read,
                                       bool final,
                                       SizeType candidate_frontier,
                                       std::span<const uint8_t> channel_mask) {
        if (result.candidates.size() > m_cfg.max_candidates) {
            throw std::runtime_error(
                "Post-processing input exceeds max_candidates");
        }
        if (!channel_mask.empty() && channel_mask.size() != m_layout.nchans) {
            throw std::invalid_argument(
                "Post-processing channel_mask length must match nchans");
        }
        std::vector<SizeType> active_prefix;
        if (!channel_mask.empty()) {
            active_prefix.resize(m_layout.nchans + 1, 0);
            for (SizeType c = 0; c < m_layout.nchans; ++c) {
                active_prefix[c + 1] =
                    active_prefix[c] + (channel_mask[c] != 0 ? 1 : 0);
            }
        }
        m_incoming.clear();
        m_ready.clear();
        m_next_pending.clear();
        for (const auto& raw : result.candidates) {
            if (raw.peak_sample >= samples_read) {
                continue;
            }
            if (raw.chan_begin >= raw.chan_end ||
                raw.chan_end > m_layout.nchans) {
                throw std::invalid_argument(
                    "Invalid raw candidate channel extent");
            }
            if (raw.beam_idx != 0 || raw.width == 0 ||
                raw.width > m_cfg.boxcar_max ||
                raw.begin_sample > raw.peak_sample ||
                raw.end_sample < raw.peak_sample) {
                throw std::invalid_argument(
                    "Invalid raw candidate beam, width or sample interval");
            }
            if (!active_prefix.empty() && raw.subband_level > 0) {
                const SizeType span = raw.chan_end - raw.chan_begin;
                const SizeType active =
                    active_prefix[raw.chan_end] - active_prefix[raw.chan_begin];
                if (active * kMinActiveDenominator < span) {
                    continue;
                }
            }
            Giant g;
            g.snr        = raw.snr;
            g.samp_idx   = raw.peak_sample;
            g.begin      = raw.begin_sample;
            g.end        = std::min<SizeType>(raw.end_sample, samples_read - 1);
            g.filter_idx = raw.filter_idx;
            g.filter_width = raw.width;
            g.dm_idx       = raw.dm_idx;
            if (!m_layout.trial_dms.empty() &&
                raw.dm_idx >= m_layout.trial_dms.size()) {
                throw std::invalid_argument(
                    "Raw candidate DM index outside the trial list");
            }
            g.dm = m_layout.trial_dms.empty() ? float_dm(raw.dm)
                                              : m_layout.trial_dms[raw.dm_idx];
            g.f_low      = raw.f_low_mhz;
            g.f_high     = raw.f_high_mhz;
            g.chan_begin = m_layout.frequency_step < 0
                               ? m_layout.nchans - raw.chan_end
                               : raw.chan_begin;
            g.chan_end   = m_layout.frequency_step < 0
                               ? m_layout.nchans - 1 - raw.chan_begin
                               : raw.chan_end - 1;
            g.plane =
                (static_cast<SizeType>(raw.subband_level) * m_layout.nchans) +
                raw.subband_idx;
            m_incoming.push_back(g);
        }
        std::ranges::sort(m_incoming, [](const Giant& a, const Giant& b) {
            return std::tie(a.plane, a.dm_idx, a.filter_idx, a.samp_idx) <
                   std::tie(b.plane, b.dm_idx, b.filter_idx, b.samp_idx);
        });
        // Every later peak is at or after the engine's candidate frontier,
        // and links only within cand_sep_time * width of a member.
        const auto max_size  = std::numeric_limits<SizeType>::max();
        const auto width     = m_cfg.boxcar_max;
        const SizeType reach = m_cfg.cand_sep_time >= (max_size / width) - 1
                                   ? max_size
                                   : (m_cfg.cand_sep_time + 1) * width;
        const SizeType watermark =
            candidate_frontier > reach ? candidate_frontier - reach : 0;
        struct PlaneSlice {
            SizeType in_begin   = 0;
            SizeType in_end     = 0;
            SizeType pend_begin = 0;
            SizeType pend_end   = 0;
        };
        std::vector<PlaneSlice> slices;
        double cluster_s = 0.0, dedup_s = 0.0;
        SizeType i = 0, j = 0;
        // Both streams are in plane order. Keep incoming rows before carried
        // rows, preserving merge and tie-breaking order in flat storage.
        while (i < m_incoming.size() || j < m_pending.size()) {
            const auto plane =
                i == m_incoming.size() ? m_pending[j].plane
                : j == m_pending.size()
                    ? m_incoming[i].plane
                    : std::min(m_incoming[i].plane, m_pending[j].plane);
            PlaneSlice slice;
            slice.in_begin = i;
            while (i < m_incoming.size() && m_incoming[i].plane == plane) {
                ++i;
            }
            slice.in_end     = i;
            slice.pend_begin = j;
            while (j < m_pending.size() && m_pending[j].plane == plane) {
                ++j;
            }
            slice.pend_end = j;
            if (slice.in_end > slice.in_begin ||
                slice.pend_end > slice.pend_begin) {
                slices.push_back(slice);
            }
        }
        const auto append_slice = [&](std::vector<Giant>& dst,
                                      const PlaneSlice& s) {
            dst.insert(
                dst.end(),
                m_incoming.begin() + static_cast<std::ptrdiff_t>(s.in_begin),
                m_incoming.begin() + static_cast<std::ptrdiff_t>(s.in_end));
            dst.insert(
                dst.end(),
                m_pending.begin() + static_cast<std::ptrdiff_t>(s.pend_begin),
                m_pending.begin() + static_cast<std::ptrdiff_t>(s.pend_end));
        };
        const auto limit = pending_limit(m_cfg);
        if (!clusters()) {
            for (const auto& s : slices) {
                append_slice(m_ready, s);
            }
        } else if (slices.size() <= 1 || omp_get_max_threads() <= 1) {
            for (const auto& s : slices) {
                m_work.clear();
                append_slice(m_work, s);
                const auto start = Clock::now();
                reduce_plane(m_work, watermark, final, limit, m_ready,
                             m_next_pending);
                cluster_s += seconds_since(start);
            }
        } else {
            // Planes cluster independently; collect per-plane results in
            // parallel and merge back in plane order so output is identical
            // to the single-threaded path.
            struct PlaneOutput {
                std::vector<Giant> ready;
                std::vector<Giant> pending;
            };
            const auto start = Clock::now();
            std::vector<PlaneOutput> outputs(slices.size());
            std::exception_ptr first_error;
            const auto nslices = static_cast<std::ptrdiff_t>(slices.size());
#pragma omp parallel
            {
                std::vector<Giant> work;
#pragma omp for schedule(dynamic, 1)
                for (std::ptrdiff_t idx = 0; idx < nslices; ++idx) {
                    const auto& s = slices[static_cast<std::size_t>(idx)];
                    auto& out     = outputs[static_cast<std::size_t>(idx)];
                    try {
                        work.clear();
                        append_slice(work, s);
                        reduce_plane(work, watermark, final, limit, out.ready,
                                     out.pending);
                    } catch (...) {
#pragma omp critical
                        {
                            if (!first_error) {
                                first_error = std::current_exception();
                            }
                        }
                    }
                }
            }
            if (first_error) {
                std::rethrow_exception(first_error);
            }
            for (const auto& out : outputs) {
                if (out.pending.size() > limit - m_next_pending.size()) {
                    throw std::runtime_error(kPendingOverflow);
                }
                m_ready.insert(m_ready.end(), out.ready.begin(),
                               out.ready.end());
                m_next_pending.insert(m_next_pending.end(), out.pending.begin(),
                                      out.pending.end());
            }
            cluster_s = seconds_since(start);
        }
        m_pending.swap(m_next_pending);
        if (clusters()) {
            const auto start = Clock::now();
            dedup(final, candidate_frontier);
            dedup_s = seconds_since(start);
        }
        return {.candidates         = m_ready,
                .cluster_s          = cluster_s,
                .dedup_s            = dedup_s,
                .pending_candidates = m_pending.size() + m_held.size()};
    }
    SizeType memory_usage() const noexcept {
        return (m_incoming.capacity() + m_work.capacity() + m_ready.capacity() +
                m_pending.capacity() + m_next_pending.capacity() +
                m_held.capacity()) *
               sizeof(Giant);
    }

private:
    bool clusters() const noexcept {
        return m_cfg.cluster_mode != ClusterMode::kOff;
    }
    bool holds_for_dedup() const noexcept {
        return clusters() && m_cfg.subband_levels > 0;
    }

    // Latest sample at which a row still meeting `g` could be reported:
    // a wider band times the same pulse later, by the delay between the
    // bottom edges at any DM the dedup gate accepts, plus the time window.
    double dedup_horizon(const Giant& g) const noexcept {
        const auto tsamp = static_cast<float>(m_layout.tsamp);
        const double smear =
            m_cfg.cand_sep_dm_smear > 0.0 ? m_cfg.cand_sep_dm_smear : 1.0;
        const auto widest = static_cast<double>(m_cfg.boxcar_max);
        double dm_max     = g.dm + (smear * std::max(2.0, widest) *
                                    subband_dm_step(g.f_low, g.f_high, tsamp));
        if (m_layout.dm_max > 0.0) {
            // A narrow band's DM step is large enough to put dm_max far
            // above every trial, which would hold its rows to the end.
            dm_max = std::min(dm_max, std::max(m_layout.dm_max, g.dm));
        }
        const double shift = subband_time_shift_samples(
            dm_max, static_cast<float>(m_layout.f_bottom_mhz), g.f_low, tsamp);
        return static_cast<double>(g.samp_idx) + std::max(shift, 0.0) +
               (static_cast<double>(m_cfg.cand_sep_time) * widest) + 1.0;
    }

    // Sub-band dedup of the rows pass 1 finalised. Narrow sub-bands are
    // timed at their own bottom edge, so the wide row of the same pulse
    // can arrive in a later call. Groups that a later row could still
    // join are carried, member by member, and deduplicated again then.
    void dedup(bool final, SizeType candidate_frontier) {
        const auto tol   = tolerances();
        const auto tsamp = static_cast<float>(m_layout.tsamp);
        if (!m_held.empty()) {
            m_ready.insert(m_ready.begin(), m_held.begin(), m_held.end());
            m_held.clear();
        }
        if (final || !holds_for_dedup()) {
            const auto deduped = m_dedup.execute(m_ready, tol, tsamp);
            m_ready.assign(deduped.begin(), deduped.end());
            return;
        }
        // Later rows peak at or after the frontier; rows of groups pass 1
        // still holds can be reported earlier, at their members' peaks.
        auto bound = static_cast<double>(candidate_frontier);
        for (const auto& g : m_pending) {
            bound = std::min(bound, static_cast<double>(g.samp_idx));
        }
        const auto labels = m_dedup.groups(m_ready, tol, tsamp);
        std::vector<uint8_t> open(m_ready.size(), 0);
        for (SizeType i = 0; i < m_ready.size(); ++i) {
            if (dedup_horizon(m_ready[i]) >= bound) {
                open[labels[i]] = 1;
            }
        }
        // Compact released rows to the front of m_ready, in order.
        std::vector<SizeType> released_labels;
        SizeType kept = 0;
        for (SizeType i = 0; i < m_ready.size(); ++i) {
            if (open[labels[i]] != 0) {
                if (m_held.size() + m_pending.size() >= pending_limit(m_cfg)) {
                    throw std::runtime_error(kPendingOverflow);
                }
                m_held.push_back(m_ready[i]);
            } else {
                m_ready[kept++] = m_ready[i];
                released_labels.push_back(labels[i]);
            }
        }
        const auto deduped = SubbandDedupPlan::merge(
            std::span<const Giant>(m_ready.data(), kept), released_labels);
        m_ready.assign(deduped.begin(), deduped.end());
    }

    void reduce_plane(std::span<const Giant> work,
                      SizeType watermark,
                      bool final,
                      SizeType limit,
                      std::vector<Giant>& ready_out,
                      std::vector<Giant>& pending_out) const {
        auto tol          = tolerances();
        tol.snr_floor     = 0;
        const auto labels = m_cluster.execute(work, tol);
        auto merged       = merge_clusters(work, labels);
        // In either mode a cluster's label is the index of a member that
        // labels itself, and merge_clusters() emits labels in ascending
        // order: map each raw member to its merged row.
        std::vector<SizeType> merged_index(work.size());
        SizeType rank = 0;
        for (SizeType i = 0; i < labels.size(); ++i) {
            if (labels[i] == i) {
                merged_index[i] = rank++;
            }
        }
        std::vector<SizeType> groups(merged.size());
        std::iota(groups.begin(), groups.end(), SizeType{0});
        const bool run_wings = tol.dm_smear > 0 && merged.size() > 1;
        if (run_wings) {
            groups = m_wings.execute(merged, tolerances());
        }
        std::vector<SizeType> final_labels(work.size());
        for (SizeType i = 0; i < work.size(); ++i) {
            final_labels[i] = groups[merged_index[labels[i]]];
        }
        if (final) {
            emit_clusters_with_rescue(work, final_labels, {},
                                      static_cast<double>(m_cfg.detect_thresh),
                                      ready_out);
            return;
        }

        // Retain every member of a group with a recent excursion, rather
        // than just its brightest representative. A weaker member can be
        // the only edge joining a future peak to this component.
        std::vector<uint8_t> recent(groups.size(), 0);
        for (SizeType i = 0; i < work.size(); ++i) {
            if (work[i].end >= watermark) {
                recent[final_labels[i]] = 1;
            }
        }
        for (SizeType i = 0; i < work.size(); ++i) {
            if (recent[final_labels[i]] == 0) {
                continue;
            }
            if (pending_out.size() == limit) {
                throw std::runtime_error(kPendingOverflow);
            }
            pending_out.push_back(work[i]);
        }
        emit_clusters_with_rescue(work, final_labels, recent,
                                  static_cast<double>(m_cfg.detect_thresh),
                                  ready_out);
    }

    ClusterTolerances tolerances() const {
        return {
            .time_tol   = m_cfg.cand_sep_time,
            .filter_tol = m_cfg.cand_sep_filter,
            .dm_tol     = m_cfg.cand_sep_dm,
            .dm_smear   = m_cfg.cand_sep_dm_smear,
            .tsamp      = m_layout.tsamp,
            .snr_floor  = m_cfg.detect_thresh,
        };
    }
    config::SearchConfig m_cfg;
    CandidatePostprocessLayout m_layout;
    ClusterLabelPlan m_cluster;
    ClusterLabelPlan m_wings{ClusterMode::kSeeded};
    SubbandDedupPlan m_dedup;
    std::vector<Giant> m_incoming, m_work, m_ready, m_pending, m_next_pending,
        m_held;
};
CandidatePostprocessPlan::CandidatePostprocessPlan(
    const config::SearchConfig& cfg, CandidatePostprocessLayout layout)
    : m_impl(std::make_unique<Impl>(cfg, std::move(layout))) {}
CandidatePostprocessPlan::~CandidatePostprocessPlan() = default;
CandidatePostprocessPlan::CandidatePostprocessPlan(
    CandidatePostprocessPlan&&) noexcept = default;
CandidatePostprocessPlan& CandidatePostprocessPlan::operator=(
    CandidatePostprocessPlan&&) noexcept = default;
CandidatePostprocessResult
CandidatePostprocessPlan::execute(dmt::CandidateResultView result,
                                  SizeType samples_read,
                                  bool final,
                                  SizeType candidate_frontier,
                                  std::span<const uint8_t> channel_mask) {
    return m_impl->execute(result, samples_read, final, candidate_frontier,
                           channel_mask);
}
SizeType CandidatePostprocessPlan::memory_usage() const noexcept {
    return m_impl->memory_usage();
}
SizeType
CandidatePostprocessPlan::estimate_memory(const config::SearchConfig& cfg) {
    // Persistent reserved vectors: incoming (max_candidates), work & ready
    // (max_candidates + pending), pending/next_pending/held (3 * pending)
    // = 3 * max_candidates + 5 * pending Giants, plus 1 * total Giants + 192 B
    // per slot headroom for clustering CSR arrays, merge/dedup and writer
    // scratch. No engine or candidate buffers are allocated.
    const auto total   = combined_limit(cfg);
    const auto pending = pending_limit(cfg);
    return (((4 * cfg.max_candidates) + (6 * pending)) * sizeof(Giant)) +
           (total * 192);
}

} // namespace frost::search
