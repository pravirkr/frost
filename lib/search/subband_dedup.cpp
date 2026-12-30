#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <dmt/dmt.hpp>

#include <frost/common/numeric.hpp>
#include <frost/search/subband_dedup.hpp>

namespace frost::search {

namespace {

SizeType find_root(std::vector<SizeType>& parent, SizeType x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x         = parent[x];
    }
    return x;
}

void unite(std::vector<SizeType>& parent, SizeType a, SizeType b) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a == b) {
        return;
    }
    if (a < b) {
        parent[b] = a;
    } else {
        parent[a] = b;
    }
}

SizeType abs_diff(SizeType a, SizeType b) noexcept {
    return (a > b) ? (a - b) : (b - a);
}

SizeType channel_span(const Giant& g) noexcept {
    if (g.chan_end < g.chan_begin) {
        return 0;
    }
    return (g.chan_end - g.chan_begin) + 1;
}

bool contains_channels(const Giant& outer, const Giant& inner) noexcept {
    return outer.chan_begin <= inner.chan_begin &&
           outer.chan_end >= inner.chan_end;
}

// A narrow band whose DM step is this many times the wide band's cannot
// confirm the DM, so a match also needs a consistent S/N.
constexpr double kPoorDmStepRatio = 4.0;
// A flat-spectrum event seen at S/N `s` in the wide band reaches about
// `s * sqrt(span_narrow / span_wide)` in the narrow one. Allow this
// factor plus a constant for spectral structure and noise.
constexpr double kSnrConsistencyFactor = 2.0;
constexpr double kSnrConsistencySlack  = 3.0;

// One step is one sample of delay across the band it was computed on.
// Pass 1 keeps the max-S/N trial, which can sit a few boxcars of that
// delay off the other row's DM (`dm_smear` of them; one when it is off,
// and never less than two samples). A NaN DM fails the gate.
bool dm_within_smear(const Giant& a,
                     const Giant& b,
                     const ClusterTolerances& tol,
                     double widest,
                     double step) noexcept {
    if (!is_finite(a.dm) || !is_finite(b.dm)) {
        return false;
    }
    const double smear         = tol.dm_smear > 0.0 ? tol.dm_smear : 1.0;
    const double delay_samples = std::max(2.0, widest);
    return std::abs(a.dm - b.dm) <= (smear * delay_samples * step);
}

// Wider DM, narrower band's frequency span. Times are compared in
// double after the analytic shift so the residual is not an integer
// truncation.
bool on_same_curve(const Giant& a,
                   const Giant& b,
                   const ClusterTolerances& tol,
                   float tsamp) noexcept {
    const SizeType span_a = channel_span(a);
    const SizeType span_b = channel_span(b);
    if (span_a == 0 || span_b == 0) {
        return false;
    }
    if (span_a == span_b) {
        // The same extent from two planes is one FDMT node searched
        // twice (a copied leftover child). Within one plane, pass 1
        // already decided these rows are distinct events. `dm_idx` is a
        // trial on one plane's grid, so the DMs are compared physically.
        if (a.plane == b.plane || a.chan_begin != b.chan_begin ||
            a.chan_end != b.chan_end ||
            abs_diff(a.filter_idx, b.filter_idx) > tol.filter_tol) {
            return false;
        }
        const double step   = subband_dm_step(a.f_low, a.f_high, tsamp);
        const double widest = static_cast<double>(
            std::max(giant_boxcar_width(a), giant_boxcar_width(b)));
        return is_positive_finite(step) &&
               dm_within_smear(a, b, tol, widest, step) &&
               static_cast<double>(abs_diff(a.samp_idx, b.samp_idx)) <=
                   static_cast<double>(tol.time_tol) * widest;
    }
    const bool nested = contains_channels(a, b) || contains_channels(b, a);
    if (!nested) {
        return false;
    }
    const Giant& wide   = span_a > span_b ? a : b;
    const Giant& narrow = span_a > span_b ? b : a;
    if (abs_diff(wide.filter_idx, narrow.filter_idx) > tol.filter_tol) {
        return false;
    }
    // A single pulse is not markedly wider in a narrower sub-band than in its
    // containing band (dispersion smearing is smaller there, and scattering
    // rarely adds more than one width octave). Blocking larger upward jumps
    // stops broad sub-band RFI from linking onto narrow full-band bursts when
    // filter_tol is wide for Pass-1 DM wings.
    if (narrow.filter_idx > wide.filter_idx + 1) {
        return false;
    }
    const double step = subband_dm_step(narrow.f_low, narrow.f_high, tsamp);
    if (!is_positive_finite(step)) {
        return false;
    }
    const double widest = static_cast<double>(
        std::max(giant_boxcar_width(wide), giant_boxcar_width(narrow)));
    if (!dm_within_smear(wide, narrow, tol, widest, step)) {
        return false;
    }
    const double wide_step = subband_dm_step(wide.f_low, wide.f_high, tsamp);
    if (is_positive_finite(wide_step) && step > kPoorDmStepRatio * wide_step) {
        const double expected =
            static_cast<double>(wide.snr) *
            std::sqrt(static_cast<double>(span_a < span_b ? span_a : span_b) /
                      static_cast<double>(std::max(span_a, span_b)));
        if (static_cast<double>(narrow.snr) >
            (kSnrConsistencyFactor * expected) + kSnrConsistencySlack) {
            return false;
        }
    }
    // The DMs passed the gate above, so align the narrow row at every DM
    // between the two rows' DMs: a pulse whose narrow-band emission fits a
    // slightly different DM (spectro-temporal drift, intra-band smearing)
    // projects a time off by the delay of that DM difference across the
    // bands. The narrow row matches when that interval of aligned times
    // comes within the window of the wide row's time.
    const double shift_wide =
        subband_time_shift_samples(wide.dm, wide.f_low, narrow.f_low, tsamp);
    const double shift_narrow =
        subband_time_shift_samples(narrow.dm, wide.f_low, narrow.f_low, tsamp);
    const auto narrow_time   = static_cast<double>(narrow.samp_idx);
    const double lo          = narrow_time + std::min(shift_wide, shift_narrow);
    const double hi          = narrow_time + std::max(shift_wide, shift_narrow);
    const auto wide_time     = static_cast<double>(wide.samp_idx);
    const double delta       = wide_time < lo
                                   ? lo - wide_time
                                   : (wide_time > hi ? wide_time - hi : 0.0);
    const double time_window = static_cast<double>(tol.time_tol) * widest;
    return delta <= time_window;
}

bool wider_extent(const Giant& cand, const Giant& best) noexcept {
    const SizeType span_c = channel_span(cand);
    const SizeType span_b = channel_span(best);
    if (span_c != span_b) {
        return span_c > span_b;
    }
    return cand.snr > best.snr;
}

} // namespace

double subband_time_shift_samples(double dm,
                                  float f_wide,
                                  float f_narrow,
                                  float tsamp) noexcept {
    if (!is_finite(dm) || !is_positive_finite(tsamp) ||
        !is_positive_finite(f_wide) || !is_positive_finite(f_narrow)) {
        return 0.0;
    }
    const auto wide     = static_cast<double>(f_wide);
    const auto narrow   = static_cast<double>(f_narrow);
    const double inv_f2 = (1.0 / (wide * wide)) - (1.0 / (narrow * narrow));
    return (dm * static_cast<double>(dmt::kDispConst) * inv_f2) /
           static_cast<double>(tsamp);
}

double subband_dm_step(float f_low, float f_high, float tsamp) noexcept {
    if (!is_positive_finite(tsamp) || !is_positive_finite(f_low) ||
        !is_finite(f_high) || !(f_high > f_low)) {
        return 0.0;
    }
    const auto lo      = static_cast<double>(f_low);
    const auto hi      = static_cast<double>(f_high);
    const double denom = (1.0 / (lo * lo)) - (1.0 / (hi * hi));
    if (!is_positive_finite(denom)) {
        return 0.0;
    }
    return static_cast<double>(tsamp) /
           (static_cast<double>(dmt::kDispConst) * denom);
}

std::vector<Giant> SubbandDedupPlan::execute(std::span<const Giant> candidates,
                                             const ClusterTolerances& tol,
                                             float tsamp) const {
    return merge(candidates, groups(candidates, tol, tsamp));
}

std::vector<SizeType>
SubbandDedupPlan::groups(std::span<const Giant> candidates,
                         const ClusterTolerances& tol,
                         float tsamp) const {
    const SizeType n = candidates.size();
    if (n == 0) {
        return {};
    }
    if (!is_positive_finite(tsamp)) {
        throw std::invalid_argument("sub-band dedup requires tsamp > 0");
    }

    std::vector<SizeType> group_of(n);
    if (m_mode == ClusterMode::kOff) {
        std::iota(group_of.begin(), group_of.end(), SizeType{0});
        return group_of;
    }
    if (m_mode == ClusterMode::kChain) {
        // Union-find over every matching pair: a quarter reaches the full
        // band through the half it nests in, and a nested row matching two
        // wide rows joins them (on real data mostly DM wings of one pulse).
        std::vector<SizeType> parent(n);
        std::iota(parent.begin(), parent.end(), SizeType{0});
        for (SizeType i = 0; i < n; ++i) {
            for (SizeType j = i + 1; j < n; ++j) {
                if (on_same_curve(candidates[i], candidates[j], tol, tsamp)) {
                    unite(parent, i, j);
                }
            }
        }
        for (SizeType i = 0; i < n; ++i) {
            group_of[i] = find_root(parent, i);
        }
    } else {
        // Rows are placed widest first (then brightest, then input order).
        // A row joins the group of the first placed row it matches, or
        // starts a group. Groups never merge, so a nested row cannot
        // bridge two wide rows that pass 1 kept apart.
        std::vector<SizeType> order(n);
        std::iota(order.begin(), order.end(), SizeType{0});
        std::ranges::stable_sort(order, [&](SizeType x, SizeType y) {
            return wider_extent(candidates[x], candidates[y]);
        });
        for (SizeType k = 0; k < n; ++k) {
            const SizeType i = order[k];
            group_of[i]      = i;
            for (SizeType m = 0; m < k; ++m) {
                const SizeType j = order[m];
                if (on_same_curve(candidates[j], candidates[i], tol, tsamp)) {
                    group_of[i] = group_of[j];
                    break;
                }
            }
        }
    }

    // Label each group by its lowest input index, so rows come out in the
    // order of their earliest member.
    std::vector<SizeType> first_member(n, n);
    for (SizeType i = 0; i < n; ++i) {
        SizeType& first = first_member[group_of[i]];
        first           = std::min(first, i);
    }
    for (SizeType i = 0; i < n; ++i) {
        group_of[i] = first_member[group_of[i]];
    }
    return group_of;
}

std::vector<Giant> SubbandDedupPlan::merge(std::span<const Giant> candidates,
                                           std::span<const SizeType> labels) {
    if (labels.size() != candidates.size()) {
        throw std::invalid_argument("sub-band dedup labels do not match");
    }
    const SizeType n = candidates.size();
    struct Group {
        Giant winner;
        float best_snr      = 0.0F;
        SizeType best_begin = 0;
        SizeType best_end   = 0;
        CandidateLocation best_location;
        std::set<std::pair<SizeType, SizeType>> extents;
        SizeType max_extents = 1; // of a member that is itself a merged row
        std::vector<SizeType> indices;
    };
    std::map<SizeType, Group> best;
    for (SizeType i = 0; i < n; ++i) {
        const auto& cand      = candidates[i];
        const SizeType label  = labels[i];
        auto [it, inserted]   = best.try_emplace(label);
        Group& group          = it->second;
        const float cand_best = cand.best_snr();
        const SizeType cand_b =
            cand.has_best_extent() ? cand.best_chan_begin : cand.chan_begin;
        const SizeType cand_e =
            cand.has_best_extent() ? cand.best_chan_end : cand.chan_end;
        group.extents.emplace(cand.chan_begin, cand.chan_end);
        group.max_extents = std::max(group.max_extents, cand.n_extents);
        group.indices.push_back(i);
        if (inserted) {
            group.winner        = cand;
            group.best_snr      = cand_best;
            group.best_begin    = cand_b;
            group.best_end      = cand_e;
            group.best_location = cand.strongest_location();
            continue;
        }
        const auto members_sum = group.winner.members + cand.members;
        if (wider_extent(cand, group.winner)) {
            group.winner = cand;
        }
        group.winner.members = members_sum;
        if (cand_best > group.best_snr) {
            group.best_snr      = cand_best;
            group.best_begin    = cand_b;
            group.best_end      = cand_e;
            group.best_location = cand.strongest_location();
        }
    }

    const auto build_row = [&](const std::vector<SizeType>& indices,
                               SizeType exclude_idx) {
        Giant winner;
        float best_snr      = 0.0F;
        SizeType best_begin = 0;
        SizeType best_end   = 0;
        CandidateLocation best_location;
        std::set<std::pair<SizeType, SizeType>> extents;
        SizeType max_extents = 1;
        bool first           = true;
        for (const SizeType idx : indices) {
            if (idx == exclude_idx) {
                continue;
            }
            const auto& cand      = candidates[idx];
            const float cand_best = cand.best_snr();
            const SizeType cand_b =
                cand.has_best_extent() ? cand.best_chan_begin : cand.chan_begin;
            const SizeType cand_e =
                cand.has_best_extent() ? cand.best_chan_end : cand.chan_end;
            extents.emplace(cand.chan_begin, cand.chan_end);
            max_extents = std::max(max_extents, cand.n_extents);
            if (first) {
                winner        = cand;
                best_snr      = cand_best;
                best_begin    = cand_b;
                best_end      = cand_e;
                best_location = cand.strongest_location();
                first         = false;
                continue;
            }
            const auto members_sum = winner.members + cand.members;
            if (wider_extent(cand, winner)) {
                winner = cand;
            }
            winner.members = members_sum;
            if (cand_best > best_snr) {
                best_snr      = cand_best;
                best_begin    = cand_b;
                best_end      = cand_e;
                best_location = cand.strongest_location();
            }
        }
        Giant out           = winner;
        out.n_extents       = std::max(extents.size(), max_extents);
        out.snr_best        = best_snr;
        out.best_chan_begin = best_begin;
        out.best_chan_end   = best_end;
        out.location_best   = best_location;
        return out;
    };

    std::vector<Giant> merged;
    merged.reserve(best.size());
    for (auto& [label, group] : best) {
        // If a broad member won best_location, rescue the brightest much
        // narrower member whose S/N exceeds what that broad peak could
        // produce across its channel and width overlap.
        bool found_rescue    = false;
        SizeType rescued_idx = 0;
        const SizeType w_best =
            std::max<SizeType>(group.best_location.filter_width, 1);
        if (w_best >= 4 && group.indices.size() > 1) {
            const SizeType span_best =
                group.best_end >= group.best_begin
                    ? (group.best_end - group.best_begin) + 1
                    : 1;
            for (const SizeType idx : group.indices) {
                const Giant& m     = candidates[idx];
                const auto loc_m   = m.strongest_location();
                const SizeType w_m = std::max<SizeType>(loc_m.filter_width, 1);
                if (4 * w_m > w_best) {
                    continue;
                }
                const SizeType cb_m =
                    m.has_best_extent() ? m.best_chan_begin : m.chan_begin;
                const SizeType ce_m =
                    m.has_best_extent() ? m.best_chan_end : m.chan_end;
                const SizeType span_m = ce_m >= cb_m ? (ce_m - cb_m) + 1 : 1;
                // Only dilute when `best` is narrower in frequency than `m` (a
                // narrow-band peak cannot illuminate channels outside its own
                // band). When `m` is narrower in frequency than `best`, a steep
                // spectrum can concentrate flux in `m`, so do not penalise it.
                const double band_ratio = span_best < span_m
                                              ? static_cast<double>(span_best) /
                                                    static_cast<double>(span_m)
                                              : 1.0;
                const double width_ratio =
                    static_cast<double>(w_m) / static_cast<double>(w_best);
                const double expected = static_cast<double>(group.best_snr) *
                                        std::sqrt(band_ratio * width_ratio);
                constexpr double kNarrowRescueFloor = 6.0;
                if (static_cast<double>(m.best_snr()) <=
                    (kSnrConsistencyFactor * expected) + kNarrowRescueFloor) {
                    continue;
                }
                const auto better = [&]() noexcept {
                    const Giant& rescued = candidates[rescued_idx];
                    if (m.best_snr() != rescued.best_snr()) {
                        return m.best_snr() > rescued.best_snr();
                    }
                    const SizeType r_span = channel_span(rescued);
                    const SizeType m_span = channel_span(m);
                    if (m_span != r_span) {
                        return m_span > r_span;
                    }
                    return std::tie(m.samp_idx, m.dm_idx, m.filter_idx) <
                           std::tie(rescued.samp_idx, rescued.dm_idx,
                                    rescued.filter_idx);
                };
                if (!found_rescue || better()) {
                    rescued_idx  = idx;
                    found_rescue = true;
                }
            }
        }
        if (found_rescue) {
            // Rebuild the primary row without the rescued member so the same
            // detection is never emitted twice and member/extent counts stay
            // exact.
            merged.push_back(build_row(group.indices, rescued_idx));
            merged.push_back(candidates[rescued_idx]);
        } else {
            Giant out     = group.winner;
            out.n_extents = std::max(group.extents.size(), group.max_extents);
            out.snr_best  = group.best_snr;
            out.best_chan_begin = group.best_begin;
            out.best_chan_end   = group.best_end;
            out.location_best   = group.best_location;
            merged.push_back(out);
        }
    }
    return merged;
}

} // namespace frost::search
