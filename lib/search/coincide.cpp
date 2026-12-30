#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <frost/common/numeric.hpp>
#include <frost/search/clustering.hpp>
#include <frost/search/coincide.hpp>

namespace frost::search {

namespace {

void validate_config(const CoincideConfig& cfg) {
    if (!is_finite(cfg.time_tol_s) || cfg.time_tol_s < 0.0) {
        throw std::invalid_argument(
            "coincide time_tol_s must be finite and >= 0");
    }
    if (!is_finite(cfg.dm_tol) || cfg.dm_tol < 0.0) {
        throw std::invalid_argument("coincide dm_tol must be finite and >= 0");
    }
    if (!is_finite(cfg.dm_smear) || cfg.dm_smear < 0.0) {
        throw std::invalid_argument(
            "coincide dm_smear must be finite and >= 0");
    }
    if (!is_finite(cfg.snr_floor) || cfg.snr_floor < 0.0) {
        throw std::invalid_argument(
            "coincide snr_floor must be finite and >= 0");
    }
    if (!is_finite(cfg.snr_min) || cfg.snr_min < 0.0F) {
        throw std::invalid_argument("coincide snr_min must be finite and >= 0");
    }
    if (!is_finite(cfg.tsamp) || cfg.tsamp < 0.0) {
        throw std::invalid_argument("coincide tsamp must be finite and >= 0");
    }
}

SizeType find_root(std::vector<SizeType>& parent, SizeType x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x         = parent[x];
    }
    return x;
}

bool bands_overlap(const Giant& a, const Giant& b) noexcept {
    const bool a_has = a.f_high > 0.0F && a.f_low <= a.f_high;
    const bool b_has = b.f_high > 0.0F && b.f_low <= b.f_high;
    if (!a_has || !b_has) {
        return true;
    }
    return a.f_low <= b.f_high && b.f_low <= a.f_high;
}

double resolve_tsamp(std::span<const BeamCandidate> candidates,
                     std::span<const SizeType> active,
                     const CoincideConfig& cfg) noexcept {
    if (cfg.tsamp > 0.0) {
        return cfg.tsamp;
    }
    for (const SizeType idx : active) {
        const auto& c = candidates[idx];
        if (is_finite(c.tsamp) && c.tsamp > 0.0) {
            return c.tsamp;
        }
    }
    for (const SizeType idx : active) {
        const auto& c = candidates[idx];
        if (c.giant.samp_idx > 0 && is_finite(c.time_s) && c.time_s > 0.0) {
            return c.time_s / static_cast<double>(c.giant.samp_idx);
        }
    }
    return 1e-3;
}

// The candidate's own width when the caller knows it; else `width_best`, which
// for a merged row can be that of another sub-band's detection.
SizeType candidate_width(const Giant& g) noexcept {
    if (g.filter_width > 0) {
        return g.filter_width;
    }
    if (g.location_best && g.location_best->filter_width > 0) {
        return g.location_best->filter_width;
    }
    return giant_boxcar_width(g);
}

bool better_primary(const BeamCandidate& a,
                    SizeType idx_a,
                    const BeamCandidate& b,
                    SizeType idx_b) noexcept {
    const float sa = a.giant.best_snr();
    const float sb = b.giant.best_snr();
    if (sa != sb) {
        return sa > sb;
    }
    if (a.giant.snr != b.giant.snr) {
        return a.giant.snr > b.giant.snr;
    }
    if (a.beam_id != b.beam_id) {
        return a.beam_id < b.beam_id;
    }
    return idx_a < idx_b;
}

} // namespace

std::vector<CoincidentEvent>
coincide_beams(std::span<const BeamCandidate> candidates,
               const CoincideConfig& cfg) {
    validate_config(cfg);

    std::vector<SizeType> active;
    active.reserve(candidates.size());
    for (SizeType i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        if (!is_finite(c.time_s)) {
            throw std::invalid_argument(
                "coincide candidate time_s must be finite");
        }
        if (cfg.snr_min > 0.0F && c.giant.best_snr() < cfg.snr_min) {
            continue;
        }
        active.push_back(i);
    }

    const SizeType n = active.size();
    if (n == 0) {
        return {};
    }

    const double ref_tsamp = resolve_tsamp(candidates, active, cfg);

    // Order active candidates by ascending aligned arrival time.
    std::vector<SizeType> order(n);
    std::iota(order.begin(), order.end(), SizeType{0});
    std::ranges::stable_sort(order, [&](SizeType a, SizeType b) {
        return candidates[active[a]].time_s < candidates[active[b]].time_s;
    });

    const double t_min = candidates[active[order.front()]].time_s;

    std::vector<SizeType> norm_samp(n);
    std::vector<SizeType> widths(n);
    SizeType max_width = 1;
    for (SizeType k = 0; k < n; ++k) {
        const auto& c    = candidates[active[k]];
        const double dt  = std::max(0.0, c.time_s - t_min);
        const double smp = std::round(dt / ref_tsamp);
        norm_samp[k] =
            smp > static_cast<double>(std::numeric_limits<SizeType>::max() / 2)
                ? std::numeric_limits<SizeType>::max() / 2
                : static_cast<SizeType>(smp);
        widths[k] = candidate_width(c.giant);
        max_width = std::max(max_width, widths[k]);
    }

    const double max_reach_s = cfg.time_tol_s > 0.0
                                   ? cfg.time_tol_s
                                   : ((static_cast<double>(max_width) *
                                       static_cast<double>(cfg.time_tol)) +
                                      1.0) *
                                         ref_tsamp;

    const ClusterTolerances tol{
        .time_tol   = cfg.time_tol_s > 0.0 ? SizeType{0} : cfg.time_tol,
        .filter_tol = cfg.filter_tol,
        .dm_tol     = SizeType{2},
        .dm_smear   = cfg.dm_tol > 0.0 ? 0.0 : cfg.dm_smear,
        .tsamp      = ref_tsamp,
        .snr_floor  = cfg.snr_floor,
    };

    std::vector<SizeType> parent(n);
    std::iota(parent.begin(), parent.end(), SizeType{0});

    for (SizeType p = 0; p < n; ++p) {
        const SizeType ka = order[p];
        const auto& ca    = candidates[active[ka]];
        SizeType root_a   = find_root(parent, ka);

        for (SizeType q = p + 1; q < n; ++q) {
            const SizeType kb = order[q];
            const auto& cb    = candidates[active[kb]];
            if (cb.time_s - ca.time_s > max_reach_s) {
                break;
            }
            if (ca.beam_id == cb.beam_id) {
                continue;
            }
            const SizeType root_b = find_root(parent, kb);
            if (root_a == root_b) {
                continue;
            }
            if (!bands_overlap(ca.giant, cb.giant)) {
                continue;
            }
            if (cfg.time_tol_s > 0.0 &&
                std::abs(cb.time_s - ca.time_s) > cfg.time_tol_s) {
                continue;
            }
            if (cfg.dm_tol > 0.0 &&
                std::abs(cb.giant.dm - ca.giant.dm) > cfg.dm_tol) {
                continue;
            }

            // Build common-plane copies and delegate to `are_coincident`.
            Giant ga;
            Giant gb;
            ga.snr          = ca.giant.best_snr();
            gb.snr          = cb.giant.best_snr();
            ga.dm           = ca.giant.dm;
            gb.dm           = cb.giant.dm;
            ga.filter_idx   = ca.giant.filter_idx;
            gb.filter_idx   = cb.giant.filter_idx;
            ga.filter_width = widths[ka];
            gb.filter_width = widths[kb];
            if (cfg.time_tol_s == 0.0) {
                ga.samp_idx = norm_samp[ka];
                gb.samp_idx = norm_samp[kb];
            }
            if (cfg.dm_tol == 0.0 && ga.dm != gb.dm) {
                ga.dm_idx = 0;
                gb.dm_idx = 2; // force physical DM smear evaluation
            }
            const float ov_lo = std::max(ca.giant.f_low, cb.giant.f_low);
            const float ov_hi = std::min(ca.giant.f_high, cb.giant.f_high);
            if (ov_hi > ov_lo && ov_lo > 0.0F) {
                ga.f_low = gb.f_low = ov_lo;
                ga.f_high = gb.f_high = ov_hi;
            } else {
                ga.f_low  = ca.giant.f_low;
                ga.f_high = ca.giant.f_high;
                gb.f_low  = cb.giant.f_low;
                gb.f_high = cb.giant.f_high;
            }

            if (are_coincident(ga, gb, tol)) {
                if (root_a < root_b) {
                    parent[root_b] = root_a;
                } else {
                    parent[root_a] = root_b;
                    root_a         = root_b;
                }
            }
        }
    }

    // Group members by connected-component root.
    std::unordered_map<SizeType, SizeType> root_to_event;
    std::vector<CoincidentEvent> events;
    for (SizeType k = 0; k < n; ++k) {
        const SizeType root    = find_root(parent, k);
        const auto [it, added] = root_to_event.try_emplace(root, events.size());
        if (added) {
            events.emplace_back();
        }
        events[it->second].members.push_back(active[k]);
    }

    for (auto& ev : events) {
        std::ranges::sort(ev.members);
        SizeType best_idx = ev.members.front();
        ev.beams.reserve(ev.members.size());
        for (const SizeType idx : ev.members) {
            ev.beams.push_back(candidates[idx].beam_id);
            if (better_primary(candidates[idx], idx, candidates[best_idx],
                               best_idx)) {
                best_idx = idx;
            }
        }
        std::ranges::sort(ev.beams);
        ev.beams.erase(std::ranges::unique(ev.beams).begin(), ev.beams.end());
        ev.nbeams         = ev.beams.size();
        ev.is_rfi         = cfg.max_beams > 0 && ev.nbeams > cfg.max_beams;
        ev.primary_index  = best_idx;
        ev.primary_beam   = candidates[best_idx].beam_id;
        ev.representative = candidates[best_idx].giant;
        ev.time_s         = candidates[best_idx].time_s;
    }

    std::ranges::sort(events,
                      [](const CoincidentEvent& a, const CoincidentEvent& b) {
                          if (a.time_s != b.time_s) {
                              return a.time_s < b.time_s;
                          }
                          const float sa = a.representative.best_snr();
                          const float sb = b.representative.best_snr();
                          if (sa != sb) {
                              return sa > sb;
                          }
                          if (a.primary_beam != b.primary_beam) {
                              return a.primary_beam < b.primary_beam;
                          }
                          return a.primary_index < b.primary_index;
                      });

    return events;
}

} // namespace frost::search
