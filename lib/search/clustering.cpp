#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include <frost/search/clustering.hpp>
#include <frost/search/subband_dedup.hpp>

namespace frost::search {

namespace {
SizeType abs_diff(SizeType a, SizeType b) noexcept {
    return (a > b) ? (a - b) : (b - a);
}

// A mathematical tolerance wider than the sample-index domain accepts every
// representable distance. Wrapping the product would instead narrow it.
SizeType time_reach(SizeType width, SizeType time_tol) noexcept {
    constexpr auto kMax = std::numeric_limits<SizeType>::max();
    return time_tol != 0 && width > kMax / time_tol ? kMax : width * time_tol;
}

// The DM smear test of are_coincident(), given the band's dispersive DM step
// (> 0) and the wider boxcar of the pair. Shared with the indexed clustering
// so both paths stay bit-identical.
bool within_dm_smear(const Giant& a,
                     const Giant& b,
                     const ClusterTolerances& tol,
                     double step,
                     SizeType widest) noexcept {
    const double ddm =
        std::abs(static_cast<double>(a.dm) - static_cast<double>(b.dm));
    double growth = 1.0;
    if (tol.snr_floor > 0.0) {
        const double ratio =
            static_cast<double>(std::max(a.snr, b.snr)) / tol.snr_floor;
        growth = std::max(1.0, std::sqrt(std::max(0.0, (ratio * ratio) - 1.0)));
    }
    return ddm <= tol.dm_smear * static_cast<double>(widest) * step * growth;
}
} // namespace

bool are_coincident(const Giant& a,
                    const Giant& b,
                    SizeType time_tol,
                    SizeType filter_tol,
                    SizeType dm_tol) noexcept {
    const auto width_of = [](const Giant& g) { return giant_boxcar_width(g); };
    if (a.plane != b.plane || a.chan_begin != b.chan_begin ||
        a.chan_end != b.chan_end) {
        return false;
    }
    const SizeType widest          = std::max(width_of(a), width_of(b));
    const SizeType scaled_time_tol = time_reach(widest, time_tol);
    return abs_diff(a.samp_idx, b.samp_idx) <= scaled_time_tol &&
           abs_diff(a.filter_idx, b.filter_idx) <= filter_tol &&
           abs_diff(a.dm_idx, b.dm_idx) <= dm_tol;
}

bool are_coincident(const Giant& a,
                    const Giant& b,
                    const ClusterTolerances& tol) noexcept {
    if (!are_coincident(a, b, tol.time_tol, tol.filter_tol, tol.dm_tol)) {
        return false;
    }
    if (!(tol.dm_smear > 0.0) || !(tol.tsamp > 0.0) ||
        abs_diff(a.dm_idx, b.dm_idx) <= 1) {
        return true;
    }
    const double step =
        subband_dm_step(a.f_low, a.f_high, static_cast<float>(tol.tsamp));
    if (!(step > 0.0)) {
        return true; // no dispersive delay to scale by
    }
    return within_dm_smear(
        a, b, tol, step,
        std::max(giant_boxcar_width(a), giant_boxcar_width(b)));
}

namespace {

SizeType find_root(std::vector<SizeType>& parent, SizeType x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]]; // path halving
        x         = parent[x];
    }
    return x;
}

// Largest sample distance at which two giants can coincide: the time
// tolerance scales with the wider boxcar of the pair.
SizeType max_time_reach(std::span<const Giant> candidates, SizeType time_tol) {
    SizeType widest = 1;
    for (const auto& g : candidates) {
        widest = std::max(widest, giant_boxcar_width(g));
    }
    return time_reach(widest, time_tol);
}

} // namespace

std::vector<SizeType>
ClusterLabelPlan::execute(std::span<const Giant> candidates,
                          const ClusterTolerances& tol) const {
    const SizeType n = candidates.size();
    std::vector<SizeType> labels(n);
    std::iota(labels.begin(), labels.end(), SizeType{0});
    if (n < 2) {
        return labels;
    }
    constexpr auto kMax  = std::numeric_limits<SizeType>::max();
    const SizeType reach = max_time_reach(candidates, tol.time_tol);

    // Sort indices by sample once; stable counting-sort into DM bins below
    // preserves ascending sample order inside every bin.
    std::vector<SizeType> by_time(n);
    std::iota(by_time.begin(), by_time.end(), SizeType{0});
    std::stable_sort(by_time.begin(), by_time.end(),
                     [&](SizeType a, SizeType b) {
                         return candidates[a].samp_idx < candidates[b].samp_idx;
                     });

    SizeType min_dm = candidates[0].dm_idx;
    SizeType max_dm = min_dm;
    for (SizeType i = 1; i < n; ++i) {
        min_dm = std::min(min_dm, candidates[i].dm_idx);
        max_dm = std::max(max_dm, candidates[i].dm_idx);
    }
    const SizeType dm_span = max_dm - min_dm;
    SizeType bin_width     = dm_span == 0 ? 1 : dm_span + 1;
    SizeType nbins         = 1;
    if (n >= 64 && dm_span > 0 && tol.dm_tol < dm_span) {
        constexpr SizeType kTargetBinWidth = 64;
        constexpr SizeType kMaxBins        = 4096;
        bin_width =
            std::max<SizeType>(1, std::min(tol.dm_tol, kTargetBinWidth));
        if (dm_span / bin_width >= kMaxBins) {
            bin_width = (dm_span / kMaxBins) + 1;
        }
        nbins = (dm_span / bin_width) + 1;
    }
    const auto bin_of = [&](SizeType dm_idx) noexcept -> SizeType {
        return nbins == 1 ? 0 : (dm_idx - min_dm) / bin_width;
    };
    const auto dm_bin_range =
        [&](SizeType dm_idx) noexcept -> std::pair<SizeType, SizeType> {
        if (nbins == 1) {
            return {0, 0};
        }
        const SizeType lo_dm = dm_idx > tol.dm_tol ? dm_idx - tol.dm_tol : 0;
        const SizeType hi_dm = tol.dm_tol > kMax - dm_idx
                                   ? max_dm
                                   : std::min(max_dm, dm_idx + tol.dm_tol);
        const SizeType b_lo = lo_dm > min_dm ? (lo_dm - min_dm) / bin_width : 0;
        const SizeType b_hi =
            hi_dm >= min_dm ? std::min(nbins - 1, (hi_dm - min_dm) / bin_width)
                            : 0;
        return {b_lo, b_hi};
    };

    // CSR layout grouped by DM bin, with each bin ordered by ascending
    // samp_idx so time-window queries binary-search only nearby DM bins.
    std::vector<SizeType> bin_begin(nbins + 1, 0);
    for (SizeType i = 0; i < n; ++i) {
        ++bin_begin[bin_of(candidates[i].dm_idx) + 1];
    }
    for (SizeType b = 0; b < nbins; ++b) {
        bin_begin[b + 1] += bin_begin[b];
    }
    std::vector<SizeType> cursor = bin_begin;
    std::vector<SizeType> b_orig(n);
    std::vector<SizeType> b_samp(n);
    std::vector<SizeType> b_dm(n);
    std::vector<SizeType> b_filter(n);
    std::vector<SizeType> b_width(n);
    for (const SizeType orig : by_time) {
        const Giant& g     = candidates[orig];
        const SizeType pos = cursor[bin_of(g.dm_idx)]++;
        b_orig[pos]        = orig;
        b_samp[pos]        = g.samp_idx;
        b_dm[pos]          = g.dm_idx;
        b_filter[pos]      = g.filter_idx;
        b_width[pos]       = giant_boxcar_width(g);
    }

    // Precompute the per-plane dispersive DM step when all candidates share one
    // subband (the common case inside postprocess) so the inner loop avoids
    // repeated subband_dm_step() divisions while staying bit-identical.
    const bool use_dm_smear = tol.dm_smear > 0.0 && tol.tsamp > 0.0;
    bool uniform_band       = use_dm_smear;
    const float ref_f_low   = candidates[0].f_low;
    const float ref_f_high  = candidates[0].f_high;
    if (uniform_band) {
        for (SizeType i = 1; i < n; ++i) {
            if (candidates[i].f_low != ref_f_low ||
                candidates[i].f_high != ref_f_high) {
                uniform_band = false;
                break;
            }
        }
    }
    const double uniform_step =
        uniform_band ? subband_dm_step(ref_f_low, ref_f_high,
                                       static_cast<float>(tol.tsamp))
                     : 0.0;
    const auto coincident_pair = [&](const Giant& a, const Giant& b,
                                     SizeType widest) noexcept -> bool {
        if (a.plane != b.plane || a.chan_begin != b.chan_begin ||
            a.chan_end != b.chan_end) {
            return false;
        }
        if (!use_dm_smear || abs_diff(a.dm_idx, b.dm_idx) <= 1) {
            return true;
        }
        const double step =
            uniform_band ? uniform_step
                         : subband_dm_step(a.f_low, a.f_high,
                                           static_cast<float>(tol.tsamp));
        if (!(step > 0.0)) {
            return true;
        }
        return within_dm_smear(a, b, tol, step, widest);
    };

    if (m_mode == ClusterMode::kChain) {
        // Pair (pos, q) is tested once from the wider giant (ties: the lower
        // CSR index), over that giant's own time window and only across DM
        // bins within tol.dm_tol. Because unite() always chooses the smaller
        // original index as root, component labels are independent of pair
        // order.
        std::vector<SizeType> parent = labels;
        for (SizeType pos = 0; pos < n; ++pos) {
            const SizeType w        = b_width[pos];
            const SizeType own      = time_reach(w, tol.time_tol);
            const SizeType reach_r  = std::min(own, reach);
            const SizeType s        = b_samp[pos];
            const SizeType s_lo     = s > reach_r ? s - reach_r : 0;
            const SizeType s_hi     = reach_r > kMax - s ? kMax : s + reach_r;
            const SizeType d        = b_dm[pos];
            const SizeType f        = b_filter[pos];
            const SizeType i        = b_orig[pos];
            const Giant& gi         = candidates[i];
            SizeType root_i         = find_root(parent, i);
            const auto [b_lo, b_hi] = dm_bin_range(d);
            for (SizeType nb = b_lo; nb <= b_hi; ++nb) {
                const auto begin = bin_begin[nb];
                const auto end   = bin_begin[nb + 1];
                if (begin == end) {
                    continue;
                }
                const auto first = static_cast<SizeType>(
                    std::lower_bound(
                        b_samp.begin() + static_cast<std::ptrdiff_t>(begin),
                        b_samp.begin() + static_cast<std::ptrdiff_t>(end),
                        s_lo) -
                    b_samp.begin());
                for (SizeType q = first; q < end && b_samp[q] <= s_hi; ++q) {
                    if (b_width[q] > w || (b_width[q] == w && q <= pos)) {
                        continue;
                    }
                    if (abs_diff(d, b_dm[q]) > tol.dm_tol ||
                        abs_diff(f, b_filter[q]) > tol.filter_tol) {
                        continue;
                    }
                    const SizeType j      = b_orig[q];
                    const SizeType root_j = find_root(parent, j);
                    if (root_i != root_j &&
                        coincident_pair(gi, candidates[j], w)) {
                        if (root_i < root_j) {
                            parent[root_j] = root_i;
                        } else {
                            parent[root_i] = root_j;
                            root_i         = root_j;
                        }
                    }
                }
            }
        }
        for (SizeType i = 0; i < n; ++i) {
            labels[i] = find_root(parent, i);
        }
        return labels;
    }

    // Seeded: brightest first, ties by index.
    std::vector<SizeType> by_snr(n);
    std::iota(by_snr.begin(), by_snr.end(), SizeType{0});
    std::stable_sort(by_snr.begin(), by_snr.end(), [&](SizeType a, SizeType b) {
        return candidates[a].snr > candidates[b].snr;
    });
    std::vector<uint8_t> assigned(n, 0);
    for (const SizeType seed : by_snr) {
        if (assigned[seed] != 0) {
            continue;
        }
        assigned[seed]          = 1;
        labels[seed]            = seed;
        const Giant& g_seed     = candidates[seed];
        const SizeType s0       = g_seed.samp_idx;
        const SizeType d0       = g_seed.dm_idx;
        const SizeType f0       = g_seed.filter_idx;
        const SizeType w0       = giant_boxcar_width(g_seed);
        const SizeType s_lo     = s0 > reach ? s0 - reach : 0;
        const SizeType s_hi     = reach > kMax - s0 ? kMax : s0 + reach;
        const auto [b_lo, b_hi] = dm_bin_range(d0);
        for (SizeType nb = b_lo; nb <= b_hi; ++nb) {
            const auto begin = bin_begin[nb];
            const auto end   = bin_begin[nb + 1];
            if (begin == end) {
                continue;
            }
            const auto first = static_cast<SizeType>(
                std::lower_bound(
                    b_samp.begin() + static_cast<std::ptrdiff_t>(begin),
                    b_samp.begin() + static_cast<std::ptrdiff_t>(end), s_lo) -
                b_samp.begin());
            for (SizeType q = first; q < end && b_samp[q] <= s_hi; ++q) {
                if (abs_diff(d0, b_dm[q]) > tol.dm_tol ||
                    abs_diff(f0, b_filter[q]) > tol.filter_tol) {
                    continue;
                }
                const SizeType widest = std::max(w0, b_width[q]);
                if (abs_diff(s0, b_samp[q]) >
                    time_reach(widest, tol.time_tol)) {
                    continue;
                }
                const SizeType j = b_orig[q];
                if (assigned[j] == 0 &&
                    coincident_pair(g_seed, candidates[j], widest)) {
                    assigned[j] = 1;
                    labels[j]   = seed;
                }
            }
        }
    }
    return labels;
}

} // namespace frost::search
