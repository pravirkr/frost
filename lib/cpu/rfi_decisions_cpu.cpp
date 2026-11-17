// Host-compiled RFI decisions shared by RFICleaner and DeviceRfi
// (lib/prepare/rfi_decisions.hpp).

#include "lib/prepare/rfi_decisions.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace frost::prepare::rfi::detail {

void fit_zdot(std::span<const ZdotSums> sums,
              SizeType nchunks,
              SizeType n,
              std::span<float> a,
              std::span<float> b) {
    std::fill(a.begin(), a.end(), 0.0F);
    std::fill(b.begin(), b.end(), 0.0F);
    for (SizeType c = 0; c < n; ++c) {
        ZdotSums s;
        for (SizeType k = 0; k < nchunks; ++k) {
            const auto& p = sums[(k * n) + c];
            s.n += p.n;
            s.sz += p.sz;
            s.ss += p.ss;
            s.sss += p.sss;
            s.szs += p.szs;
        }
        if (s.n < 2.0) {
            continue;
        }
        const double mz    = s.sz / s.n;
        const double ms    = s.ss / s.n;
        const double var_s = (s.sss / s.n) - (ms * ms);
        const double cov   = (s.szs / s.n) - (mz * ms);
        const double slope = var_s > 0.0 ? cov / var_s : 0.0;
        a[c]               = static_cast<float>(slope);
        b[c]               = static_cast<float>(mz - (slope * ms));
    }
}

SizeType dropout_time_flags(std::span<const float> row_std,
                            float min_std_fraction,
                            std::span<uint8_t> time_flags) {
    const SizeType ns = row_std.size();
    if (ns == 0) {
        return 0;
    }
    std::vector<float> spread(row_std.begin(), row_std.end());
    const auto mid = spread.begin() + static_cast<IndexType>(ns / 2);
    std::nth_element(spread.begin(), mid, spread.end());
    const float cut = min_std_fraction * *mid;
    std::vector<uint8_t> drop(ns, 0U);
    for (SizeType t = 0; t < ns; ++t) {
        if (row_std[t] < cut) {
            drop[t] = 1;
            if (t > 0) {
                drop[t - 1] = 1;
            }
            if (t + 1 < ns) {
                drop[t + 1] = 1;
            }
        }
    }
    SizeType added = 0;
    for (SizeType t = 0; t < ns; ++t) {
        if (drop[t] != 0 && time_flags[t] == 0) {
            time_flags[t] = 1;
            ++added;
        }
    }
    return added;
}

void kadane_channel_segments(const KadaneChannelConfig& cfg,
                             double tsamp,
                             SizeType nchunks,
                             SizeType n,
                             std::span<const kernels::KadaneState> pos,
                             std::span<const kernels::KadaneState> neg,
                             std::span<const uint8_t> mask,
                             std::span<Segment> seg_pos,
                             std::span<Segment> seg_neg) {
    const double min_len = static_cast<double>(cfg.min_duration) / tsamp;
    std::fill(seg_pos.begin(), seg_pos.end(), Segment{});
    std::fill(seg_neg.begin(), seg_neg.end(), Segment{});
    const auto accept = [&](const kernels::Run& r, Segment& out) {
        const auto len = static_cast<double>(r.length());
        if (len > 0.0 && len >= min_len &&
            r.sum / std::sqrt(len) > cfg.threshold) {
            out = {r.start, r.end};
        }
    };
#pragma omp parallel for schedule(static)
    for (SizeType c = 0; c < n; ++c) {
        if (mask[c] == 0) {
            continue;
        }
        kernels::KadaneState p;
        kernels::KadaneState q;
        for (SizeType k = 0; k < nchunks; ++k) {
            p = kernels::KadaneState::combine(p, pos[(k * n) + c]);
            q = kernels::KadaneState::combine(q, neg[(k * n) + c]);
        }
        accept(p.best, seg_pos[c]);
        accept(q.best, seg_neg[c]);
    }
}

} // namespace frost::prepare::rfi::detail
