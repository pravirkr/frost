// Shared host-compiled RFI helpers: broadband zero-DM flags, chunked
// reductions (zdot, dropout, Kadane), manual killmask, and IQRM masking.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <frost/common/numeric.hpp>
#include <frost/prepare/rfi.hpp>
#include <frost/utils/stats.hpp>

#include "lib/cpu/rfi_kernels.hpp"
#include "lib/prepare/device_rfi.hpp"
#include "lib/prepare/rfi_decisions.hpp"

namespace frost::pipeline::device {

SizeType broadband_time_flags(std::vector<float> series,
                              SizeType smooth_radius,
                              float threshold,
                              SizeType boxcar_max,
                              std::span<uint8_t> flags) {
    const SizeType n = series.size();
    if (flags.size() < n) {
        throw std::invalid_argument(
            "broadband flags are shorter than the series");
    }
    stats::BaselineFilterPlan baseline;
    baseline.execute(series.data(), n, smooth_radius);
    const float rms = stats::estimate_scale(series.data(), n, "mad");
    if (!(rms > 0.0F)) {
        return 0;
    }
    for (auto& v : series) {
        v /= rms;
    }

    std::vector<uint8_t> mask(n, 0);
    for (SizeType t = 0; t < n; ++t) {
        mask[t] = static_cast<uint8_t>(std::abs(series[t]) > threshold);
    }
    if (n > boxcar_max && boxcar_max > 1) {
        stats::MatchedFilterPlan series_filter;
        series_filter.prepare(series.data(), n, boxcar_max);
        const SizeType filtered_len  = n + 1 - boxcar_max;
        const SizeType filter_offset = boxcar_max / 2;
        std::vector<float> filtered(filtered_len);
        std::vector<float> filtered_mask(n, 0.0F);
        std::vector<float> widened(filtered_len);
        for (SizeType width = 1; width <= boxcar_max; width *= 2) {
            series_filter.execute(filtered.data(), width);
            const float measured =
                stats::estimate_scale(filtered.data(), filtered_len, "mad");
            const float norm =
                measured > 0.0F ? 1.0F / measured
                                : 1.0F / std::sqrt(static_cast<float>(width));
            std::fill(filtered_mask.begin(), filtered_mask.end(), 0.0F);
            for (SizeType i = 0; i < filtered_len; ++i) {
                filtered_mask[filter_offset + i] = static_cast<float>(
                    std::abs(filtered[i] * norm) > threshold);
            }
            stats::MatchedFilterPlan mask_filter;
            mask_filter.prepare(filtered_mask.data(), n, boxcar_max);
            mask_filter.execute(widened.data(), width);
            for (SizeType i = 0; i < filtered_len; ++i) {
                if (widened[i] > 0.5F) {
                    mask[filter_offset + i] = 1;
                }
            }
        }
    }
    SizeType count = 0;
    for (SizeType t = 0; t < n; ++t) {
        if (mask[t] != 0 && flags[t] == 0) {
            flags[t] = 1;
            ++count;
        }
    }
    return count;
}

} // namespace frost::pipeline::device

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

namespace frost::prepare::rfi {

void apply_manual_killmask(std::span<uint8_t> killmask,
                           std::span<const ChannelRange> channel_zaps) {
    if (killmask.empty()) {
        return;
    }
    for (const auto& range : channel_zaps) {
        const auto end = std::min(range.end, killmask.size() - 1);
        for (SizeType c = range.start; c <= end; ++c) {
            killmask[c] = 0;
        }
    }
}

std::vector<uint8_t> iqrm_mask(std::span<const float> x,
                               SizeType radius,
                               float threshold,
                               std::span<const uint8_t> ignore) {
    const SizeType n = x.size();
    if (radius == 0) {
        throw std::invalid_argument("iqrm_mask: radius must be > 0");
    }
    if (!is_positive_finite(threshold)) {
        throw std::invalid_argument("iqrm_mask: threshold must be > 0");
    }
    if (!ignore.empty() && ignore.size() != n) {
        throw std::invalid_argument("iqrm_mask: ignore size must match x");
    }
    std::vector<uint8_t> mask(n, 0);
    if (n == 0) {
        return mask;
    }
    const auto ignored = [&](SizeType i) {
        return !ignore.empty() && ignore[i] != 0;
    };

    std::vector<std::vector<SizeType>> cast(n);
    std::vector<std::vector<SizeType>> received(n);
    std::vector<double> diff(n);
    std::vector<uint8_t> valid(n);
    std::vector<double> sorted;
    const auto ni          = static_cast<IndexType>(n);
    const auto clamp_index = [&](IndexType i) {
        return static_cast<SizeType>(std::clamp<IndexType>(i, 0, ni - 1));
    };
    for (SizeType lag = 1; lag <= radius;
         lag          = std::max(lag + lag / 2, lag + 1)) {
        for (const IndexType k :
             {static_cast<IndexType>(lag), -static_cast<IndexType>(lag)}) {
            sorted.clear();
            for (IndexType i = 0; i < ni; ++i) {
                const SizeType j = clamp_index(i - k);
                const auto ui    = static_cast<SizeType>(i);
                valid[ui] = static_cast<uint8_t>(!ignored(ui) && !ignored(j));
                diff[ui] =
                    static_cast<double>(x[ui]) - static_cast<double>(x[j]);
                if (valid[ui] != 0) {
                    sorted.push_back(diff[ui]);
                }
            }
            if (sorted.empty()) {
                continue;
            }
            std::sort(sorted.begin(), sorted.end());
            const double q1  = kernels::quantile_sorted(sorted, 0.25);
            const double med = kernels::quantile_sorted(sorted, 0.5);
            const double q3  = kernels::quantile_sorted(sorted, 0.75);
            const double cut =
                static_cast<double>(threshold) * (q3 - q1) / 1.349;
            for (IndexType i = 0; i < ni; ++i) {
                const auto ui = static_cast<SizeType>(i);
                if (valid[ui] != 0 && diff[ui] - med > cut) {
                    const SizeType j = clamp_index(i - k);
                    cast[j].push_back(ui);
                    received[ui].push_back(j);
                }
            }
        }
        if (lag >= n - 1)
            break;
    }
    for (auto& v : cast) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    for (SizeType i = 0; i < n; ++i) {
        auto& casters = received[i];
        std::sort(casters.begin(), casters.end());
        casters.erase(std::unique(casters.begin(), casters.end()),
                      casters.end());
        for (const SizeType j : casters) {
            if (cast[j].size() < casters.size()) {
                mask[i] = 1;
                break;
            }
        }
        if (ignored(i)) {
            mask[i] = 1;
        }
    }
    return mask;
}

} // namespace frost::prepare::rfi
