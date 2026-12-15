// Shared host-compiled RFI helpers: broadband zero-DM flags, chunked
// reductions (zdot, dropout, Kadane), manual killmask, and IQRM masking.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <frost/common/numeric.hpp>
#include <frost/prepare/rfi.hpp>

#include "lib/internal/device.hpp"
#include "lib/internal/rfi_kernels.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline::device {

namespace {

constexpr float kMadNorm = 0.6744897501960817F;

// Exact zero-centered Gaussian scale from median(|data|) / kMadNorm.
float mad_scale(std::span<const float> data, std::vector<float>& scratch) {
    const SizeType n = data.size();
    if (n == 0) {
        return 0.0F;
    }
    scratch.resize(n);
    for (SizeType i = 0; i < n; ++i) {
        scratch[i] = std::abs(data[i]);
    }
    auto const mid = scratch.begin() + static_cast<IndexType>(n / 2);
    std::nth_element(scratch.begin(), mid, scratch.end());
    float med = *mid;
    if (n % 2 == 0) {
        const float lower = *std::max_element(scratch.begin(), mid);
        med               = (0.5F * lower) + (0.5F * med);
    }
    return med / kMadNorm;
}

void linear_stretch(const float* in,
                    SizeType in_size,
                    float* out,
                    SizeType out_size) {
    if (out_size == 0) {
        return;
    }
    if (in_size == 0) {
        std::fill(out, out + out_size, 0.0F);
        return;
    }
    if (out_size == 1) {
        out[0] = in[0];
        return;
    }
    if (in_size == 1) {
        std::fill(out, out + out_size, in[0]);
        return;
    }
    const double scale =
        static_cast<double>(in_size - 1) / static_cast<double>(out_size - 1);
    for (SizeType i = 0; i < out_size; ++i) {
        const double pos  = static_cast<double>(i) * scale;
        const auto lo     = static_cast<SizeType>(pos);
        const double frac = pos - static_cast<double>(lo);
        const SizeType hi = std::min(lo + 1, in_size - 1);
        out[i] =
            static_cast<float>((static_cast<double>(in[lo]) * (1.0 - frac)) +
                               (static_cast<double>(in[hi]) * frac));
    }
}

void median_scrunch5(const float* in, SizeType in_size, float* out) {
    if (in_size == 0) {
        return;
    }
    if (in_size < 5) {
        out[0] = in[0];
        return;
    }
    const SizeType out_size = in_size / 5;
    for (SizeType i = 0; i < out_size; ++i) {
        const SizeType s = i * 5;
        out[i] = prepare::rfi::kernels::median5(in[s], in[s + 1], in[s + 2],
                                                in[s + 3], in[s + 4]);
    }
}

// Removes a smooth baseline by median-of-5 scrunching to ~count/smooth_radius
// knots and linearly stretching back (with edge extrapolation).
void remove_baseline(std::span<float> data, SizeType smooth_radius) {
    if (smooth_radius == 0) {
        throw std::invalid_argument(
            "broadband_time_flags: smooth_radius must be > 0");
    }
    const SizeType count = data.size();
    if (count == 0) {
        return;
    }
    const auto sample_count =
        (count / smooth_radius) +
        static_cast<SizeType>((count % smooth_radius) >=
                              ((smooth_radius / 2) + (smooth_radius % 2)));
    if (sample_count <= 1) {
        return;
    }
    if (sample_count > (std::numeric_limits<SizeType>::max() - 2) / 2) {
        throw std::invalid_argument(
            "broadband_time_flags: baseline knot count overflows");
    }
    // Round down to sample_count * 5^k in integer arithmetic (safe under
    // -ffast-math).
    SizeType count_round = sample_count;
    while (count_round <= count / 5) {
        count_round *= 5;
    }

    std::vector<float> buf1(count_round);
    std::vector<float> buf2(count_round / 5);
    linear_stretch(data.data(), count, buf1.data(), count_round);
    for (SizeType size = count_round; size > sample_count; size /= 5) {
        median_scrunch5(buf1.data(), size, buf2.data());
        std::swap(buf1, buf2);
    }

    buf2.resize((sample_count * 2) + 2);
    linear_stretch(buf1.data(), sample_count, buf2.data() + 1,
                   sample_count * 2);
    buf2[0] = (2.0F * buf2[1]) - buf2[2];
    buf2[(sample_count * 2) + 1] =
        (2.0F * buf2[sample_count * 2]) - buf2[(sample_count * 2) - 1];

    std::vector<float> baseline(count);
    linear_stretch(buf2.data(), (sample_count * 2) + 2, baseline.data(), count);
    for (SizeType i = 0; i < count; ++i) {
        data[i] -= baseline[i];
    }
}

void prefix_sum(std::span<const float> in, std::vector<float>& out) {
    out.resize(in.size() + 1);
    out[0] = 0.0F;
    std::inclusive_scan(in.begin(), in.end(), out.begin() + 1);
}

void boxcar_sum(const std::vector<float>& prefix,
                SizeType max_width,
                SizeType width,
                std::span<float> out) {
    const SizeType offset = max_width / 2;
    const SizeType ahead  = ((width - 1) / 2) + 1;
    const SizeType behind = width / 2;
    for (SizeType i = 0; i < out.size(); ++i) {
        const SizeType idx = offset + i;
        out[i]             = prefix[idx + ahead] - prefix[idx - behind];
    }
}

} // namespace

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
    remove_baseline(series, smooth_radius);
    std::vector<float> mad_scratch;
    const float rms = mad_scale(series, mad_scratch);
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
        std::vector<float> series_prefix;
        prefix_sum(series, series_prefix);
        const SizeType filtered_len  = n + 1 - boxcar_max;
        const SizeType filter_offset = boxcar_max / 2;
        std::vector<float> filtered(filtered_len);
        std::vector<float> filtered_mask(n, 0.0F);
        std::vector<float> mask_prefix;
        std::vector<float> widened(filtered_len);
        for (SizeType width = 1; width <= boxcar_max; width *= 2) {
            boxcar_sum(series_prefix, boxcar_max, width, filtered);
            const float measured = mad_scale(filtered, mad_scratch);
            const float norm =
                measured > 0.0F ? 1.0F / measured
                                : 1.0F / std::sqrt(static_cast<float>(width));
            std::ranges::fill(filtered_mask, 0.0F);
            for (SizeType i = 0; i < filtered_len; ++i) {
                filtered_mask[filter_offset + i] = static_cast<float>(
                    std::abs(filtered[i] * norm) > threshold);
            }
            prefix_sum(filtered_mask, mask_prefix);
            boxcar_sum(mask_prefix, boxcar_max, width, widened);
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
    std::ranges::fill(a, 0.0F);
    std::ranges::fill(b, 0.0F);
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
    std::ranges::fill(seg_pos, Segment{});
    std::ranges::fill(seg_neg, Segment{});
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
            std::ranges::sort(sorted);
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
        if (lag >= n - 1) {
            break;
        }
    }
    for (auto& v : cast) {
        std::ranges::sort(v);
        const auto [first, last] = std::ranges::unique(v);
        v.erase(first, last);
    }
    for (SizeType i = 0; i < n; ++i) {
        auto& casters = received[i];
        std::ranges::sort(casters);
        const auto [first, last] = std::ranges::unique(casters);
        casters.erase(first, last);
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
