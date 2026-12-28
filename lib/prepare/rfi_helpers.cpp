// RFI decisions made on the host for both cleaners, from the statistics each
// measured: channel masks, time flags, zero-DM fits and Kadane segments.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <frost/common/numeric.hpp>
#include <frost/prepare/rfi.hpp>

#include "lib/internal/rfi_kernels.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::prepare::rfi::detail {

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

// Both sizes are at least 2.
void linear_stretch(const float* in,
                    SizeType in_size,
                    float* out,
                    SizeType out_size) {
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
    const SizeType out_size = in_size / 5;
    for (SizeType i = 0; i < out_size; ++i) {
        const SizeType s = i * 5;
        out[i] =
            kernels::median5(in[s], in[s + 1], in[s + 2], in[s + 3], in[s + 4]);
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

// Flags channels whose statistic lies more than `k` IQRs outside
// [Q1, Q3] across the `good` channels. Does nothing when the IQR is 0.
void flag_iqr_outliers(std::span<const double> stat,
                       std::span<const uint8_t> good,
                       double k,
                       std::span<uint8_t> flags) {
    std::vector<double> vals;
    vals.reserve(stat.size());
    for (SizeType c = 0; c < stat.size(); ++c) {
        if (good[c] != 0) {
            vals.push_back(stat[c]);
        }
    }
    if (vals.size() < 4) {
        return;
    }
    std::ranges::sort(vals);
    const double q1  = kernels::quantile_sorted(vals, 0.25);
    const double q3  = kernels::quantile_sorted(vals, 0.75);
    const double iqr = q3 - q1;
    if (!(iqr > 0.0)) {
        return;
    }
    const double lo = q1 - (k * iqr);
    const double hi = q3 + (k * iqr);
    for (SizeType c = 0; c < stat.size(); ++c) {
        if (good[c] != 0 && (stat[c] < lo || stat[c] > hi)) {
            flags[c] = 1;
        }
    }
}

// Flags channels whose combined-window moments are IQR outliers.
void flag_moment_outliers(const RfiConfig& cfg,
                          SizeType n,
                          SizeType nwin,
                          std::span<const detail::MomentSums> moments,
                          std::span<const uint8_t> mask,
                          std::span<uint8_t> flags) {
    const auto& mc = cfg.moments;
    std::vector<double> mean(n, 0.0);
    std::vector<double> stdev(n, 0.0);
    std::vector<double> skew(n, 0.0);
    std::vector<double> kurt(n, 0.0);
    std::vector<double> acf(n, 0.0);
    std::vector<uint8_t> good(n, 0U);
    for (SizeType c = 0; c < n; ++c) {
        if (mask[c] == 0) {
            continue;
        }
        detail::MomentSums s;
        double lag_pairs = 0.0;
        for (SizeType w = 0; w < nwin; ++w) {
            const auto& sw = moments[(w * n) + c];
            s.n += sw.n;
            s.s1 += sw.s1;
            s.s2 += sw.s2;
            s.s3 += sw.s3;
            s.s4 += sw.s4;
            s.lag += sw.lag;
            lag_pairs += std::max(sw.n - 1.0, 0.0);
        }
        if (s.n < 2.0) {
            continue;
        }
        const double m1  = s.s1 / s.n;
        const double m2  = s.s2 / s.n;
        const double m3  = s.s3 / s.n;
        const double m4  = s.s4 / s.n;
        const double var = m2 - (m1 * m1);
        if (!(var > 0.0)) {
            continue;
        }
        good[c]  = 1;
        mean[c]  = m1;
        stdev[c] = std::sqrt(var);
        skew[c] =
            (m3 - (3.0 * m1 * m2) + (2.0 * m1 * m1 * m1)) / (var * stdev[c]);
        kurt[c] = ((m4 - (4.0 * m1 * m3) + (6.0 * m1 * m1 * m2) -
                    (3.0 * m1 * m1 * m1 * m1)) /
                   (var * var)) -
                  3.0;
        acf[c] =
            lag_pairs > 0.0 ? ((s.lag / lag_pairs) - (m1 * m1)) / var : 0.0;
    }
    const double k = mc.threshold;
    for (const auto* stat : {&mean, &stdev, &skew, &kurt, &acf}) {
        flag_iqr_outliers(*stat, good, k, flags);
    }
    if (mc.kurtosis_max > 0.0F) {
        for (SizeType c = 0; c < n; ++c) {
            if (good[c] != 0 && std::abs(kurt[c]) > mc.kurtosis_max) {
                flags[c] = 1;
            }
        }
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
            // The width's own noise scale: the zero-DM series of real data is
            // red, and sqrt(width) times the width-1 scale would flag much of
            // it. sqrt(width) only when it cannot be measured.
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

SizeType whole_band_time_flags(std::span<const uint8_t> whole_band,
                               std::span<uint8_t> time_flags) {
    SizeType added = 0;
    for (SizeType t = 0; t < time_flags.size(); ++t) {
        if (whole_band[t] != 0 && time_flags[t] == 0) {
            time_flags[t] = 1;
            ++added;
        }
    }
    return added;
}

SpanLimits
span_limits(const KadaneSpectrumConfig& cfg, double df, SizeType nchans) {
    if (!cfg.enabled) {
        return {};
    }
    return {.threshold = cfg.threshold,
            .min_chans = static_cast<double>(cfg.min_bandwidth) / std::abs(df),
            .whole_chans = static_cast<double>(cfg.whole_band_fraction) *
                           static_cast<double>(nchans)};
}

void clipped_moments(std::span<const MomentSums> moments,
                     std::vector<float>& mean,
                     std::vector<float>& inv_std) {
    mean.assign(moments.size(), 0.0F);
    inv_std.assign(moments.size(), 0.0F);
    for (SizeType i = 0; i < moments.size(); ++i) {
        const auto& m = moments[i];
        if (m.nc > 1.0) {
            const double centre = m.c1 / m.nc;
            const double var    = (m.c2 / m.nc) - (centre * centre);
            mean[i]             = static_cast<float>(centre);
            inv_std[i] =
                var > 0.0 ? static_cast<float>(1.0 / std::sqrt(var)) : 0.0F;
        }
    }
}

CleanerGeometry plan_cleaner(const RfiConfig& cfg,
                             const BlockLayout& layout,
                             float baseline_length) {
    const int bits = bits_of(layout.dtype);
    return {
        .row_bytes = layout.nchans * static_cast<SizeType>(bits) / 8,
        .window_len =
            std::max(static_cast<SizeType>(
                         static_cast<double>(baseline_length) / layout.tsamp),
                     kMinWindow),
        .smooth_radius    = smooth_radius(baseline_length, layout.tsamp),
        .time_fill_radius = time_fill_radius(baseline_length, layout.tsamp),
        .chan_fill_radius = std::max<SizeType>(layout.nchans / 60, 1),
        .narrow = cfg.narrow.enabled && (is_floating(layout.dtype) || bits > 4),
        .transform = transforms_samples(cfg.zero_dm)};
}

std::vector<uint8_t> static_mask(const RfiConfig& cfg,
                                 const BlockLayout& layout) {
    std::vector<uint8_t> mask(layout.nchans, 1U);
    apply_manual_killmask(mask, cfg.zap_chans);
    for (SizeType c = 0; c < layout.nchans; ++c) {
        const double f = layout.f0 + (static_cast<double>(c) * layout.df);
        for (const auto& r : cfg.zap_freqs) {
            if (f >= r.lo && f <= r.hi) {
                mask[c] = 0;
            }
        }
    }
    return mask;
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

void flag_channels_from_moments(const RfiConfig& cfg,
                                SizeType n,
                                SizeType nwin,
                                std::span<const MomentSums> moments,
                                std::span<const float> scale,
                                std::span<const int> unmeasured,
                                std::span<uint8_t> mask,
                                RfiReport& report) {
    std::vector<uint8_t> dynamic(n, 0U);
    if (cfg.moments.enabled) {
        flag_moment_outliers(cfg, n, nwin, moments, mask, dynamic);
        report.chans_moments =
            static_cast<SizeType>(std::ranges::count(dynamic, 1U));
    }
    if (cfg.iqrm.enabled) {
        std::vector<float> std_data(n, 0.0F);
        std::vector<uint8_t> ignore(n, 0U);
        for (SizeType c = 0; c < n; ++c) {
            ignore[c] =
                static_cast<uint8_t>(mask[c] == 0 || unmeasured[c] != 0);
            double weight = 0.0;
            double acc    = 0.0;
            for (SizeType w = 0; w < nwin; ++w) {
                const auto& s = moments[(w * n) + c];
                if (s.n > 1.0) {
                    const double mean = s.s1 / s.n;
                    const double var  = (s.s2 / s.n) - (mean * mean);
                    const double sc   = scale[(w * n) + c];
                    acc += s.n * std::max(var, 0.0) * sc * sc;
                    weight += s.n;
                }
            }
            std_data[c] = weight > 0.0
                              ? static_cast<float>(std::sqrt(acc / weight))
                              : 0.0F;
        }
        // Mask out-of-band receiver rolloff / near-dead channels before IQRM
        // so a wide stopband (>50% of the band, e.g. UBB search1) cannot
        // collapse IQRM's lagged-difference IQR and falsely flag the passband
        // edge. Comparing against the 90th percentile of unmasked channels
        // ignores the top 10% (high-RMS RFI); it lands inside the passband
        // while at least ~10% of those channels are passband (below that the
        // cut only loosens). Channels with zero RMS are masked here too.
        constexpr double kStopbandRmsFraction = 0.05;
        std::vector<double> clean_std;
        clean_std.reserve(n);
        for (SizeType c = 0; c < n; ++c) {
            if (ignore[c] == 0 && dynamic[c] == 0 && std_data[c] > 0.0F) {
                clean_std.push_back(static_cast<double>(std_data[c]));
            }
        }
        if (clean_std.size() >= 8) {
            std::ranges::sort(clean_std);
            const double ref = kernels::quantile_sorted(clean_std, 0.90);
            const double cut = kStopbandRmsFraction * ref;
            if (cut > 0.0) {
                for (SizeType c = 0; c < n; ++c) {
                    if (ignore[c] == 0 && dynamic[c] == 0 &&
                        static_cast<double>(std_data[c]) < cut) {
                        dynamic[c] = 1;
                        ignore[c]  = 1;
                        ++report.chans_iqrm;
                    }
                }
            }
        }
        const auto flags = iqrm_mask(std_data, std::max<SizeType>(n / 10, 1),
                                     cfg.iqrm.threshold, ignore);
        for (SizeType c = 0; c < n; ++c) {
            if (flags[c] != 0 && ignore[c] == 0 && dynamic[c] == 0) {
                dynamic[c] = 1;
                ++report.chans_iqrm;
            }
        }
    }
    if (cfg.mask_grow > 0) {
        std::vector<uint8_t> grown = dynamic;
        const auto g               = cfg.mask_grow;
        for (SizeType c = 0; c < n; ++c) {
            if (dynamic[c] == 0) {
                continue;
            }
            const SizeType first = c > g ? c - g : 0;
            const SizeType last  = c + std::min(g, n - 1 - c);
            for (SizeType d = first; d <= last; ++d) {
                grown[d] = 1;
            }
        }
        for (SizeType c = 0; c < n; ++c) {
            if (grown[c] != 0 && dynamic[c] == 0 && mask[c] != 0) {
                ++report.chans_grown;
            }
        }
        dynamic = std::move(grown);
    }
    for (SizeType c = 0; c < n; ++c) {
        if (dynamic[c] != 0) {
            mask[c] = 0;
        }
    }
}

std::vector<float> poly_zero_dm_basis(std::span<const uint8_t> active,
                                      SizeType degree) {
    const SizeType n = active.size();
    if (n == 0) {
        return {};
    }
    const SizeType ndeg = degree + 1;
    std::vector<double> basis;
    basis.reserve(ndeg * n);
    std::vector<double> v(n);
    for (SizeType d = 0; d < ndeg; ++d) {
        for (SizeType c = 0; c < n; ++c) {
            const double x = (2.0 * (static_cast<double>(c) + 0.5) /
                              static_cast<double>(n)) -
                             1.0;
            double p0 = 1.0, p1 = x;
            for (SizeType m = 2; m <= d; ++m) {
                const auto md = static_cast<double>(m);
                const double p2 =
                    (((2.0 * md) - 1.0) * x * p1 - (md - 1.0) * p0) / md;
                p0 = p1;
                p1 = p2;
            }
            v[c] = active[c] != 0 ? (d == 0 ? 1.0 : p1) : 0.0;
        }
        const SizeType have = basis.size() / n;
        for (int pass = 0; pass < 2; ++pass) {
            for (SizeType k = 0; k < have; ++k) {
                const double* u = basis.data() + (k * n);
                double dot      = 0.0;
                for (SizeType c = 0; c < n; ++c) {
                    dot += u[c] * v[c];
                }
                for (SizeType c = 0; c < n; ++c) {
                    v[c] -= dot * u[c];
                }
            }
        }
        double norm = 0.0;
        for (SizeType c = 0; c < n; ++c) {
            norm += v[c] * v[c];
        }
        if (!(norm > 1e-9)) {
            continue; // fewer active channels than polynomial terms
        }
        norm = 1.0 / std::sqrt(norm);
        for (SizeType c = 0; c < n; ++c) {
            basis.push_back(v[c] * norm);
        }
    }
    return {basis.begin(), basis.end()};
}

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

} // namespace frost::prepare::rfi::detail

namespace frost::prepare::rfi {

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

    // Ignored channels act as the reference implementation's NaNs: left out
    // of the quantiles, and without a vote.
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
        // With edge clamping every larger lag repeats these comparisons, and
        // votes are sets. Stopping here also keeps any radius from overflowing
        // the lag arithmetic.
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
