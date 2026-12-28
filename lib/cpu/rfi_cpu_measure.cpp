// Measurement phases (docs/rfi.md "Bandpass", "Moments", "IQRM", "Mask
// growth", "Broad-band", "Dropouts", "Kadane time/frequency", "zero-DM /
// zdot"): everything that turns raw samples into per-window/channel and
// per-row statistics, before flag combination and write-back (both in
// lib/cpu/rfi_cpu.cpp) consume them.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "lib/internal/rfi_cpu_detail.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::prepare::rfi {

namespace {

// Recursively median-of-5-scrunches `in` (`count` x `nchans`, time-major)
// down to a single `nchans`-wide row. One output row at a time, so the
// inner loop over channels is contiguous and vectorizes; the scratch levels
// are left uninitialised because every element is written.
std::vector<float>
remedian_over_time(std::span<const float> in, SizeType count, SizeType nchans) {
    std::unique_ptr<float[]> level;
    const float* src = in.data();
    while (count > 1) {
        const SizeType next_count = count / 5;
        auto next =
            std::make_unique_for_overwrite<float[]>(next_count * nchans);
#pragma omp parallel for schedule(static)
        for (SizeType o = 0; o < next_count; ++o) {
            const float* r0 = src + (5 * o * nchans);
            const float* r1 = r0 + nchans;
            const float* r2 = r1 + nchans;
            const float* r3 = r2 + nchans;
            const float* r4 = r3 + nchans;
            float* out      = next.get() + (o * nchans);
            for (SizeType c = 0; c < nchans; ++c) {
                out[c] = kernels::median5(r0[c], r1[c], r2[c], r3[c], r4[c]);
            }
        }
        level = std::move(next);
        src   = level.get();
        count = next_count;
    }
    return {src, src + nchans};
}

} // namespace

void detail::measure_bandpass(std::span<const float> h_in,
                              std::span<float> h_bandpass,
                              std::span<float> rms,
                              SizeType nsamps,
                              SizeType nchans) {
    if (nchans == 0 || nsamps < 5 ||
        nsamps > std::numeric_limits<SizeType>::max() / nchans) {
        throw std::invalid_argument("Bandpass requires nsamps >= 5 and "
                                    "representable nonzero channel geometry");
    }
    if (h_in.size() != nsamps * nchans || h_bandpass.size() != nchans ||
        rms.size() != nchans) {
        throw std::invalid_argument(
            "Bandpass spans must hold nsamps * nchans samples and nchans "
            "statistics");
    }

    // Sample spectra are taken evenly across the gulp rather than at random
    // offsets: equally representative, and the estimator is deterministic.
    // No channel-domain smoothing is applied to the remedian estimate.
    const SizeType spectrum_count = prepare::detail::largest_power_of_five_leq(
        std::min(detail::kMaxBandpassRows, nsamps));

    // Evenly spaced spectra; when every spectrum is used (the usual case:
    // `nsamps` is a power of 5) the input is read in place.
    std::unique_ptr<float[]> gathered;
    const float* spectra_ptr = h_in.data();
    if (spectrum_count != nsamps) {
        gathered =
            std::make_unique_for_overwrite<float[]>(spectrum_count * nchans);
#pragma omp parallel for schedule(static)
        for (SizeType i = 0; i < spectrum_count; ++i) {
            const SizeType t = (i * nsamps) / spectrum_count;
            std::copy_n(h_in.data() + (t * nchans), nchans,
                        gathered.get() + (i * nchans));
        }
        spectra_ptr = gathered.get();
    }
    const std::span<const float> sample_spectra(spectra_ptr,
                                                spectrum_count * nchans);

    const auto bandpass =
        remedian_over_time(sample_spectra, spectrum_count, nchans);
    std::ranges::copy(bandpass, h_bandpass.begin());

    auto const abs_diff =
        std::make_unique_for_overwrite<float[]>(spectrum_count * nchans);
#pragma omp parallel for schedule(static)
    for (SizeType i = 0; i < spectrum_count; ++i) {
        for (SizeType c = 0; c < nchans; ++c) {
            abs_diff[(i * nchans) + c] =
                std::abs(sample_spectra[(i * nchans) + c] - h_bandpass[c]);
        }
    }
    const auto mad = remedian_over_time(
        std::span<const float>(abs_diff.get(), spectrum_count * nchans),
        spectrum_count, nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        rms[c] = mad[c] * detail::kMadToStd;
    }
}

void RFICleaner::Impl::measure_bandpass() {
    const SizeType n = m_nchans;
    m_loc.assign(m_nwin * n, 0.0F);
    m_scale.assign(m_nwin * n, 0.0F);
    m_inv_scale.assign(m_nwin * n, 0.0F);
    m_unmeasured.assign(n, 0);
    for (SizeType w = 0; w < m_nwin; ++w) {
        const SizeType b   = window_begin(w);
        const SizeType len = window_end(w) - b;
        const SizeType m   = frost::prepare::detail::largest_power_of_five_leq(
            std::min(detail::kMaxBandpassRows, len));
        m_bandpass_rows.resize(m * n);
        float* rows = m_bandpass_rows.data();
#pragma omp parallel for schedule(static)
        for (SizeType i = 0; i < m; ++i) {
            std::copy_n(row(b + ((i * len) / m)), n, rows + (i * n));
        }
        std::span<float> const loc(m_loc.data() + (w * n), n);
        std::span<float> const scale(m_scale.data() + (w * n), n);
        detail::measure_bandpass(
            std::span<const float>(m_bandpass_rows.data(), m * n), loc, scale,
            m, n);
#pragma omp parallel for schedule(static)
        for (SizeType c = 0; c < n; ++c) {
            const float inv =
                detail::refine_bandpass(rows + c, m, n, loc[c], scale[c])
                    ? detail::inverse_scale(scale[c])
                    : 0.0F;
            m_inv_scale[(w * n) + c] = inv;
            if (inv == 0.0F) {
                m_unmeasured[c] =
                    detail::count_unmeasured(m_unmeasured[c], scale[c]);
                scale[c] = 0.0F;
            }
        }
    }
}

// Per window and channel, raw and clipped moments of the robustly
// normalised samples z = (x - loc) / scale, in one pass parallel over
// (window, channel block).
void RFICleaner::Impl::measure_moments() {
    const SizeType n       = m_nchans;
    const SizeType nblocks = (n + detail::kChanBlock - 1) / detail::kChanBlock;
    m_moments.assign(m_nwin * n, detail::MomentSums{});
    const auto total = static_cast<IndexType>(m_nwin * nblocks);
#pragma omp parallel
    {
        std::vector<double> prev(detail::kChanBlock);
#pragma omp for schedule(dynamic)
        for (IndexType task = 0; task < total; ++task) {
            const auto w = static_cast<SizeType>(task) / nblocks;
            const auto c0 =
                (static_cast<SizeType>(task) % nblocks) * detail::kChanBlock;
            const SizeType nc        = std::min(detail::kChanBlock, n - c0);
            detail::MomentSums* sums = m_moments.data() + (w * n) + c0;
            const float* loc         = m_loc.data() + (w * n) + c0;
            const float* inv         = m_inv_scale.data() + (w * n) + c0;
            const SizeType b         = window_begin(w);
            const SizeType e         = window_end(w);
            for (SizeType t = b; t < e; ++t) {
                const float* x = row(t) + c0;
                for (SizeType j = 0; j < nc; ++j) {
                    if (m_static_mask[c0 + j] == 0 || inv[j] == 0.0F) {
                        continue;
                    }
                    const double z  = (x[j] - loc[j]) * inv[j];
                    const double z2 = z * z;
                    auto& s         = sums[j];
                    s.n += 1.0;
                    s.s1 += z;
                    s.s2 += z2;
                    s.s3 += z2 * z;
                    s.s4 += z2 * z2;
                    if (t > b) {
                        s.lag += z * prev[j];
                    }
                    prev[j] = z;
                    if (std::abs(z) <= m_clip) {
                        s.nc += 1.0;
                        s.c1 += z;
                        s.c2 += z2;
                    }
                }
            }
        }
    }
}

void RFICleaner::Impl::build_channel_mask() {
    const SizeType n = m_nchans;
    if (m_cfg.kadane_channel.enabled) {
        detail::clipped_moments(m_moments, m_clip_mean, m_clip_inv_std);
    }
    detail::flag_channels_from_moments(m_cfg, n, m_nwin, m_moments, m_scale,
                                       m_unmeasured, m_mask, m_report);
    m_report.chans_masked = detail::count_zeros(m_mask);
    m_good_prefix.assign(n + 1, 0);
    for (SizeType c = 0; c < n; ++c) {
        m_good_prefix[c + 1] = m_good_prefix[c] + (m_mask[c] != 0 ? 1 : 0);
    }
}

// One pass over every row, feeding all time- and cell-level detectors:
// the zero-DM series, spectral spread (dropouts), Kadane along
// frequency, and per-chunk zdot and Kadane-along-time accumulators.
void RFICleaner::Impl::scan_rows() {
    const SizeType n       = m_nchans;
    const SizeType nchunks = chunk_count();
    const SizeType chunk   = detail::chunk_rows(m_nsamps);
    const bool zdot        = m_cfg.zero_dm == ZeroDMMode::kZdot;
    const bool kchan       = m_cfg.kadane_channel.enabled;
    const bool kspec       = m_cfg.kadane_spectrum.enabled;
    const auto limits =
        detail::span_limits(m_cfg.kadane_spectrum, m_layout.df, n);

    m_s_det.assign(m_nsamps, 0.0F);
    m_s_keep.assign(m_nsamps, 0.0F);
    m_row_std.assign(m_nsamps, 0.0F);
    m_kspec_pos.assign(kspec ? m_nsamps : 0, detail::Span{});
    m_kspec_neg.assign(kspec ? m_nsamps : 0, detail::Span{});
    m_kspec_whole.assign(kspec ? m_nsamps : 0, 0U);
    m_zdot_sums.assign(zdot ? nchunks * n : 0, detail::ZdotSums{});
    m_kchan_state_pos.assign(kchan ? nchunks * n : 0, kernels::KadaneState{});
    m_kchan_state_neg.assign(kchan ? nchunks * n : 0, kernels::KadaneState{});
    m_chunk_min.assign(nchunks * n, std::numeric_limits<float>::max());
    m_chunk_max.assign(nchunks * n, std::numeric_limits<float>::lowest());
    if (m_good_prefix[n] == 0) {
        return;
    }

#pragma omp parallel
    {
        std::vector<float> z(n);
#pragma omp for schedule(dynamic)
        for (SizeType k = 0; k < nchunks; ++k) {
            const SizeType t0 = k * chunk;
            const SizeType t1 = std::min(t0 + chunk, m_nsamps);
            detail::ZdotSums* zs =
                zdot ? m_zdot_sums.data() + (k * n) : nullptr;
            auto* kpos  = kchan ? m_kchan_state_pos.data() + (k * n) : nullptr;
            auto* kneg  = kchan ? m_kchan_state_neg.data() + (k * n) : nullptr;
            float* cmin = m_chunk_min.data() + (k * n);
            float* cmax = m_chunk_max.data() + (k * n);
            for (SizeType t = t0; t < t1; ++t) {
                const SizeType w = window_of(t);
                const float* loc = m_loc.data() + (w * n);
                const float* inv = m_inv_scale.data() + (w * n);
                const float* x   = row(t);
                double sum_det   = 0.0;
                double sum_keep  = 0.0;
                double n_keep    = 0.0;
                double sx        = 0.0;
                double sxx       = 0.0;
                double n_meas    = 0.0;
                kernels::KadaneState spec_pos;
                kernels::KadaneState spec_neg;
                for (SizeType c = 0; c < n; ++c) {
                    if (m_mask[c] == 0) {
                        continue;
                    }
                    if (inv[c] == 0.0F) {
                        z[c]    = 0.0F;
                        cmin[c] = std::min(cmin[c], x[c]);
                        cmax[c] = std::max(cmax[c], x[c]);
                        continue;
                    }
                    n_meas += 1.0;
                    const float zc = (x[c] - loc[c]) * inv[c];
                    z[c]           = zc;
                    const float cl = std::clamp(zc, -m_clip, m_clip);
                    sum_det += cl;
                    if (std::abs(zc) <= m_clip) {
                        sum_keep += zc;
                        n_keep += 1.0;
                    }
                    sx += x[c];
                    sxx += static_cast<double>(x[c]) * x[c];
                    if (kspec) {
                        spec_pos.append(static_cast<IndexType>(c), cl);
                        spec_neg.append(static_cast<IndexType>(c), -cl);
                    }
                }
                const double dn     = std::max(n_meas, 1.0);
                const double s_keep = n_keep > 0.0 ? sum_keep / n_keep : 0.0;
                m_s_det[t]          = static_cast<float>(sum_det / dn);
                m_s_keep[t]         = static_cast<float>(s_keep);
                const double mx     = sx / dn;
                m_row_std[t]        = static_cast<float>(
                    std::sqrt(std::max((sxx / dn) - (mx * mx), 0.0)));
                if (kspec) {
                    const auto accept = [&](const kernels::Run& run,
                                            detail::Span& out) {
                        return detail::accept_span(run, m_good_prefix.data(),
                                                   limits, out);
                    };
                    bool whole = accept(spec_pos.best, m_kspec_pos[t]);
                    whole      = accept(spec_neg.best, m_kspec_neg[t]) || whole;
                    m_kspec_whole[t] = static_cast<uint8_t>(whole);
                }
                if (!zdot && !kchan) {
                    continue;
                }
                const float* cmean =
                    kchan ? m_clip_mean.data() + (w * n) : nullptr;
                const float* cinv =
                    kchan ? m_clip_inv_std.data() + (w * n) : nullptr;
                for (SizeType c = 0; c < n; ++c) {
                    if (m_mask[c] == 0) {
                        continue;
                    }
                    const bool outlier = std::abs(z[c]) > m_clip;
                    if (zdot && !outlier && inv[c] != 0.0F) {
                        auto& a = zs[c];
                        a.n += 1.0;
                        a.sz += z[c];
                        a.ss += s_keep;
                        a.sss += s_keep * s_keep;
                        a.szs += z[c] * s_keep;
                    }
                    if (kchan) {
                        const double u =
                            outlier ? 0.0 : (z[c] - cmean[c]) * cinv[c];
                        kpos[c].append(static_cast<IndexType>(t), u);
                        kneg[c].append(static_cast<IndexType>(t), -u);
                    }
                }
            }
        }
    }
}

} // namespace frost::prepare::rfi
