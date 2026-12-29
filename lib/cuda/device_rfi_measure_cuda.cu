// Device RFI measurement phases (docs/rfi.md "Dataflow and shared statistics"):
// the bandpass of every channel and window, channel moments and the row scan
// whose reductions feed build_flags() (device_rfi_cuda.cu). One thread owns a
// channel in refine_window, so sums accumulate in the host's order.

#include <fmt/format.h>

#include "lib/cuda/device_rfi_detail.cuh"
#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline::device {

template <DataType D>
__global__ void sample_rows(const uint8_t* in,
                            int stride,
                            int nchans,
                            int base,
                            int len,
                            int m,
                            float* out) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int i = static_cast<int>(blockIdx.y);
    if (c >= nchans || i >= m) {
        return;
    }
    // 64-bit: i * len overflows int once len exceeds ~687k samples.
    const int t =
        base + static_cast<int>((static_cast<long long>(i) * len) / m);
    out[(static_cast<size_t>(i) * nchans) + c] =
        dev_read<D>(in + (static_cast<size_t>(t) * stride), c);
}

__global__ void remedian5(const float* in, int count, int nchans, float* out) {
    const int i    = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int next = count / 5;
    if (i >= next * nchans) {
        return;
    }
    const int c     = i % nchans;
    const int outer = i / nchans;
    const int start = (5 * outer * nchans) + c;
    out[i]          = kernels::median5(
        in[start], in[start + nchans], in[start + (2 * nchans)],
        in[start + (3 * nchans)], in[start + (4 * nchans)]);
}

__global__ void abs_diff(
    const float* samples, const float* loc, int n, int nchans, float* out) {
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= n) {
        return;
    }
    out[i] = fabsf(samples[i] - loc[i % nchans]);
}

__global__ void refine_window(const float* samples,
                              const float* seed,
                              const float* mad,
                              int m,
                              int nchans,
                              float* loc,
                              float* scale,
                              float* inv,
                              int* unmeasured) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (c >= nchans) {
        return;
    }
    float l = seed[c];
    float s = mad[c] * prepare::rfi::detail::kMadToStd;
    const bool ok =
        prepare::rfi::detail::refine_bandpass(samples + c, m, nchans, l, s);
    const float one = ok ? prepare::rfi::detail::inverse_scale(s) : 0.0F;
    loc[c]          = l;
    scale[c]        = one != 0.0F ? s : 0.0F;
    inv[c]          = one;
    if (one == 0.0F) {
        unmeasured[c] =
            prepare::rfi::detail::count_unmeasured(unmeasured[c], s);
    }
}

template <DataType D>
void DeviceRfi::Impl::measure_bandpass(cudaStream_t q,
                                       int nsamps,
                                       int nchans,
                                       int row,
                                       prepare::rfi::RfiReport& report) {
    const int nwin    = window_count(nsamps);
    const auto band_n = kMaxBandpassRows * static_cast<std::size_t>(nchans);
    fit(m_samples, band_n);
    fit(m_work, band_n);
    fit(m_work2, band_n);
    fit(m_loc,
        static_cast<std::size_t>(nwin) * static_cast<std::size_t>(nchans));
    fit(m_scale, m_loc.size());
    fit(m_inv, m_loc.size());
    fit(m_unmeasured, static_cast<std::size_t>(nchans));
    FROST_CUDA_CHECK(
        cudaMemsetAsync(raw(m_unmeasured), 0,
                        sizeof(int) * static_cast<std::size_t>(nchans), q));

    // The remedian per channel of the `count` rows in m_work, which it reuses.
    const auto remedian = [&](int count) {
        float* cur = raw(m_work);
        float* alt = raw(m_work2);
        while (count > 1) {
            const int next = count / 5;
            remedian5<<<blocks_for(next * nchans), kThreads, 0, q>>>(
                cur, count, nchans, alt);
            check_launch();
            std::swap(cur, alt);
            count = next;
        }
        return cur;
    };

    const auto t      = Clock::now();
    const int win_len = window_len(nsamps);
    for (int w = 0; w < nwin; ++w) {
        const int begin = w * win_len;
        const int len   = (w + 1 == nwin) ? (nsamps - begin) : win_len;
        const int m =
            static_cast<int>(frost::prepare::detail::largest_power_of_five_leq(
                std::min(kMaxBandpassRows, static_cast<SizeType>(len))));
        sample_rows<D><<<dim3(blocks_for(nchans), m), kThreads, 0, q>>>(
            raw(m_bytes), row, nchans, begin, len, m, raw(m_samples));
        check_launch();
        FROST_CUDA_CHECK(
            cudaMemcpyAsync(raw(m_work), raw(m_samples),
                            sizeof(float) * static_cast<std::size_t>(m) *
                                static_cast<std::size_t>(nchans),
                            cudaMemcpyDeviceToDevice, q));
        float* loc_row = raw(m_loc) + (w * nchans);
        FROST_CUDA_CHECK(
            cudaMemcpyAsync(loc_row, remedian(m),
                            sizeof(float) * static_cast<std::size_t>(nchans),
                            cudaMemcpyDeviceToDevice, q));
        abs_diff<<<blocks_for(m * nchans), kThreads, 0, q>>>(
            raw(m_samples), loc_row, m * nchans, nchans, raw(m_work));
        check_launch();
        refine_window<<<blocks_for(nchans), kThreads, 0, q>>>(
            raw(m_samples), loc_row, remedian(m), m, nchans, loc_row,
            raw(m_scale) + (w * nchans), raw(m_inv) + (w * nchans),
            raw(m_unmeasured));
        check_launch();
    }
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    report.t_bandpass = seconds_since(t);
}

// Per window and channel, the moment sums of z = (x - loc) / scale, one
// thread per channel walking its window in time order, as
// RFICleaner::Impl::measure_moments does, so the double sums match.
template <DataType D>
__global__ void moment_sums(const uint8_t* in,
                            int stride,
                            int nsamps,
                            int nchans,
                            int window_len,
                            int nwin,
                            float clip,
                            const float* loc_all,
                            const float* inv_all,
                            const uint8_t* mask,
                            prepare::rfi::detail::MomentSums* out) {
    // Windows on grid x: a short baseline on a long gulp has more of them
    // than grid y allows.
    const int c = (blockIdx.y * blockDim.x) + threadIdx.x;
    const int w = static_cast<int>(blockIdx.x);
    if (c >= nchans || w >= nwin) {
        return;
    }
    const int i     = (w * nchans) + c;
    const float loc = loc_all[i];
    const float inv = inv_all[i];
    prepare::rfi::detail::MomentSums s;
    if (mask[c] != 0 && inv != 0.0F) {
        const int b = w * window_len;
        const int e = (w + 1 == nwin) ? nsamps : b + window_len;
        double prev = 0.0;
        for (int t = b; t < e; ++t) {
            const float x =
                dev_read<D>(in + (static_cast<size_t>(t) * stride), c);
            const double z  = static_cast<double>((x - loc) * inv);
            const double z2 = z * z;
            s.n += 1.0;
            s.s1 += z;
            s.s2 += z2;
            s.s3 += z2 * z;
            s.s4 += z2 * z2;
            if (t > b) {
                s.lag += z * prev;
            }
            prev = z;
            if (fabs(z) <= static_cast<double>(clip)) {
                s.nc += 1.0;
                s.c1 += z;
                s.c2 += z2;
            }
        }
    }
    out[i] = s;
}

template <DataType D>
void DeviceRfi::Impl::channel_stats(cudaStream_t q,
                                    int nsamps,
                                    int nchans,
                                    int row,
                                    prepare::rfi::RfiReport& report) {
    const auto t      = Clock::now();
    const int win_len = window_len(nsamps);
    const int nwin    = window_count(nsamps);
    const auto cells =
        static_cast<std::size_t>(nwin) * static_cast<std::size_t>(nchans);
    fit(m_moments, cells);
    upload_mask(q);
    moment_sums<D><<<dim3(nwin, blocks_for(nchans)), kThreads, 0, q>>>(
        raw(m_bytes), row, nsamps, nchans, win_len, nwin, m_clip, raw(m_loc),
        raw(m_inv), raw(m_mask), raw(m_moments));
    check_launch();
    copy_d2h(m_moments_host, raw(m_moments), static_cast<int>(cells), q);
    copy_d2h(m_scale_host, raw(m_scale), static_cast<int>(cells), q);
    copy_d2h(m_unmeasured_host, raw(m_unmeasured), nchans, q);
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    prepare::rfi::detail::flag_channels_from_moments(
        m_cfg, static_cast<SizeType>(nchans), static_cast<SizeType>(nwin),
        m_moments_host, m_scale_host, m_unmeasured_host, m_mask_host, report);
    report.chans_masked = count_zeros(m_mask_host);
    if (m_cfg.kadane_channel.enabled) {
        prepare::rfi::detail::clipped_moments(m_moments_host, m_clip_mean_host,
                                              m_clip_inv_host);
        fit(m_clip_mean, cells);
        fit(m_clip_inv, cells);
        FROST_CUDA_CHECK(
            cudaMemcpyAsync(raw(m_clip_mean), m_clip_mean_host.data(),
                            cells * sizeof(float), cudaMemcpyHostToDevice, q));
        FROST_CUDA_CHECK(
            cudaMemcpyAsync(raw(m_clip_inv), m_clip_inv_host.data(),
                            cells * sizeof(float), cudaMemcpyHostToDevice, q));
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    }
    report.t_moments = seconds_since(t);
}

// Per sample, over the measured unmasked channels in ascending order as
// RFICleaner::Impl::scan_rows does: the zero-DM detector (mean of clipped
// z), the kept band mean (mean of unclipped z), the spread of the raw
// samples and, for Kadane spectrum, the best positive and negative channel
// runs of clipped z.
struct ScanParams {
    int stride;
    int nsamps;
    int nchans;
    int window_len;
    int nwin;
    float clip;
    int kspec;
    prepare::rfi::detail::SpanLimits kspec_limits;
    const float* loc_all;
    const float* inv_all;
    const uint8_t* mask;
    const int* good_prefix;
    float* sdet;
    double* skeep;
    float* rowstd;
    prepare::rfi::detail::Span* kspec_pos;
    prepare::rfi::detail::Span* kspec_neg;
    uint8_t* kspec_whole;
};

template <DataType D>
__global__ void scan_rows(const uint8_t* in, ScanParams p) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= p.nsamps) {
        return;
    }
    const int w        = window_of(t, p.window_len, p.nwin);
    const float* loc   = p.loc_all + (w * p.nchans);
    const float* inv   = p.inv_all + (w * p.nchans);
    const uint8_t* row = in + (static_cast<size_t>(t) * p.stride);
    double sum_det = 0.0, sum_keep = 0.0, n_keep = 0.0, nmeas = 0.0;
    double sx = 0.0, sxx = 0.0;
    prepare::rfi::kernels::KadaneState spec_pos;
    prepare::rfi::kernels::KadaneState spec_neg;
    for (int c = 0; c < p.nchans; ++c) {
        if (p.mask[c] == 0 || inv[c] == 0.0F) {
            continue;
        }
        nmeas += 1.0;
        const float x  = dev_read<D>(row, c);
        const float z  = (x - loc[c]) * inv[c];
        const float cl = fminf(fmaxf(z, -p.clip), p.clip);
        sum_det += static_cast<double>(cl);
        if (fabsf(z) <= p.clip) {
            sum_keep += static_cast<double>(z);
            n_keep += 1.0;
        }
        sx += static_cast<double>(x);
        sxx += static_cast<double>(x) * static_cast<double>(x);
        if (p.kspec != 0) {
            spec_pos.append(c, cl);
            spec_neg.append(c, -cl);
        }
    }
    const double dn = nmeas < 1.0 ? 1.0 : nmeas;
    p.sdet[t]       = static_cast<float>(sum_det / dn);
    p.skeep[t]      = n_keep > 0.0 ? sum_keep / n_keep : 0.0;
    const double mx = sx / dn;
    p.rowstd[t] = static_cast<float>(sqrt(fmax((sxx / dn) - (mx * mx), 0.0)));
    if (p.kspec != 0) {
        prepare::rfi::detail::Span pos;
        prepare::rfi::detail::Span neg;
        const auto accept = [&](const kernels::Run& run,
                                prepare::rfi::detail::Span& out) {
            return prepare::rfi::detail::accept_span(run, p.good_prefix,
                                                     p.kspec_limits, out);
        };
        bool whole       = accept(spec_pos.best, pos);
        whole            = accept(spec_neg.best, neg) || whole;
        p.kspec_pos[t]   = pos;
        p.kspec_neg[t]   = neg;
        p.kspec_whole[t] = whole ? 1 : 0;
    }
}

template <DataType D>
__global__ void channel_minmax(const uint8_t* in,
                               int stride,
                               int nsamps,
                               int nchans,
                               const uint8_t* mask,
                               float* cmin,
                               float* cmax) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (c >= nchans) {
        return;
    }
    float lo = FLT_MAX;
    float hi = -FLT_MAX;
    if (mask[c] != 0) {
        for (int t = 0; t < nsamps; ++t) {
            const float x =
                dev_read<D>(in + (static_cast<size_t>(t) * stride), c);
            lo = kernels::ord_min(lo, x);
            hi = kernels::ord_max(hi, x);
        }
    }
    cmin[c] = lo;
    cmax[c] = hi;
}

template <DataType D>
SizeType DeviceRfi::Impl::scan(cudaStream_t q,
                               int nsamps,
                               int nchans,
                               int row,
                               prepare::rfi::RfiReport& report) {
    const auto ns    = static_cast<std::size_t>(nsamps);
    const bool kspec = m_cfg.kadane_spectrum.enabled;
    fit(m_sdet, ns);
    fit(m_skeep, ns);
    fit(m_rowstd, ns);
    fit(m_cmin, static_cast<std::size_t>(nchans));
    fit(m_cmax, static_cast<std::size_t>(nchans));
    if (kspec) {
        fit(m_kspec_pos, ns);
        fit(m_kspec_neg, ns);
        fit(m_kspec_whole, ns);
        fit(m_good_prefix, static_cast<std::size_t>(nchans) + 1);
    }

    const auto t = Clock::now();
    upload_mask(q);
    const SizeType static_good = m_mask_host.size() - count_zeros(m_mask_host);
    const int win_len          = window_len(nsamps);
    const int nwin             = window_count(nsamps);
    std::vector<int> prefix;
    if (kspec) {
        prefix.assign(static_cast<std::size_t>(nchans) + 1, 0);
        for (std::size_t c = 0; c < static_cast<std::size_t>(nchans); ++c) {
            prefix[c + 1] = prefix[c] + (m_mask_host[c] != 0 ? 1 : 0);
        }
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_good_prefix), prefix.data(),
                                         prefix.size() * sizeof(int),
                                         cudaMemcpyHostToDevice, q));
    }
    if (static_good > 0) {
        ScanParams p{};
        p.stride       = row;
        p.nsamps       = nsamps;
        p.nchans       = nchans;
        p.window_len   = win_len;
        p.nwin         = nwin;
        p.clip         = m_clip;
        p.kspec        = kspec ? 1 : 0;
        p.kspec_limits = prepare::rfi::detail::span_limits(
            m_cfg.kadane_spectrum, m_layout.df, static_cast<SizeType>(nchans));
        p.loc_all     = raw(m_loc);
        p.inv_all     = raw(m_inv);
        p.mask        = raw(m_mask);
        p.good_prefix = kspec ? raw(m_good_prefix) : nullptr;
        p.sdet        = raw(m_sdet);
        p.skeep       = raw(m_skeep);
        p.rowstd      = raw(m_rowstd);
        p.kspec_pos   = kspec ? raw(m_kspec_pos) : nullptr;
        p.kspec_neg   = kspec ? raw(m_kspec_neg) : nullptr;
        p.kspec_whole = kspec ? raw(m_kspec_whole) : nullptr;
        scan_rows<D><<<blocks_for(nsamps), kThreads, 0, q>>>(raw(m_bytes), p);
        check_launch();
        channel_minmax<D><<<blocks_for(nchans), kThreads, 0, q>>>(
            raw(m_bytes), row, nsamps, nchans, raw(m_mask), raw(m_cmin),
            raw(m_cmax));
        check_launch();
    }
    const int ngood = static_good > 0 ? nsamps : 0;
    if (ngood > 0) {
        copy_d2h(m_sdet_host, raw(m_sdet), ngood, q);
    } else {
        m_sdet_host.assign(static_cast<std::size_t>(nsamps), 0.0F);
    }
    copy_d2h(m_rowstd_host, raw(m_rowstd), m_cfg.dropout.enabled ? ngood : 0,
             q);
    copy_d2h(m_kspec_whole_host, raw(m_kspec_whole), kspec ? ngood : 0, q);
    copy_d2h(m_cmin_host, raw(m_cmin), static_good > 0 ? nchans : 0, q);
    copy_d2h(m_cmax_host, raw(m_cmax), static_good > 0 ? nchans : 0, q);
    copy_d2h(m_unmeasured_host, raw(m_unmeasured), nchans, q);
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    if (static_good > 0) {
        chunk_sums<D>(q, nsamps, nchans, row);
    }
    report.t_scan = seconds_since(t);
    return static_good;
}

// Per chunk (the host's partition) and channel, in time order: zdot sums
// of z against the kept band mean, and Kadane-channel states of the
// clipped-moment-normalised samples, as RFICleaner::Impl::scan_rows.
struct ChunkParams {
    int stride;
    int nsamps;
    int nchans;
    int window_len;
    int nwin;
    int chunk;
    int nchunks;
    float clip;
    int zdot;
    int kchan;
    const float* loc_all;
    const float* inv_all;
    const float* cmean_all;
    const float* cinv_all;
    const uint8_t* mask;
    const double* skeep;
    prepare::rfi::detail::ZdotSums* zsums;
    prepare::rfi::kernels::KadaneState* kpos;
    prepare::rfi::kernels::KadaneState* kneg;
};

template <DataType D>
__global__ void chunk_sums_kernel(const uint8_t* in, ChunkParams p) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int k = static_cast<int>(blockIdx.y);
    if (c >= p.nchans || k >= p.nchunks) {
        return;
    }
    const int i = (k * p.nchans) + c;
    prepare::rfi::detail::ZdotSums zs;
    prepare::rfi::kernels::KadaneState kp;
    prepare::rfi::kernels::KadaneState kn;
    if (p.mask[c] != 0) {
        const int t0 = k * p.chunk;
        const int t1 = min(t0 + p.chunk, p.nsamps);
        for (int t = t0; t < t1; ++t) {
            const int w     = window_of(t, p.window_len, p.nwin);
            const int wi    = (w * p.nchans) + c;
            const float inv = p.inv_all[wi];
            float z         = 0.0F;
            if (inv != 0.0F) {
                const float x =
                    dev_read<D>(in + (static_cast<size_t>(t) * p.stride), c);
                z = (x - p.loc_all[wi]) * inv;
            }
            const bool outlier = fabsf(z) > p.clip;
            if (p.zdot != 0 && !outlier && inv != 0.0F) {
                const double s = p.skeep[t];
                zs.n += 1.0;
                zs.sz += z;
                zs.ss += s;
                zs.sss += s * s;
                zs.szs += z * s;
            }
            if (p.kchan != 0) {
                const double u =
                    outlier ? 0.0 : (z - p.cmean_all[wi]) * p.cinv_all[wi];
                kp.append(t, u);
                kn.append(t, -u);
            }
        }
    }
    if (p.zdot != 0) {
        p.zsums[i] = zs;
    }
    if (p.kchan != 0) {
        p.kpos[i] = kp;
        p.kneg[i] = kn;
    }
}

template <DataType D>
void DeviceRfi::Impl::chunk_sums(cudaStream_t q,
                                 int nsamps,
                                 int nchans,
                                 int row) {
    const bool zdot  = m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot;
    const bool kchan = m_cfg.kadane_channel.enabled;
    if (!zdot && !kchan) {
        return;
    }
    const auto ns     = static_cast<SizeType>(nsamps);
    const int nchunks = static_cast<int>(prepare::rfi::detail::chunk_count(ns));
    const int chunk   = static_cast<int>(prepare::rfi::detail::chunk_rows(ns));
    const int win_len = window_len(nsamps);
    const int nwin    = window_count(nsamps);
    const auto cells =
        static_cast<std::size_t>(nchunks) * static_cast<std::size_t>(nchans);
    ChunkParams p{};
    p.stride     = row;
    p.nsamps     = nsamps;
    p.nchans     = nchans;
    p.window_len = win_len;
    p.nwin       = nwin;
    p.chunk      = chunk;
    p.nchunks    = nchunks;
    p.clip       = m_clip;
    p.zdot       = zdot ? 1 : 0;
    p.kchan      = kchan ? 1 : 0;
    p.loc_all    = raw(m_loc);
    p.inv_all    = raw(m_inv);
    p.mask       = raw(m_mask);
    p.skeep      = raw(m_skeep);
    if (zdot) {
        fit(m_zdot_sums, cells);
        p.zsums = raw(m_zdot_sums);
    }
    if (kchan) {
        fit(m_kchan_pos, cells);
        fit(m_kchan_neg, cells);
        p.kpos      = raw(m_kchan_pos);
        p.kneg      = raw(m_kchan_neg);
        p.cmean_all = raw(m_clip_mean);
        p.cinv_all  = raw(m_clip_inv);
    }
    chunk_sums_kernel<D><<<dim3(blocks_for(nchans), nchunks), kThreads, 0, q>>>(
        raw(m_bytes), p);
    check_launch();
    const int n = static_cast<int>(cells);
    if (zdot) {
        copy_d2h(m_zdot_sums_host, raw(m_zdot_sums), n, q);
    }
    if (kchan) {
        copy_d2h(m_kchan_pos_host, raw(m_kchan_pos), n, q);
        copy_d2h(m_kchan_neg_host, raw(m_kchan_neg), n, q);
    }
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
}

// First non-finite float32 word (IEEE exponent all ones), as
// detail::validate_float_samples on the host.
__global__ void first_non_finite(const uint8_t* in,
                                 unsigned long long count,
                                 unsigned long long* first) {
    const auto i = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x) +
                   threadIdx.x;
    if (i >= count) {
        return;
    }
    uint32_t bits;
    memcpy(&bits, in + (i * 4), sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        atomicMin(first, i);
    }
}

template <DataType D>
void DeviceRfi::Impl::validate_samples(cudaStream_t q, int nsamps, int nchans) {
    if constexpr (D != DataType::kFloat32) {
        (void)q;
        (void)nsamps;
        (void)nchans;
    } else {
        const auto count = static_cast<unsigned long long>(nsamps) *
                           static_cast<unsigned long long>(nchans);
        if (count == 0) {
            return;
        }
        fit(m_first_bad, 1);
        const unsigned long long none = count;
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_first_bad), &none, sizeof(none),
                                         cudaMemcpyHostToDevice, q));
        const auto blocks = (count + kThreads - 1) / kThreads;
        first_non_finite<<<static_cast<unsigned>(blocks), kThreads, 0, q>>>(
            raw(m_bytes), count, raw(m_first_bad));
        check_launch();
        unsigned long long first = count;
        FROST_CUDA_CHECK(cudaMemcpyAsync(&first, raw(m_first_bad),
                                         sizeof(first), cudaMemcpyDeviceToHost,
                                         q));
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
        if (first != count) {
            throw std::invalid_argument(fmt::format(
                "RFI: non-finite float32 input at sample {}, channel {}",
                first / static_cast<unsigned long long>(nchans),
                first % static_cast<unsigned long long>(nchans)));
        }
    }
}

#define FROST_RFI_INSTANTIATE_MEASURE(d)                                       \
    template void DeviceRfi::Impl::measure_bandpass<d>(                        \
        cudaStream_t, int, int, int, prepare::rfi::RfiReport&);                \
    template void DeviceRfi::Impl::channel_stats<d>(                           \
        cudaStream_t, int, int, int, prepare::rfi::RfiReport&);                \
    template SizeType DeviceRfi::Impl::scan<d>(cudaStream_t, int, int, int,    \
                                               prepare::rfi::RfiReport&);      \
    template void DeviceRfi::Impl::validate_samples<d>(cudaStream_t, int,      \
                                                       int);                   \
    template void DeviceRfi::Impl::chunk_sums<d>(cudaStream_t, int, int, int);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_INSTANTIATE_MEASURE)
#undef FROST_RFI_INSTANTIATE_MEASURE

} // namespace frost::pipeline::device
