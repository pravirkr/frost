// Device RFI write-back and normalization (docs/rfi.md "Replacement",
// "Normalization", "zero-DM"): the cleaned block is written in input units,
// as float, straight into the FDMT-order waterfall that FDMTBoxcar reads,
// then calibrated in place, then the polynomial zero-DM fit is removed.
// This mirrors RFICleaner::execute_normalized, which runs the cleaner on
// float samples: fills are not rounded to the input's integer grid. The
// raw bytes uploaded by execute() are read only.

#include "lib/cuda/device_rfi_detail.cuh"

namespace frost::pipeline::device {

namespace {

__device__ inline int window_of(int t, int window_len, int nwin) {
    const int w = t / window_len;
    return w < nwin ? w : nwin - 1;
}

// Cell states, as RFICleaner's CellState.
enum : uint8_t { kClean, kUnmeasured, kExcised };

} // namespace

// Everything the write-back kernels read, by value.
struct ApplyParams {
    int stride;
    int nsamps;
    int nchans;
    int capacity;
    int flip;
    int window_len;
    int nwin;
    float clip;
    int narrow;
    int kspec;
    int kchan;
    int fill;    // FillMode
    int zero_dm; // 0 none, 1 subtract, 2 zdot
    int transform;
    int equalize;
    float eq_loc;
    float eq_scale;
    int chan_radius;
    int time_radius;
    uint64_t seed;
    uint64_t block_index;
    const float* loc_all;
    const float* scale_all;
    const float* inv_all;
    const uint8_t* mask;
    const uint8_t* time_flags;
    const double* skeep;
    const float* zdot_a;
    const float* zdot_b;
    const prepare::rfi::detail::Span* kspec_pos;
    const prepare::rfi::detail::Span* kspec_neg;
    const prepare::rfi::detail::Segment* seg_pos;
    const prepare::rfi::detail::Segment* seg_neg;
    const int* flagged;
    int nflagged;
    float* out;
    int* counters; // narrow, kadane spectrum, kadane channel, fallbacks
};

constexpr int kFillNeighbour = 0;
constexpr int kFillNoise     = 2;

__device__ inline float zero_dm_term(const ApplyParams& p, int c, int t) {
    if (p.zero_dm == 1) {
        return static_cast<float>(p.skeep[t]);
    }
    if (p.zero_dm == 2) {
        return (p.zdot_a[c] * static_cast<float>(p.skeep[t])) + p.zdot_b[c];
    }
    return 0.0F;
}

// A value in noise units about the channel's local level, in output units.
__device__ inline float level(const ApplyParams& p, int w, int c, float v) {
    const int i = (w * p.nchans) + c;
    return p.equalize != 0 ? p.eq_loc + (p.eq_scale * v)
                           : p.loc_all[i] + (p.scale_all[i] * v);
}

__device__ inline float
noise_fill(const ApplyParams& p, uint64_t stream, int t, int c) {
    if (p.fill != kFillNoise) {
        return 0.0F;
    }
    return normal_deviate(hash5(p.seed, p.block_index,
                                (stream << 56U) ^ static_cast<uint64_t>(t),
                                static_cast<uint64_t>(c), 0));
}

// State of cell (t, c) of an unflagged row and, when clean, its value
// after the zero-DM term in noise units.
template <DataType D>
__device__ inline uint8_t cell_state(const ApplyParams& p,
                                     const uint8_t* row,
                                     int t,
                                     int c,
                                     const float* loc,
                                     const float* inv,
                                     float& v,
                                     int& kind) {
    if (inv[c] == 0.0F) {
        return kUnmeasured;
    }
    const float z = (dev_read<D>(row, c) - loc[c]) * inv[c];
    if (p.narrow != 0 && fabsf(z) > p.clip) {
        kind = 0;
        return kExcised;
    }
    if (p.kspec != 0) {
        const auto& a = p.kspec_pos[t];
        const auto& b = p.kspec_neg[t];
        if ((a.lo >= 0 && c >= a.lo && c <= a.hi) ||
            (b.lo >= 0 && c >= b.lo && c <= b.hi)) {
            kind = 1;
            return kExcised;
        }
    }
    if (p.kchan != 0) {
        const auto& a = p.seg_pos[c];
        const auto& b = p.seg_neg[c];
        if ((t >= a.start && t <= a.end) || (t >= b.start && t <= b.end)) {
            kind = 2;
            return kExcised;
        }
    }
    v = z - zero_dm_term(p, c, t);
    return kClean;
}

// Unflagged rows: one thread per (sample, channel), samples along x so the
// waterfall writes are coalesced. Each cell is decided from the raw bytes
// alone, as the host decides every cell of a row from its original values
// before writing any of them.
template <DataType D>
__global__ void apply_unflagged(const uint8_t* bytes, ApplyParams p) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int c = static_cast<int>(blockIdx.y);
    if (t >= p.nsamps || p.mask[c] == 0 || p.time_flags[t] != 0) {
        return;
    }
    const int w        = window_of(t, p.window_len, p.nwin);
    const float* loc   = p.loc_all + (w * p.nchans);
    const float* inv   = p.inv_all + (w * p.nchans);
    const uint8_t* row = bytes + (static_cast<size_t>(t) * p.stride);
    float v            = 0.0F;
    int kind           = 0;
    const uint8_t st   = cell_state<D>(p, row, t, c, loc, inv, v, kind);
    float value        = 0.0F;
    if (st == kUnmeasured) {
        value = dev_read<D>(row, c);
    } else if (st == kClean) {
        value = p.transform != 0 ? level(p, w, c, v) : dev_read<D>(row, c);
    } else {
        atomicAdd(p.counters + kind, 1);
        float fill = 0.0F;
        if (p.fill == kFillNeighbour) {
            const int lo = c > p.chan_radius ? c - p.chan_radius : 0;
            const int hi = min(c + p.chan_radius, p.nchans - 1);
            bool found   = false;
            for (int a = 0; a < kMaxDraws && !found; ++a) {
                const uint64_t h =
                    hash5(p.seed, p.block_index,
                          (kStreamCell << 56U) ^ static_cast<uint64_t>(t),
                          static_cast<uint64_t>(c), static_cast<uint64_t>(a));
                const int src = uniform_index(h, lo, hi);
                if (p.mask[src] == 0) {
                    continue;
                }
                float vs = 0.0F;
                int k2   = 0;
                if (cell_state<D>(p, row, t, src, loc, inv, vs, k2) == kClean) {
                    fill  = vs;
                    found = true;
                }
            }
            if (!found) {
                atomicAdd(p.counters + 3, 1);
            }
        } else {
            fill = noise_fill(p, kStreamNoise, t, c);
        }
        value = level(p, w, c, fill);
    }
    const int dst = p.flip != 0 ? p.nchans - 1 - c : c;
    p.out[(static_cast<size_t>(dst) * p.capacity) + t] = value;
}

// Flagged rows without zero-DM: each channel copies a random unflagged
// sample within `time_radius` (already written), or takes the fill.
__global__ void apply_flagged(ApplyParams p) {
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int c = static_cast<int>(blockIdx.y);
    if (i >= p.nflagged || p.mask[c] == 0) {
        return;
    }
    const int t   = p.flagged[i];
    const int w   = window_of(t, p.window_len, p.nwin);
    const int dst = p.flip != 0 ? p.nchans - 1 - c : c;
    float* chan   = p.out + (static_cast<size_t>(dst) * p.capacity);
    if (p.fill != kFillNeighbour) {
        chan[t] = level(p, w, c, noise_fill(p, kStreamNoise, t, c));
        return;
    }
    const int lo = t > p.time_radius ? t - p.time_radius : 0;
    const int hi = min(t + p.time_radius, p.nsamps - 1);
    for (int a = 0; a < kMaxDraws; ++a) {
        const uint64_t h =
            hash5(p.seed, p.block_index,
                  (kStreamTime << 56U) ^ static_cast<uint64_t>(t),
                  static_cast<uint64_t>(c), static_cast<uint64_t>(a));
        const int src = uniform_index(h, lo, hi);
        if (p.time_flags[src] == 0) {
            chan[t] = chan[src];
            return;
        }
    }
    atomicAdd(p.counters + 3, 1);
    chan[t] = level(p, w, c, 0.0F);
}

// Flagged rows with zero-DM subtract or zdot: rebuilt in noise units from
// the chosen sources, then the row's band mean removed, so a refilled
// spectrum cancels like every kept one. One block per row.
__device__ inline float
rezero_value(const ApplyParams& p, int t, int c, bool& missed) {
    if (p.fill != kFillNeighbour) {
        return noise_fill(p, kStreamNoise, t, c);
    }
    const int lo  = t > p.time_radius ? t - p.time_radius : 0;
    const int hi  = min(t + p.time_radius, p.nsamps - 1);
    const int dst = p.flip != 0 ? p.nchans - 1 - c : c;
    for (int a = 0; a < kMaxDraws; ++a) {
        const uint64_t h =
            hash5(p.seed, p.block_index,
                  (kStreamTime << 56U) ^ static_cast<uint64_t>(t),
                  static_cast<uint64_t>(c), static_cast<uint64_t>(a));
        const int src = uniform_index(h, lo, hi);
        if (p.time_flags[src] != 0) {
            continue;
        }
        const float out = p.out[(static_cast<size_t>(dst) * p.capacity) + src];
        if (p.equalize != 0) {
            return (out - p.eq_loc) / p.eq_scale;
        }
        const int i = (window_of(src, p.window_len, p.nwin) * p.nchans) + c;
        return (out - p.loc_all[i]) * p.inv_all[i];
    }
    missed = true;
    return 0.0F;
}

__global__ void apply_flagged_rezero(ApplyParams p) {
    __shared__ double sums[kThreads];
    __shared__ double counts[kThreads];
    const int t = p.flagged[blockIdx.x];
    const int w = window_of(t, p.window_len, p.nwin);
    double sum = 0.0, count = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < p.nchans; c += blockDim.x) {
        if (p.mask[c] == 0) {
            continue;
        }
        bool missed   = false;
        const float v = rezero_value(p, t, c, missed);
        if (missed) {
            atomicAdd(p.counters + 3, 1);
        }
        if (p.inv_all[(w * p.nchans) + c] != 0.0F) {
            sum += v;
            count += 1.0;
        }
    }
    sums[threadIdx.x]   = sum;
    counts[threadIdx.x] = count;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (static_cast<int>(threadIdx.x) < half) {
            sums[threadIdx.x] += sums[threadIdx.x + half];
            counts[threadIdx.x] += counts[threadIdx.x + half];
        }
        __syncthreads();
    }
    const auto mean =
        static_cast<float>(counts[0] > 0.0 ? sums[0] / counts[0] : 0.0);
    __syncthreads();
    // Recompute each value (the draws are deterministic) and write it.
    for (int c = static_cast<int>(threadIdx.x); c < p.nchans; c += blockDim.x) {
        if (p.mask[c] == 0) {
            continue;
        }
        bool missed   = false;
        const float v = rezero_value(p, t, c, missed);
        const int dst = p.flip != 0 ? p.nchans - 1 - c : c;
        p.out[(static_cast<size_t>(dst) * p.capacity) + t] =
            level(p, w, c, v - mean);
    }
}

template <DataType D>
void DeviceRfi::Impl::apply(cudaStream_t q,
                            int nsamps,
                            int block,
                            int nchans,
                            int row,
                            const std::vector<uint8_t>& time_flags,
                            prepare::rfi::RfiReport& report) {
    const auto t         = Clock::now();
    const int window_len = as_int(m_window_len, "window");
    const int nwin       = std::max(nsamps / window_len, 1);
    const bool flip      = m_layout.df < 0.0;
    std::vector<int> flagged;
    for (int s = 0; s < nsamps; ++s) {
        if (time_flags[static_cast<std::size_t>(s)] != 0) {
            flagged.push_back(s);
        }
    }
    constexpr int kCounters = 4;
    fit(m_time_flags, time_flags.size());
    fit(m_flagged, std::max<std::size_t>(flagged.size(), 1));
    fit(m_counters, kCounters);
    fit(m_normalized,
        static_cast<std::size_t>(nchans) * static_cast<std::size_t>(block));
    upload_mask(q);
    FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_time_flags), time_flags.data(),
                                     time_flags.size(), cudaMemcpyHostToDevice,
                                     q));
    if (!flagged.empty()) {
        FROST_CUDA_CHECK(cudaMemcpyAsync(raw(m_flagged), flagged.data(),
                                         flagged.size() * sizeof(int),
                                         cudaMemcpyHostToDevice, q));
    }
    FROST_CUDA_CHECK(
        cudaMemsetAsync(raw(m_counters), 0, sizeof(int) * kCounters, q));
    FROST_CUDA_CHECK(
        cudaMemsetAsync(raw(m_normalized), 0,
                        sizeof(float) * static_cast<std::size_t>(nchans) *
                            static_cast<std::size_t>(block),
                        q));

    const auto zdm = m_cfg.zero_dm;
    ApplyParams p{};
    p.stride      = row;
    p.nsamps      = nsamps;
    p.nchans      = nchans;
    p.capacity    = block;
    p.flip        = flip ? 1 : 0;
    p.window_len  = window_len;
    p.nwin        = nwin;
    p.clip        = m_clip;
    p.narrow      = m_narrow ? 1 : 0;
    p.kspec       = m_cfg.kadane_spectrum.enabled ? 1 : 0;
    p.kchan       = m_cfg.kadane_channel.enabled ? 1 : 0;
    p.fill        = static_cast<int>(m_cfg.fill);
    p.zero_dm     = zdm == prepare::rfi::ZeroDMMode::kSubtract ? 1
                    : zdm == prepare::rfi::ZeroDMMode::kZdot   ? 2
                                                               : 0;
    p.transform   = m_transform ? 1 : 0;
    p.equalize    = m_cfg.equalize ? 1 : 0;
    p.eq_loc      = m_eq_loc;
    p.eq_scale    = m_eq_scale;
    p.chan_radius = as_int(m_chan_radius, "chan radius");
    p.time_radius = as_int(m_time_radius, "time radius");
    p.seed        = m_cfg.seed;
    p.block_index = m_block_index;
    p.loc_all     = raw(m_loc);
    p.scale_all   = raw(m_scale);
    p.inv_all     = raw(m_inv);
    p.mask        = raw(m_mask);
    p.time_flags  = raw(m_time_flags);
    p.skeep       = raw(m_skeep);
    p.zdot_a      = p.zero_dm == 2 ? raw(m_zdot_a) : nullptr;
    p.zdot_b      = p.zero_dm == 2 ? raw(m_zdot_b) : nullptr;
    p.kspec_pos   = p.kspec != 0 ? raw(m_kspec_pos) : nullptr;
    p.kspec_neg   = p.kspec != 0 ? raw(m_kspec_neg) : nullptr;
    p.seg_pos     = p.kchan != 0 ? raw(m_seg_pos) : nullptr;
    p.seg_neg     = p.kchan != 0 ? raw(m_seg_neg) : nullptr;
    p.flagged     = raw(m_flagged);
    p.nflagged    = static_cast<int>(flagged.size());
    p.out         = raw(m_normalized);
    p.counters    = raw(m_counters);

    apply_unflagged<D>
        <<<dim3(blocks_for(nsamps), nchans), kThreads, 0, q>>>(raw(m_bytes), p);
    check_launch();
    if (p.nflagged > 0) {
        if (m_rezero) {
            apply_flagged_rezero<<<p.nflagged, kThreads, 0, q>>>(p);
        } else {
            apply_flagged<<<dim3(blocks_for(p.nflagged), nchans), kThreads, 0,
                            q>>>(p);
        }
        check_launch();
    }
    int counters[kCounters] = {0, 0, 0, 0};
    FROST_CUDA_CHECK(cudaMemcpyAsync(counters, raw(m_counters),
                                     sizeof(counters), cudaMemcpyDeviceToHost,
                                     q));
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    m_cleaned                    = true;
    report.cells_narrow          = static_cast<SizeType>(counters[0]);
    report.cells_kadane_spectrum = static_cast<SizeType>(counters[1]);
    report.cells_kadane_channel  = static_cast<SizeType>(counters[2]);
    report.fill_fallbacks        = static_cast<SizeType>(counters[3]);
    report.t_apply               = seconds_since(t);
}

// Mean and std of the cleaned waterfall per window and channel, as the host
// re-measures after a transform: two passes in double, one block per cell.
__global__ void output_moments(const float* data,
                               int nchans,
                               int capacity,
                               int valid,
                               int flip,
                               int window_len,
                               int nwin,
                               float* out_loc,
                               float* out_scale) {
    __shared__ double acc[kThreads];
    const int w       = static_cast<int>(blockIdx.x);
    const int c       = static_cast<int>(blockIdx.y);
    const int begin   = w * window_len;
    const int end     = (w + 1 == nwin) ? valid : begin + window_len;
    const int dst     = flip != 0 ? nchans - 1 - c : c;
    const float* x    = data + (static_cast<size_t>(dst) * capacity);
    const auto reduce = [&](double v) {
        acc[threadIdx.x] = v;
        __syncthreads();
        for (int half = blockDim.x / 2; half > 0; half /= 2) {
            if (static_cast<int>(threadIdx.x) < half) {
                acc[threadIdx.x] += acc[threadIdx.x + half];
            }
            __syncthreads();
        }
        const double r = acc[0];
        __syncthreads();
        return r;
    };
    double s = 0.0;
    for (int t = begin + static_cast<int>(threadIdx.x); t < end;
         t += blockDim.x) {
        s += x[t];
    }
    const double n    = static_cast<double>(end - begin);
    const double mean = n > 0.0 ? reduce(s) / n : reduce(0.0);
    double ss         = 0.0;
    for (int t = begin + static_cast<int>(threadIdx.x); t < end;
         t += blockDim.x) {
        const double d = x[t] - mean;
        ss += d * d;
    }
    const double var = reduce(ss);
    if (threadIdx.x == 0) {
        out_loc[(w * nchans) + c] = static_cast<float>(mean);
        out_scale[(w * nchans) + c] =
            n > 0.0 ? static_cast<float>(sqrt(var / n)) : 0.0F;
    }
}

void DeviceRfi::Impl::measure_output(
    cudaStream_t q, int nchans, int capacity, int valid, bool flip) {
    const int window_len = as_int(m_window_len, "window");
    const int nwin       = std::max(valid / window_len, 1);
    const auto cells =
        static_cast<std::size_t>(nwin) * static_cast<std::size_t>(nchans);
    fit(m_out_loc, cells);
    fit(m_out_scale, cells);
    output_moments<<<dim3(nwin, nchans), kThreads, 0, q>>>(
        raw(m_normalized), nchans, capacity, valid, flip ? 1 : 0, window_len,
        nwin, raw(m_out_loc), raw(m_out_scale));
    check_launch();
}

// Calibrates the cleaned waterfall in place with each window's location and
// scale (the bandpass, or the output's moments after a transform).
__global__ void normalize_cleaned(float* data,
                                  int nchans,
                                  int capacity,
                                  int valid,
                                  int flip,
                                  int window_len,
                                  int nwin,
                                  const uint8_t* mask,
                                  const float* loc,
                                  const float* scale) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int c = static_cast<int>(blockIdx.y);
    if (t >= valid || mask[c] == 0) {
        return;
    }
    const int w       = window_of(t, window_len, nwin);
    const float sigma = scale[(w * nchans) + c];
    const int dst     = flip ? nchans - 1 - c : c;
    float& v          = data[(static_cast<size_t>(dst) * capacity) + t];
    v = (v - loc[(w * nchans) + c]) * (sigma > 0.0F ? 1.0F / sigma : 1.0F);
}

// Short warm tail with a transform, as RFICleaner::Impl::normalize_short:
// the preceding block's last-window bandpass, zdot fit and output
// calibration; per sample, the band mean of the unclipped samples. One
// thread per sample (a tail is under 64 samples).
template <DataType D>
__global__ void normalize_short_transform(const uint8_t* in,
                                          int stride,
                                          int nchans,
                                          int capacity,
                                          int valid,
                                          int flip,
                                          float clip,
                                          int zero_dm,
                                          int transform,
                                          int equalize,
                                          float eq_loc,
                                          float eq_scale,
                                          const uint8_t* mask,
                                          const float* tail_loc,
                                          const float* tail_scale,
                                          const float* out_loc,
                                          const float* out_scale,
                                          const float* zdot_a,
                                          const float* zdot_b,
                                          float* dest) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= valid) {
        return;
    }
    const uint8_t* row = in + (static_cast<size_t>(t) * stride);
    double sum         = 0.0;
    int count          = 0;
    for (int c = 0; c < nchans; ++c) {
        const float z = (dev_read<D>(row, c) - tail_loc[c]) *
                        (tail_scale[c] > 0.0F ? 1.0F / tail_scale[c] : 1.0F);
        if (mask[c] != 0 && tail_scale[c] > 0.0F && fabsf(z) <= clip) {
            sum += z;
            ++count;
        }
    }
    const float band_mean = count != 0 ? static_cast<float>(sum / count) : 0.0F;
    for (int c = 0; c < nchans; ++c) {
        if (mask[c] == 0) {
            continue;
        }
        const float x = dev_read<D>(row, c);
        const float z = (x - tail_loc[c]) *
                        (tail_scale[c] > 0.0F ? 1.0F / tail_scale[c] : 1.0F);
        float term    = 0.0F;
        if (zero_dm == 1) {
            term = band_mean;
        } else if (zero_dm == 2) {
            term = (zdot_a[c] * band_mean) + zdot_b[c];
        }
        const float transformed =
            tail_scale[c] <= 0.0F ? x
            : equalize != 0       ? eq_loc + (eq_scale * (z - term))
            : transform != 0      ? tail_loc[c] + (tail_scale[c] * (z - term))
                                  : x;
        const float scale = out_scale[c] > 0.0F ? 1.0F / out_scale[c] : 1.0F;
        const int dst     = flip != 0 ? nchans - 1 - c : c;
        dest[(static_cast<size_t>(dst) * capacity) + t] =
            (transformed - out_loc[c]) * scale;
    }
}

template <DataType D>
__global__ void normalize_kernel(const uint8_t* in,
                                 int stride,
                                 int nchans,
                                 int block_n,
                                 int valid,
                                 int flip,
                                 int window_len,
                                 int nwin,
                                 int calibration_windows,
                                 const uint8_t* mask,
                                 const float* loc,
                                 const float* scale,
                                 float* dest) {
    const int c     = static_cast<int>(blockIdx.x);
    const int dst_c = flip ? nchans - 1 - c : c;
    // Warm short tails retain the preceding window's bandpass and mask.
    // Only a cold start falls back to measuring the short block itself.
    float short_mean = 0.0F, short_std = 0.0F;
    const bool cold = valid < kMinBlockSamps && calibration_windows == 0;
    if (cold) {
        double mean = 0.0, variance = 0.0;
        for (int t = 0; t < valid; ++t) {
            const double x =
                dev_read<D>(in + static_cast<size_t>(t) * stride, c);
            const double delta = x - mean;
            mean += delta / (t + 1);
            variance += delta * (x - mean);
        }
        short_mean = static_cast<float>(mean);
        short_std  = valid ? static_cast<float>(sqrt(variance / valid)) : 0.0F;
    }
    for (int t = static_cast<int>(threadIdx.x); t < block_n; t += blockDim.x) {
        float value = 0.0F;
        if (t < valid && mask[c]) {
            const int w       = valid < kMinBlockSamps && !cold
                                    ? calibration_windows - 1
                                    : min(t / window_len, nwin - 1);
            const float mean  = cold ? short_mean : loc[w * nchans + c];
            const float sigma = cold ? short_std : scale[w * nchans + c];
            const float x =
                dev_read<D>(in + static_cast<size_t>(t) * stride, c);
            value = (x - mean) * (sigma > 0.0F ? 1.0F / sigma : 1.0F);
        }
        dest[static_cast<size_t>(dst_c) * block_n + t] = value;
    }
}

// Polynomial zero-DM fit: per time sample, the coefficient of every basis
// term from the clipped samples, summed over channels in ascending order
// as the host does. One thread per sample; reads are coalesced along t.
__global__ void poly_coefficients(const float* x,
                                  int nchans,
                                  int capacity,
                                  int valid,
                                  int nterms,
                                  float clip,
                                  const uint8_t* active,
                                  const float* basis,
                                  double* coef) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= valid) {
        return;
    }
    for (int j = 0; j < nterms; ++j) {
        coef[(static_cast<size_t>(j) * valid) + t] = 0.0;
    }
    for (int c = 0; c < nchans; ++c) {
        if (active[c] == 0) {
            continue;
        }
        float v = x[(static_cast<size_t>(c) * capacity) + t];
        v       = fminf(fmaxf(v, -clip), clip);
        for (int j = 0; j < nterms; ++j) {
            coef[(static_cast<size_t>(j) * valid) + t] +=
                static_cast<double>(basis[(j * nchans) + c]) *
                static_cast<double>(v);
        }
    }
}

// Subtracts the fit, term by term in the host's order.
__global__ void poly_subtract(float* x,
                              int nchans,
                              int capacity,
                              int valid,
                              int nterms,
                              const uint8_t* active,
                              const float* basis,
                              const double* coef) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    const int c = static_cast<int>(blockIdx.y);
    if (t >= valid || active[c] == 0) {
        return;
    }
    float& out = x[(static_cast<size_t>(c) * capacity) + t];
    float v    = out;
    for (int j = 0; j < nterms; ++j) {
        v -= static_cast<float>(static_cast<double>(basis[(j * nchans) + c]) *
                                coef[(static_cast<size_t>(j) * valid) + t]);
    }
    out = v;
}

void DeviceRfi::Impl::remove_polynomial(
    cudaStream_t q, int nchans, int capacity, int valid, bool flip) {
    if (m_cfg.zero_dm != prepare::rfi::ZeroDMMode::kPoly || valid == 0) {
        return;
    }
    const auto n = static_cast<std::size_t>(nchans);
    std::vector<uint8_t> active(n, 0);
    for (std::size_t c = 0; c < n; ++c) {
        active[flip ? n - 1 - c : c] = m_mask_host[c] != 0 ? 1 : 0;
    }
    const auto basis =
        prepare::rfi::detail::poly_zero_dm_basis(active, m_cfg.zero_dm_degree);
    const int nterms = static_cast<int>(basis.size() / n);
    if (nterms == 0) {
        return;
    }
    // The active flags ride in the basis buffer, after the basis.
    fit(m_poly_basis, basis.size() + ((n + sizeof(float) - 1) / sizeof(float)));
    fit(m_poly_coef,
        static_cast<std::size_t>(nterms) * static_cast<std::size_t>(valid));
    auto* dev_basis  = raw(m_poly_basis);
    auto* dev_active = reinterpret_cast<uint8_t*>(dev_basis + basis.size());
    FROST_CUDA_CHECK(cudaMemcpyAsync(dev_basis, basis.data(),
                                     basis.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, q));
    FROST_CUDA_CHECK(cudaMemcpyAsync(dev_active, active.data(), n,
                                     cudaMemcpyHostToDevice, q));
    poly_coefficients<<<blocks_for(valid), kThreads, 0, q>>>(
        raw(m_normalized), nchans, capacity, valid, nterms, m_clip, dev_active,
        dev_basis, raw(m_poly_coef));
    check_launch();
    poly_subtract<<<dim3(blocks_for(valid), nchans), kThreads, 0, q>>>(
        raw(m_normalized), nchans, capacity, valid, nterms, dev_active,
        dev_basis, raw(m_poly_coef));
    check_launch();
    // The host vectors above must outlive the asynchronous copies.
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
}

dmt::DeviceSpan<const float>
DeviceRfi::Impl::normalize_to_fdmt(SizeType nchans,
                                   SizeType nsamps,
                                   SizeType valid,
                                   bool flip,
                                   dmt::Stream stream) {
    if (!m_have_block || nchans != m_layout.nchans || nsamps != m_block ||
        valid != m_nsamps) {
        throw std::invalid_argument(
            "device normalization does not match the cleaned block");
    }
    if (flip != (m_layout.df < 0.0)) {
        throw std::invalid_argument(
            "device normalization must flip exactly when df < 0");
    }
    FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
    const auto q      = queue_of(stream);
    const int i_nch   = as_int(nchans, "nchans");
    const int i_cap   = as_int(nsamps, "nsamps");
    const int i_valid = as_int(valid, "valid");
    const int window  = as_int(m_window_len, "window");
    const int nwin    = std::max(as_int(valid / m_window_len, "windows"), 1);
    if (m_cleaned) {
        if (m_transform) {
            measure_output(q, i_nch, i_cap, i_valid, flip);
        }
        normalize_cleaned<<<dim3(blocks_for(i_valid), i_nch), kThreads, 0, q>>>(
            raw(m_normalized), i_nch, i_cap, i_valid, flip ? 1 : 0, window,
            nwin, raw(m_mask), m_transform ? raw(m_out_loc) : raw(m_loc),
            m_transform ? raw(m_out_scale) : raw(m_scale));
        check_launch();
        remove_polynomial(q, i_nch, i_cap, i_valid, flip);
        return {
            raw(m_normalized), nchans * nsamps, {gpu_backend(), m_device_id}};
    }
    // A block too short to clean: calibrate the raw samples directly, with
    // the preceding block's last window when there is one.
    fit(m_normalized, nchans * nsamps);
    const bool warm = m_calibration_windows > 0;
    if (warm && m_transform) {
        const auto last = (m_calibration_windows - 1) * nchans;
        FROST_CUDA_CHECK(cudaMemsetAsync(raw(m_normalized), 0,
                                         sizeof(float) * nchans * nsamps, q));
        dispatch_dtype(m_layout.dtype, [&]<DataType D>() {
            normalize_short_transform<D>
                <<<blocks_for(i_valid), kThreads, 0, q>>>(
                    raw(m_bytes), as_int(m_row_bytes, "row"), i_nch, i_cap,
                    i_valid, flip ? 1 : 0, m_clip,
                    m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kSubtract ? 1
                    : m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot   ? 2
                                                                         : 0,
                    m_transform ? 1 : 0, m_cfg.equalize ? 1 : 0, m_eq_loc,
                    m_eq_scale, raw(m_mask), raw(m_loc) + last,
                    raw(m_scale) + last, raw(m_out_loc) + last,
                    raw(m_out_scale) + last,
                    m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot
                        ? raw(m_zdot_a)
                        : nullptr,
                    m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot
                        ? raw(m_zdot_b)
                        : nullptr,
                    raw(m_normalized));
        });
    } else {
        dispatch_dtype(m_layout.dtype, [&]<DataType D>() {
            normalize_kernel<D><<<i_nch, kThreads, 0, q>>>(
                raw(m_bytes), as_int(m_row_bytes, "row"), i_nch, i_cap, i_valid,
                flip ? 1 : 0, window, nwin,
                as_int(m_calibration_windows, "calibration windows"),
                raw(m_mask), raw(m_loc), raw(m_scale), raw(m_normalized));
        });
    }
    check_launch();
    remove_polynomial(q, i_nch, i_cap, i_valid, flip);
    return {raw(m_normalized), nchans * nsamps, {gpu_backend(), m_device_id}};
}

#define FROST_RFI_INSTANTIATE_APPLY(d)                                         \
    template void DeviceRfi::Impl::apply<d>(cudaStream_t, int, int, int, int,  \
                                            const std::vector<uint8_t>&,       \
                                            prepare::rfi::RfiReport&);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_INSTANTIATE_APPLY)
#undef FROST_RFI_INSTANTIATE_APPLY

} // namespace frost::pipeline::device
