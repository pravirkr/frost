// Device RFI write-back and normalization (docs/rfi.md "Replacement",
// "Normalization", "zero-DM"): the cleaned block is written in input units,
// as float, straight into the FDMT-order waterfall that FDMTBoxcar reads,
// then calibrated in place, then the polynomial zero-DM fit is removed.
// This mirrors RFICleaner::execute_normalized, which runs the cleaner on
// float samples: fills are not rounded to the input's integer grid. The
// raw bytes uploaded by execute() are read only.

#include "lib/cuda/device_rfi_detail.cuh"
#include "lib/prepare/waterfall_codes.hpp"

namespace frost::pipeline::device {

namespace {

__device__ inline int window_of(int t, int window_len, int nwin) {
    const int w = t / window_len;
    return w < nwin ? w : nwin - 1;
}

// Cell states, as RFICleaner's CellState.
enum : uint8_t { kClean, kUnmeasured, kExcised };

} // namespace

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
    const int t =
        p.t_lo + static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (t >= p.t_hi || p.mask[c] == 0 || p.time_flags[t] != 0) {
        return;
    }
    const bool count   = t >= p.count_lo && t < p.count_hi;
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
        if (count) {
            atomicAdd(p.counters + kind, 1);
        }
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
            if (!found && count) {
                atomicAdd(p.counters + 3, 1);
            }
        } else {
            fill = noise_fill(p, kStreamNoise, t, c);
        }
        value = level(p, w, c, fill);
    }
    const int dst = p.flip != 0 ? p.nchans - 1 - c : c;
    p.out[(static_cast<size_t>(dst) * p.capacity) + (t - p.out_t0)] = value;
}

// Flagged rows without zero-DM: each channel copies a random unflagged
// sample within `time_radius` (already written), or takes the fill.
__global__ void apply_flagged(ApplyParams p) {
    const int i =
        p.f_lo + static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (i >= p.f_hi || p.mask[c] == 0) {
        return;
    }
    const int t   = p.flagged[i];
    const int w   = window_of(t, p.window_len, p.nwin);
    const int dst = p.flip != 0 ? p.nchans - 1 - c : c;
    // Column 0 holds sample out_t0.
    float* chan = p.out + (static_cast<size_t>(dst) * p.capacity);
    const int o = p.out_t0;
    if (p.fill != kFillNeighbour) {
        chan[t - o] = level(p, w, c, noise_fill(p, kStreamNoise, t, c));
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
            const int ws = window_of(src, p.window_len, p.nwin);
            if (ws == w || p.equalize != 0) {
                chan[t - o] = chan[src - o];
            } else {
                // Across a calibration window: the source's noise units
                // (RFICleaner does the same).
                const int k = (ws * p.nchans) + c;
                chan[t - o] = level(
                    p, w, c, (chan[src - o] - p.loc_all[k]) * p.inv_all[k]);
            }
            return;
        }
    }
    atomicAdd(p.counters + 3, 1);
    chan[t - o] = level(p, w, c, 0.0F);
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
        const float out =
            p.out[(static_cast<size_t>(dst) * p.capacity) + (src - p.out_t0)];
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
    const int t = p.flagged[p.f_lo + static_cast<int>(blockIdx.x)];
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
        p.out[(static_cast<size_t>(dst) * p.capacity) + (t - p.out_t0)] =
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
    const bool chunked      = m_codes && m_chunk.chunk > 0;
    fit(m_time_flags, time_flags.size());
    fit(m_flagged, std::max<std::size_t>(flagged.size(), 1));
    fit(m_counters, kCounters);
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
    if (!chunked) {
        fit(m_normalized,
            static_cast<std::size_t>(nchans) * static_cast<std::size_t>(block));
        FROST_CUDA_CHECK(
            cudaMemsetAsync(raw(m_normalized), 0,
                            sizeof(float) * static_cast<std::size_t>(nchans) *
                                static_cast<std::size_t>(block),
                            q));
    }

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
    p.out         = chunked ? nullptr : raw(m_normalized);
    p.counters    = raw(m_counters);
    // The whole block: every sample, every flagged row, column 0 = sample 0.
    p.t_lo         = 0;
    p.t_hi         = nsamps;
    p.f_lo         = 0;
    p.f_hi         = p.nflagged;
    p.out_t0       = 0;
    p.count_lo     = 0;
    p.count_hi     = nsamps;
    m_apply        = p;
    m_flagged_host = std::move(flagged);
    if (chunked) {
        // codes_to_fdmt() writes the block chunk by chunk; the host vectors
        // above must outlive the asynchronous copies.
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
        m_apply_pending = true;
        m_cleaned       = true;
        report.t_apply  = seconds_since(t);
        return;
    }
    apply_range<D>(q);
    finish_apply(q, t, report);
}

template <DataType D> void DeviceRfi::Impl::apply_range(cudaStream_t q) {
    const ApplyParams& p = m_apply;
    const int unflagged  = p.t_hi - p.t_lo;
    const int nflagged   = p.f_hi - p.f_lo;
    if (unflagged > 0) {
        apply_unflagged<D>
            <<<dim3(blocks_for(unflagged), p.nchans), kThreads, 0, q>>>(
                raw(m_bytes), p);
        check_launch();
    }
    if (nflagged > 0) {
        if (m_rezero) {
            apply_flagged_rezero<<<nflagged, kThreads, 0, q>>>(p);
        } else {
            apply_flagged<<<dim3(blocks_for(nflagged), p.nchans), kThreads, 0,
                            q>>>(p);
        }
        check_launch();
    }
}

void DeviceRfi::Impl::finish_apply(cudaStream_t q,
                                   Clock::time_point start,
                                   prepare::rfi::RfiReport& report) {
    constexpr int kCounters = 4;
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
    report.t_apply += seconds_since(start);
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
// Samples [t_lo, t_hi); column 0 of `data` is sample t0.
__global__ void normalize_cleaned(float* data,
                                  int nchans,
                                  int capacity,
                                  int t0,
                                  int t_lo,
                                  int t_hi,
                                  int flip,
                                  int window_len,
                                  int nwin,
                                  const uint8_t* mask,
                                  const float* loc,
                                  const float* scale) {
    const int t =
        t_lo + static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (t >= t_hi || mask[c] == 0) {
        return;
    }
    const int w       = window_of(t, window_len, nwin);
    const float sigma = scale[(w * nchans) + c];
    const int dst     = flip ? nchans - 1 - c : c;
    float& v          = data[(static_cast<size_t>(dst) * capacity) + (t - t0)];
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
// Samples [t_lo, t_lo + n); column 0 of `x` is sample t0; coefficient
// (j, t) at coef[j * n + t - t_lo].
__global__ void poly_coefficients(const float* x,
                                  int nchans,
                                  int capacity,
                                  int t0,
                                  int t_lo,
                                  int n,
                                  int nterms,
                                  float clip,
                                  const uint8_t* active,
                                  const float* basis,
                                  double* coef) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i >= n) {
        return;
    }
    const int col = t_lo + i - t0;
    for (int j = 0; j < nterms; ++j) {
        coef[(static_cast<size_t>(j) * n) + i] = 0.0;
    }
    for (int c = 0; c < nchans; ++c) {
        if (active[c] == 0) {
            continue;
        }
        float v = x[(static_cast<size_t>(c) * capacity) + col];
        v       = fminf(fmaxf(v, -clip), clip);
        for (int j = 0; j < nterms; ++j) {
            coef[(static_cast<size_t>(j) * n) + i] +=
                static_cast<double>(basis[(j * nchans) + c]) *
                static_cast<double>(v);
        }
    }
}

// Subtracts the fit, term by term in the host's order.
__global__ void poly_subtract(float* x,
                              int nchans,
                              int capacity,
                              int t0,
                              int t_lo,
                              int n,
                              int nterms,
                              const uint8_t* active,
                              const float* basis,
                              const double* coef) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (i >= n || active[c] == 0) {
        return;
    }
    float& out = x[(static_cast<size_t>(c) * capacity) + (t_lo + i - t0)];
    float v    = out;
    for (int j = 0; j < nterms; ++j) {
        v -= static_cast<float>(static_cast<double>(basis[(j * nchans) + c]) *
                                coef[(static_cast<size_t>(j) * n) + i]);
    }
    out = v;
}

int DeviceRfi::Impl::prepare_polynomial(cudaStream_t q, int nchans, bool flip) {
    if (m_cfg.zero_dm != prepare::rfi::ZeroDMMode::kPoly) {
        return 0;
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
        return 0;
    }
    // The active flags ride in the basis buffer, after the basis.
    fit(m_poly_basis, basis.size() + ((n + sizeof(float) - 1) / sizeof(float)));
    auto* dev_basis  = raw(m_poly_basis);
    auto* dev_active = reinterpret_cast<uint8_t*>(dev_basis + basis.size());
    FROST_CUDA_CHECK(cudaMemcpyAsync(dev_basis, basis.data(),
                                     basis.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, q));
    FROST_CUDA_CHECK(cudaMemcpyAsync(dev_active, active.data(), n,
                                     cudaMemcpyHostToDevice, q));
    // The host vectors above must outlive the asynchronous copies.
    FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    return nterms;
}

void DeviceRfi::Impl::remove_polynomial(cudaStream_t q,
                                        float* x,
                                        int nchans,
                                        int capacity,
                                        int t0,
                                        int t_lo,
                                        int t_hi,
                                        int nterms) {
    const int n = t_hi - t_lo;
    if (nterms == 0 || n <= 0) {
        return;
    }
    const auto basis_size =
        static_cast<std::size_t>(nterms) * static_cast<std::size_t>(nchans);
    auto* dev_basis  = raw(m_poly_basis);
    auto* dev_active = reinterpret_cast<uint8_t*>(dev_basis + basis_size);
    fit(m_poly_coef,
        static_cast<std::size_t>(nterms) * static_cast<std::size_t>(n));
    poly_coefficients<<<blocks_for(n), kThreads, 0, q>>>(
        x, nchans, capacity, t0, t_lo, n, nterms, m_clip, dev_active, dev_basis,
        raw(m_poly_coef));
    check_launch();
    poly_subtract<<<dim3(blocks_for(n), nchans), kThreads, 0, q>>>(
        x, nchans, capacity, t0, t_lo, n, nterms, dev_active, dev_basis,
        raw(m_poly_coef));
    check_launch();
}

void DeviceRfi::Impl::remove_polynomial(
    cudaStream_t q, int nchans, int capacity, int valid, bool flip) {
    if (valid == 0) {
        return;
    }
    const int nterms = prepare_polynomial(q, nchans, flip);
    remove_polynomial(q, raw(m_normalized), nchans, capacity, 0, 0, valid,
                      nterms);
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
    // A chunked 8-bit clean never sizes m_normalized, whatever the block's
    // state.
    if (m_codes && m_chunk.chunk > 0) {
        throw std::logic_error(
            "DeviceRfi: an 8-bit block goes to codes_to_fdmt");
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
            raw(m_normalized), i_nch, i_cap, 0, 0, i_valid, flip ? 1 : 0,
            window, nwin, raw(m_mask),
            m_transform ? raw(m_out_loc) : raw(m_loc),
            m_transform ? raw(m_out_scale) : raw(m_scale));
        check_launch();
        remove_polynomial(q, i_nch, i_cap, i_valid, flip);
        return {
            raw(m_normalized), nchans * nsamps, {gpu_backend(), m_device_id}};
    }
    // A block too short to clean: calibrate the raw samples directly, with
    // the preceding block's last window when there is one.
    fit(m_normalized, nchans * nsamps);
    normalize_short(q, raw(m_normalized), i_cap, i_nch, i_valid, flip);
    return {raw(m_normalized), nchans * nsamps, {gpu_backend(), m_device_id}};
}

void DeviceRfi::Impl::normalize_short(cudaStream_t q,
                                      float* dest,
                                      int capacity,
                                      int nchans,
                                      int valid,
                                      bool flip) {
    const int window = as_int(m_window_len, "window");
    const int nwin   = std::max(valid / window, 1);
    const bool warm  = m_calibration_windows > 0;
    if (warm && m_transform) {
        const auto last =
            (m_calibration_windows - 1) * static_cast<SizeType>(nchans);
        FROST_CUDA_CHECK(
            cudaMemsetAsync(dest, 0,
                            sizeof(float) * static_cast<std::size_t>(nchans) *
                                static_cast<std::size_t>(capacity),
                            q));
        dispatch_dtype(m_layout.dtype, [&]<DataType D>() {
            normalize_short_transform<D><<<blocks_for(valid), kThreads, 0, q>>>(
                raw(m_bytes), as_int(m_row_bytes, "row"), nchans, capacity,
                valid, flip ? 1 : 0, m_clip,
                m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kSubtract ? 1
                : m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot   ? 2
                                                                     : 0,
                m_transform ? 1 : 0, m_cfg.equalize ? 1 : 0, m_eq_loc,
                m_eq_scale, raw(m_mask), raw(m_loc) + last, raw(m_scale) + last,
                raw(m_out_loc) + last, raw(m_out_scale) + last,
                m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot ? raw(m_zdot_a)
                                                                 : nullptr,
                m_cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot ? raw(m_zdot_b)
                                                                 : nullptr,
                dest);
        });
    } else {
        dispatch_dtype(m_layout.dtype, [&]<DataType D>() {
            normalize_kernel<D><<<nchans, kThreads, 0, q>>>(
                raw(m_bytes), as_int(m_row_bytes, "row"), nchans, capacity,
                valid, flip ? 1 : 0, window, nwin,
                as_int(m_calibration_windows, "calibration windows"),
                raw(m_mask), raw(m_loc), raw(m_scale), dest);
        });
    }
    check_launch();
    if (valid > 0) {
        const int nterms = prepare_polynomial(q, nchans, flip);
        remove_polynomial(q, dest, nchans, capacity, 0, 0, valid, nterms);
        FROST_CUDA_CHECK(cudaStreamSynchronize(q));
    }
}

// One thread per waterfall sample, as quantise_waterfall on the host.
__global__ void quantise_kernel(const float* in, size_t n, uint8_t* out) {
    const size_t i =
        (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n) {
        out[i] = prepare::codes::quantise(in[i]);
    }
}

// Samples [t_lo, t_hi) of every channel row of `x` (column 0 is sample t0)
// into the 8-bit waterfall (`block` samples per channel).
__global__ void quantise_rows(const float* x,
                              int capacity,
                              int t0,
                              int t_lo,
                              int t_hi,
                              uint8_t* codes,
                              int block) {
    const int t =
        t_lo + static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto c = static_cast<size_t>(blockIdx.y);
    if (t >= t_hi) {
        return;
    }
    codes[(c * static_cast<size_t>(block)) + static_cast<size_t>(t)] =
        prepare::codes::quantise(x[(c * static_cast<size_t>(capacity)) +
                                   static_cast<size_t>(t - t0)]);
}

dmt::DeviceSpan<const uint8_t>
DeviceRfi::Impl::codes_to_fdmt(SizeType nchans,
                               SizeType nsamps,
                               SizeType valid,
                               bool flip,
                               dmt::Stream stream,
                               prepare::rfi::RfiReport& report) {
    if (!m_codes) {
        throw std::logic_error("DeviceRfi was not built for 8-bit codes");
    }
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
    const int i_block = as_int(nsamps, "nsamps");
    const int i_valid = as_int(valid, "valid");
    const auto cells  = nchans * nsamps;
    if (m_apply_pending) {
        return chunked_codes(q, i_nch, i_block, i_valid, flip, report);
    }
    if (m_chunk.chunk > 0) {
        // A cleaned block's codes were written by chunked_codes(); the raw
        // samples must not be calibrated again as a short tail.
        if (m_cleaned) {
            throw std::logic_error(
                "DeviceRfi: this block's codes were already produced");
        }
        // A short tail, calibrated into the scratch, never a whole float
        // block.
        fit(m_scratch, nchans * valid);
        normalize_short(q, raw(m_scratch), i_valid, i_nch, i_valid, flip);
        fit(m_codes_out, cells);
        FROST_CUDA_CHECK(
            cudaMemsetAsync(raw(m_codes_out),
                            static_cast<int>(prepare::codes::kMean), cells, q));
        if (i_valid > 0) {
            quantise_rows<<<dim3(blocks_for(i_valid), i_nch), kThreads, 0, q>>>(
                raw(m_scratch), i_valid, 0, 0, i_valid, raw(m_codes_out),
                i_block);
            check_launch();
        }
        return {raw(m_codes_out), cells, {gpu_backend(), m_device_id}};
    }
    // Zero-DM subtract, zdot or equalise: the whole float block first.
    const auto floats = normalize_to_fdmt(nchans, nsamps, valid, flip, stream);
    fit(m_codes_out, floats.size());
    const auto blocks = static_cast<unsigned>((floats.size() + kThreads - 1) /
                                              static_cast<size_t>(kThreads));
    quantise_kernel<<<blocks, kThreads, 0, q>>>(floats.data(), floats.size(),
                                                raw(m_codes_out));
    check_launch();
    return {raw(m_codes_out), floats.size(), {gpu_backend(), m_device_id}};
}

dmt::DeviceSpan<const uint8_t>
DeviceRfi::Impl::chunked_codes(cudaStream_t q,
                               int nchans,
                               int block,
                               int valid,
                               bool flip,
                               prepare::rfi::RfiReport& report) {
    const auto start = Clock::now();
    const int chunk  = as_int(m_chunk.chunk, "chunk");
    const int halo   = as_int(m_chunk.halo, "halo");
    const int cap    = std::min(valid, chunk + (2 * halo));
    const int window = as_int(m_window_len, "window");
    const int nwin   = std::max(valid / window, 1);
    const auto cells =
        static_cast<std::size_t>(nchans) * static_cast<std::size_t>(block);
    const auto rows_n =
        static_cast<std::size_t>(nchans) * static_cast<std::size_t>(cap);
    fit(m_scratch, rows_n);
    fit(m_codes_out, cells);
    FROST_CUDA_CHECK(cudaMemsetAsync(
        raw(m_codes_out), static_cast<int>(prepare::codes::kMean), cells, q));
    const int nterms = prepare_polynomial(q, nchans, flip);
    for (int t0 = 0; t0 < valid; t0 += chunk) {
        const int t1 = std::min(valid, t0 + chunk);
        const int lo = std::max(0, t0 - halo);
        const int hi = std::min(valid, t1 + halo);
        // Masked channels and unwritten (flagged halo) cells stay zero.
        FROST_CUDA_CHECK(
            cudaMemsetAsync(raw(m_scratch), 0, sizeof(float) * rows_n, q));
        auto& p    = m_apply;
        p.out      = raw(m_scratch);
        p.capacity = cap;
        p.out_t0   = lo;
        p.t_lo     = lo;
        p.t_hi     = hi;
        p.count_lo = t0;
        p.count_hi = t1;
        p.f_lo     = static_cast<int>(
            std::lower_bound(m_flagged_host.begin(), m_flagged_host.end(), t0) -
            m_flagged_host.begin());
        p.f_hi = static_cast<int>(
            std::lower_bound(m_flagged_host.begin(), m_flagged_host.end(), t1) -
            m_flagged_host.begin());
        dispatch_dtype(m_layout.dtype,
                       [&]<DataType D>() { apply_range<D>(q); });
        normalize_cleaned<<<dim3(blocks_for(t1 - t0), nchans), kThreads, 0,
                            q>>>(raw(m_scratch), nchans, cap, lo, t0, t1,
                                 flip ? 1 : 0, window, nwin, raw(m_mask),
                                 raw(m_loc), raw(m_scale));
        check_launch();
        remove_polynomial(q, raw(m_scratch), nchans, cap, lo, t0, t1, nterms);
        quantise_rows<<<dim3(blocks_for(t1 - t0), nchans), kThreads, 0, q>>>(
            raw(m_scratch), cap, lo, t0, t1, raw(m_codes_out), block);
        check_launch();
    }
    m_apply_pending = false;
    finish_apply(q, start, report);
    return {raw(m_codes_out), cells, {gpu_backend(), m_device_id}};
}

#define FROST_RFI_INSTANTIATE_APPLY(d)                                         \
    template void DeviceRfi::Impl::apply<d>(cudaStream_t, int, int, int, int,  \
                                            const std::vector<uint8_t>&,       \
                                            prepare::rfi::RfiReport&);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_INSTANTIATE_APPLY)
#undef FROST_RFI_INSTANTIATE_APPLY

} // namespace frost::pipeline::device
