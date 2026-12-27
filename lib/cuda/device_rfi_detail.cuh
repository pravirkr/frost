#pragma once

// Shared declarations for the device RFI split (lib/cuda/device_rfi_*.cu):
// measurement (device_rfi_measure_cuda.cu), flags and the public wrappers
// (device_rfi_cuda.cu), and the float write-back, normalization and
// polynomial zero-DM (device_rfi_apply_cuda.cu).
// Included only from device translation units.
//
// This project does not enable CUDA relocatable device code (no -rdc=true),
// so a __global__ kernel can only be launched from the translation unit
// that defines it, and a __device__ helper called from kernels in more
// than one .cu file must be defined here (inline) so every TU gets its
// own copy. Each phase file therefore keeps its kernels, its host launch
// wrapper, and the Impl method that drives them together; other files
// call only that method, declared below, never the kernel itself.

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <frost/common/numeric.hpp>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/device.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline::device {

using Clock = std::chrono::steady_clock;

constexpr dmt::Backend gpu_backend() {
#ifdef FROST_ENABLE_HIP
    return dmt::Backend::kHIP;
#else
    return dmt::Backend::kCUDA;
#endif
}

constexpr int kThreads     = 128;
constexpr int kMaxBandpass = 3125;
constexpr int kMinWindow   = 5;
// Same floor as RFICleaner: tail blocks this short pass through untouched.
constexpr int kMinBlockSamps    = 64;
constexpr int kMaxDraws         = 10;
constexpr float kMadToStd       = 1.4826F;
constexpr double kClipSigma     = 4.5;
constexpr int kClipIters        = 2;
constexpr uint64_t kStreamCell  = 1;
constexpr uint64_t kStreamTime  = 2;
constexpr uint64_t kStreamNoise = 3;

inline double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline int as_int(SizeType n, const char* what) {
    if (n > static_cast<SizeType>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string(what) + " does not fit in int");
    }
    return static_cast<int>(n);
}

template <typename T> T* raw(gpu::DeviceVector<T>& vec) {
    return thrust::raw_pointer_cast(vec.data());
}
template <typename T> const T* raw(const gpu::DeviceVector<T>& vec) {
    return thrust::raw_pointer_cast(vec.data());
}

inline int blocks_for(int n) {
    return n <= 0 ? 0 : (n + kThreads - 1) / kThreads;
}

inline cudaStream_t queue_of(dmt::Stream stream) {
    if (stream.native == nullptr) {
        throw std::invalid_argument(
            "device RFI requires the pipeline stream, not the null stream");
    }
    return static_cast<cudaStream_t>(stream.native);
}

inline void check_launch() { FROST_CUDA_CHECK(cudaGetLastError()); }

inline SizeType count_zeros(const std::vector<uint8_t>& v) {
    return static_cast<SizeType>(
        std::count(v.begin(), v.end(), static_cast<uint8_t>(0)));
}

template <typename T> void fit(gpu::DeviceVector<T>& vec, std::size_t n) {
    if (vec.size() < n) {
        vec.resize(n);
    }
}

// ---------------------------------------------------------------------
// Device-side helpers shared by kernels in more than one phase file.
// Each is `inline`/a function template so every including TU compiles
// its own copy; none of these are launched directly as kernels.
// ---------------------------------------------------------------------

__host__ __device__ inline float ord_min(float a, float b) {
    return b < a ? b : a;
}
__host__ __device__ inline float ord_max(float a, float b) {
    return a < b ? b : a;
}

__host__ __device__ inline float median3(float a, float b, float c) {
    return a < b ? (b < c ? b : (a < c ? c : a))
                 : (a < c ? a : (b < c ? c : b));
}

__host__ __device__ inline float
median5(float a, float b, float c, float d, float e) {
    const float f = ord_max(ord_min(a, b), ord_min(c, d));
    const float g = ord_min(ord_max(a, b), ord_max(c, d));
    return median3(e, f, g);
}

__host__ __device__ inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

__host__ __device__ inline uint64_t
hash5(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e) {
    return splitmix64(
        splitmix64(splitmix64(splitmix64(splitmix64(a) ^ b) ^ c) ^ d) ^ e);
}

__host__ __device__ inline int uniform_index(uint64_t h, int lo, int hi) {
    return lo + static_cast<int>(h % static_cast<uint64_t>(hi - lo + 1));
}

// Same Box-Muller deviate as kernels::normal in lib/cpu/rfi_kernels.hpp.
__device__ inline double uniform_open(uint64_t h) {
    return (static_cast<double>(h >> 11U) + 0.5) * 0x1.0p-53;
}
__device__ inline float normal_deviate(uint64_t h) {
    constexpr double kTwoPi = 6.283185307179586;
    const double u1         = uniform_open(h);
    const double u2         = uniform_open(splitmix64(h));
    return static_cast<float>(sqrt(-2.0 * log(u1)) * cos(kTwoPi * u2));
}

// kernels::KadaneState::append (lib/internal/rfi_shared.hpp) for device
// code, on the same plain struct so chunk states combine on the host.
__device__ inline IndexType run_length(const prepare::rfi::kernels::Run& r) {
    return r.end - r.start + 1;
}
__device__ inline void
kadane_append(prepare::rfi::kernels::KadaneState& k, IndexType i, double u) {
    if (k.empty) {
        k.empty  = false;
        k.first  = i;
        k.prefix = {0.0, i, i - 1};
        k.suffix = {0.0, i, i - 1};
        k.best   = k.suffix;
    }
    k.last = i;
    k.total += u;
    if (k.total > k.prefix.sum) {
        k.prefix = {k.total, k.first, i};
    }
    if (k.suffix.sum + u > 0.0) {
        if (run_length(k.suffix) <= 0) {
            k.suffix.start = i;
        }
        k.suffix.sum += u;
        k.suffix.end = i;
    } else {
        k.suffix = {0.0, i + 1, i};
    }
    if (k.suffix.sum > k.best.sum) {
        k.best = k.suffix;
    }
}

template <DataType D> __host__ __device__ constexpr int sample_bits() {
    if constexpr (D == DataType::kUInt1) {
        return 1;
    } else if constexpr (D == DataType::kUInt2) {
        return 2;
    } else if constexpr (D == DataType::kUInt4) {
        return 4;
    } else if constexpr (D == DataType::kUInt8) {
        return 8;
    } else if constexpr (D == DataType::kUInt16) {
        return 16;
    } else {
        return 32; // kUInt32 and kFloat32
    }
}

template <DataType D>
__device__ inline float dev_read(const uint8_t* row, int c) {
    if constexpr (D == DataType::kFloat32) {
        float v;
        memcpy(&v, row + (static_cast<size_t>(c) * 4), sizeof(v));
        return v;
    } else if constexpr (D == DataType::kUInt8) {
        return static_cast<float>(row[c]);
    } else if constexpr (D == DataType::kUInt16) {
        const unsigned lo = row[c * 2];
        const unsigned hi = row[(c * 2) + 1];
        return static_cast<float>(lo | (hi << 8U));
    } else if constexpr (D == DataType::kUInt32) {
        unsigned v = row[c * 4];
        v |= static_cast<unsigned>(row[(c * 4) + 1]) << 8U;
        v |= static_cast<unsigned>(row[(c * 4) + 2]) << 16U;
        v |= static_cast<unsigned>(row[(c * 4) + 3]) << 24U;
        return static_cast<float>(v);
    } else {
        constexpr int kBits      = sample_bits<D>();
        constexpr unsigned kMask = (1U << kBits) - 1U;
        const int bit            = c * kBits;
        const unsigned shift     = static_cast<unsigned>(bit) & 7U;
        return static_cast<float>((row[bit >> 3] >> shift) & kMask);
    }
}

// Same double clip loop as refine_bandpass in lib/cpu/rfi_cpu_measure.cpp.
// One thread owns the channel, so the accumulation order matches the host.
__device__ inline bool
refine_bandpass(const float* v, int m, int stride, float& loc, float& scale) {
    float lo = v[0];
    float hi = v[0];
    for (int i = 1; i < m; ++i) {
        const float x = v[i * stride];
        lo            = ord_min(lo, x);
        hi            = ord_max(hi, x);
    }
    if (!(hi > lo)) {
        loc   = lo;
        scale = 0.0F;
        return false;
    }
    double centre = static_cast<double>(loc);
    double s      = static_cast<double>(scale);
    if (!(s > 0.0)) {
        double mean = 0.0;
        for (int i = 0; i < m; ++i) {
            mean += static_cast<double>(v[i * stride]);
        }
        mean /= static_cast<double>(m);
        double ss = 0.0;
        for (int i = 0; i < m; ++i) {
            const double d = static_cast<double>(v[i * stride]) - mean;
            ss += d * d;
        }
        s = sqrt(ss / static_cast<double>(m));
    }
    for (int it = 0; it < kClipIters; ++it) {
        const double cut = kClipSigma * s;
        double count     = 0.0;
        double sum       = 0.0;
        float kept_lo    = 0.0F;
        float kept_hi    = 0.0F;
        for (int i = 0; i < m; ++i) {
            const float x  = v[i * stride];
            const double d = static_cast<double>(x) - centre;
            if (fabs(d) <= cut) {
                kept_lo = count == 0.0 ? x : ord_min(kept_lo, x);
                kept_hi = count == 0.0 ? x : ord_max(kept_hi, x);
                count += 1.0;
                sum += d;
            }
        }
        // Equal clipped samples: keep the last estimate with spread (see
        // lib/internal/rfi_kernels.hpp).
        if (count < 2.0 || !(kept_hi > kept_lo)) {
            break;
        }
        const double shift = sum / count;
        double ss          = 0.0;
        for (int i = 0; i < m; ++i) {
            const double d = static_cast<double>(v[i * stride]) - centre;
            if (fabs(d) <= cut) {
                const double e = d - shift;
                ss += e * e;
            }
        }
        const double clipped = sqrt(ss / count);
        if (!(clipped > 0.0)) {
            break;
        }
        centre += shift;
        s = clipped;
    }
    loc   = static_cast<float>(centre);
    scale = static_cast<float>(s);
    return true;
}

template <DataType D>
__device__ inline bool is_clean(const uint8_t* row,
                                int c,
                                const float* loc,
                                const float* inv,
                                const uint8_t* mask,
                                int narrow,
                                float clip) {
    if (mask[c] == 0 || inv[c] == 0.0F) {
        return false;
    }
    const float z = (dev_read<D>(row, c) - loc[c]) * inv[c];
    return !(narrow != 0 && fabsf(z) > clip);
}

// Instantiates F(D) for every sample type the device cleans.
#define FROST_RFI_FOR_EACH_DEVICE_CODEC(F)                                     \
    F(DataType::kUInt1)                                                        \
    F(DataType::kUInt2)                                                        \
    F(DataType::kUInt4)                                                        \
    F(DataType::kUInt8)                                                        \
    F(DataType::kUInt16)                                                       \
    F(DataType::kUInt32)                                                       \
    F(DataType::kFloat32)

// Calls `f.template operator()<D>()` for the layout's sample type.
template <typename F> void dispatch_dtype(DataType dtype, F&& f) {
    switch (dtype) {
    case DataType::kUInt1:
        f.template operator()<DataType::kUInt1>();
        return;
    case DataType::kUInt2:
        f.template operator()<DataType::kUInt2>();
        return;
    case DataType::kUInt4:
        f.template operator()<DataType::kUInt4>();
        return;
    case DataType::kUInt8:
        f.template operator()<DataType::kUInt8>();
        return;
    case DataType::kUInt16:
        f.template operator()<DataType::kUInt16>();
        return;
    case DataType::kUInt32:
        f.template operator()<DataType::kUInt32>();
        return;
    case DataType::kFloat32:
        f.template operator()<DataType::kFloat32>();
        return;
    }
}

// Everything the write-back kernels read, by value. A launch covers
// unflagged samples [t_lo, t_hi) and flagged rows flagged[f_lo, f_hi);
// output column 0 is sample out_t0 (0 for the whole-block float waterfall,
// the chunk's first halo sample for a chunked 8-bit clean). Cell counters
// count only samples in [count_lo, count_hi), so halos are not counted
// twice.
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
    int t_lo;
    int t_hi;
    int f_lo;
    int f_hi;
    int out_t0;
    int count_lo;
    int count_hi;
};

class DeviceRfi::Impl {
public:
    Impl(dmt::Backend backend,
         int device_id,
         prepare::rfi::RfiConfig cfg,
         const prepare::rfi::BlockLayout& layout,
         float baseline_length,
         bool waterfall_codes);

    RfiDeviceOutput execute(std::span<const uint8_t> host,
                            SizeType stride,
                            SizeType nsamps,
                            SizeType block,
                            dmt::Stream stream);

    dmt::DeviceSpan<float> input_float_buffer(SizeType block);

    RfiDeviceOutput
    execute_device(SizeType nsamps, SizeType block, dmt::Stream stream);

    dmt::DeviceSpan<const float> normalize_to_fdmt(SizeType nchans,
                                                   SizeType nsamps,
                                                   SizeType valid,
                                                   bool flip,
                                                   dmt::Stream stream);

    dmt::DeviceSpan<const uint8_t>
    codes_to_fdmt(SizeType nchans,
                  SizeType nsamps,
                  SizeType valid,
                  bool flip,
                  dmt::Stream stream,
                  prepare::rfi::RfiReport& report);

    [[nodiscard]] SizeType memory_usage() const noexcept;
    [[nodiscard]] SizeType host_memory_usage() const noexcept;

private:
    template <typename T>
    void copy_d2h(std::vector<T>& host, const T* dev, int n, cudaStream_t q) {
        host.resize(static_cast<std::size_t>(n));
        if (n <= 0) {
            return;
        }
        FROST_CUDA_CHECK(cudaMemcpyAsync(
            host.data(), dev, sizeof(T) * static_cast<std::size_t>(n),
            cudaMemcpyDeviceToHost, q));
    }

    void upload_mask(cudaStream_t q);

    RfiDeviceOutput
    execute_loaded(cudaStream_t q, int nsamps, int block, int nchans, int row);

    // One full clean, run in four phases: measurement
    // (device_rfi_measure_cuda.cu), flag combination and apply
    // (device_rfi_cuda.cu), matching docs/rfi.md.
    template <DataType D>
    void clean(cudaStream_t q,
               int nsamps,
               int block,
               int nchans,
               int row,
               prepare::rfi::RfiReport& report);

    // device_rfi_measure_cuda.cu: fills m_loc/m_scale/m_inv/m_unmeasured
    // and sets report.t_bandpass.
    template <DataType D>
    void measure_bandpass(cudaStream_t q,
                          int nsamps,
                          int nchans,
                          int row,
                          prepare::rfi::RfiReport& report);

    // device_rfi_measure_cuda.cu: per-window channel moments on device,
    // downloaded for the shared host decision (moments, IQRM, mask
    // growth), which clears m_mask_host; sets report.t_moments.
    template <DataType D>
    void channel_stats(cudaStream_t q,
                       int nsamps,
                       int nchans,
                       int row,
                       prepare::rfi::RfiReport& report);

    // device_rfi_measure_cuda.cu: throws, as the host does, on a
    // non-finite float32 sample among the first `nsamps` rows.
    template <DataType D>
    void validate_samples(cudaStream_t q, int nsamps, int nchans, int row);

    // device_rfi_measure_cuda.cu: per-sample series (zero-DM detector,
    // kept band mean, spread, Kadane-spectrum spans) on device; downloads
    // what build_flags needs, sets report.t_scan, and returns the number of
    // unmasked channels (0 skips the per-sample kernels, as on the host).
    template <DataType D>
    SizeType scan(cudaStream_t q,
                  int nsamps,
                  int nchans,
                  int row,
                  prepare::rfi::RfiReport& report);

    // device_rfi_measure_cuda.cu: per-chunk, per-channel zdot sums and
    // Kadane-channel states (the host's chunk partition), downloaded for
    // build_flags.
    template <DataType D>
    void chunk_sums(cudaStream_t q, int nsamps, int nchans, int row);

    // device_rfi_cuda.cu: host decisions from the downloaded reductions
    // (dead channels, broad-band, dropouts, whole-band Kadane rows, zdot
    // fit, Kadane-channel segments), with the same code as RFICleaner;
    // uploads the zdot coefficients and segments.
    void build_flags(cudaStream_t q,
                     int nsamps,
                     int nchans,
                     SizeType static_good,
                     std::vector<uint8_t>& time_flags,
                     prepare::rfi::RfiReport& report);

    // device_rfi_apply_cuda.cu: writes the cleaned block, in input units,
    // into m_normalized (FDMT order, `block` samples per channel, zero for
    // masked channels and padding), as RFICleaner's normalized path does
    // on float samples; the raw bytes are not modified.
    template <DataType D>
    void apply(cudaStream_t q,
               int nsamps,
               int block,
               int nchans,
               int row,
               const std::vector<uint8_t>& time_flags,
               prepare::rfi::RfiReport& report);

    // device_rfi_apply_cuda.cu: launches the write-back kernels for
    // m_apply's ranges (set by the caller), on dtype D.
    template <DataType D> void apply_range(cudaStream_t q);
    // device_rfi_apply_cuda.cu: downloads the write-back counters into
    // `report` and adds the time since `start` to report.t_apply.
    void finish_apply(cudaStream_t q,
                      Clock::time_point start,
                      prepare::rfi::RfiReport& report);
    // device_rfi_apply_cuda.cu: the chunked 8-bit clean (m_chunk.chunk > 0).
    dmt::DeviceSpan<const uint8_t>
    chunked_codes(cudaStream_t q,
                  int nchans,
                  int block,
                  int valid,
                  bool flip,
                  prepare::rfi::RfiReport& report);

    // device_rfi_apply_cuda.cu: `--rfi-zero-dm poly` on `x` (FDMT order,
    // `capacity` samples per channel, column 0 at sample `t0`) for samples
    // [t_lo, t_hi), as RFICleaner::Impl::remove_polynomial does on the
    // host. prepare_polynomial() uploads the gulp's basis once.
    int prepare_polynomial(cudaStream_t q, int nchans, bool flip);
    // device_rfi_apply_cuda.cu: a block too short to clean, calibrated
    // from the raw samples into `dest` (`capacity` samples per channel).
    void normalize_short(cudaStream_t q,
                         float* dest,
                         int capacity,
                         int nchans,
                         int valid,
                         bool flip);
    void remove_polynomial(cudaStream_t q,
                           float* x,
                           int nchans,
                           int capacity,
                           int t0,
                           int t_lo,
                           int t_hi,
                           int nterms);
    void remove_polynomial(
        cudaStream_t q, int nchans, int capacity, int valid, bool flip);

    // device_rfi_apply_cuda.cu: mean and std of the cleaned, transformed
    // waterfall per window and channel (m_out_loc/m_out_scale), as the host
    // re-measures after a zero-DM or equalise transform.
    void measure_output(
        cudaStream_t q, int nchans, int capacity, int valid, bool flip);

    // The calibration window of `nsamps` samples and how many there are. A
    // window longer than the block is the block, and always fits in an int.
    [[nodiscard]] int window_len(int nsamps) const {
        return static_cast<int>(
            std::min(m_window_len, static_cast<SizeType>(std::max(nsamps, 1))));
    }
    [[nodiscard]] int window_count(int nsamps) const {
        return std::max(nsamps / window_len(nsamps), 1);
    }

    void build_static_mask();

    int m_device_id = 0;
    prepare::rfi::RfiConfig m_cfg;
    prepare::rfi::BlockLayout m_layout;
    SizeType m_window_len    = 0;
    SizeType m_smooth_radius = 0;
    SizeType m_time_radius   = 0;
    SizeType m_chan_radius   = 0;
    SizeType m_row_bytes     = 0;
    bool m_narrow            = false;
    bool m_transform         = false; // subtract, zdot or equalise
    bool m_rezero            = false; // subtract or zdot
    float m_eq_loc           = 0.0F;
    float m_eq_scale         = 1.0F;
    float m_clip             = 0.0F;
    uint64_t m_block_index   = 0;
    bool m_have_block        = false;
    // --waterfall-nbits 8: codes_to_fdmt() is the only output; with a
    // non-zero chunk, execute() leaves the write-back to it (m_apply).
    bool m_codes = false;
    CodesChunk m_chunk;
    bool m_apply_pending = false;
    ApplyParams m_apply{};
    std::vector<int> m_flagged_host;        // m_apply's flagged rows, ascending
    bool m_cleaned                 = false; // m_normalized holds this block
    SizeType m_block               = 0;
    SizeType m_nsamps              = 0;
    SizeType m_calibration_windows = 0;
    std::vector<uint8_t> m_static;
    std::vector<uint8_t> m_mask_host;

    // Host copies of the scan phase's device outputs, consumed by
    // build_flags() immediately afterwards (not retained across blocks).
    std::vector<float> m_sdet_host;
    std::vector<float> m_cmin_host;
    std::vector<float> m_cmax_host;
    std::vector<int> m_unmeasured_host;
    std::vector<prepare::rfi::detail::MomentSums> m_moments_host;
    std::vector<float> m_scale_host;
    std::vector<float> m_rowstd_host;
    std::vector<uint8_t> m_kspec_whole_host;
    std::vector<prepare::rfi::detail::ZdotSums> m_zdot_sums_host;
    std::vector<prepare::rfi::kernels::KadaneState> m_kchan_pos_host;
    std::vector<prepare::rfi::kernels::KadaneState> m_kchan_neg_host;
    std::vector<float> m_clip_mean_host;
    std::vector<float> m_clip_inv_host;

    mutable gpu::DeviceVector<uint8_t> m_bytes;
    gpu::DeviceVector<float> m_normalized;
    // 8-bit codes of m_normalized (--waterfall-nbits 8).
    gpu::DeviceVector<uint8_t> m_codes_out;
    // Chunk scratch of the chunked 8-bit clean.
    gpu::DeviceVector<float> m_scratch;
    gpu::DeviceVector<float> m_samples;
    gpu::DeviceVector<float> m_work;
    gpu::DeviceVector<float> m_work2;
    gpu::DeviceVector<float> m_loc;
    gpu::DeviceVector<float> m_scale;
    gpu::DeviceVector<float> m_inv;
    gpu::DeviceVector<int> m_unmeasured;
    gpu::DeviceVector<float> m_sdet;
    gpu::DeviceVector<float> m_cmin;
    gpu::DeviceVector<float> m_cmax;
    gpu::DeviceVector<uint8_t> m_mask;
    gpu::DeviceVector<uint8_t> m_time_flags;
    gpu::DeviceVector<int> m_counters;
    gpu::DeviceVector<int> m_flagged;
    gpu::DeviceVector<prepare::rfi::detail::MomentSums> m_moments;
    gpu::DeviceVector<float> m_poly_basis;
    gpu::DeviceVector<double> m_poly_coef;
    // Per sample: kept band mean, spread, Kadane-spectrum spans.
    gpu::DeviceVector<double> m_skeep;
    gpu::DeviceVector<float> m_rowstd;
    gpu::DeviceVector<prepare::rfi::detail::Span> m_kspec_pos;
    gpu::DeviceVector<prepare::rfi::detail::Span> m_kspec_neg;
    gpu::DeviceVector<uint8_t> m_kspec_whole;
    gpu::DeviceVector<int> m_good_prefix;
    // Per chunk and channel, and their per-channel results.
    gpu::DeviceVector<prepare::rfi::detail::ZdotSums> m_zdot_sums;
    gpu::DeviceVector<prepare::rfi::kernels::KadaneState> m_kchan_pos;
    gpu::DeviceVector<prepare::rfi::kernels::KadaneState> m_kchan_neg;
    gpu::DeviceVector<float> m_zdot_a; // kept across blocks for short tails
    gpu::DeviceVector<float> m_zdot_b;
    gpu::DeviceVector<prepare::rfi::detail::Segment> m_seg_pos;
    gpu::DeviceVector<prepare::rfi::detail::Segment> m_seg_neg;
    // Per window and channel: clipped moments (Kadane channel) and the
    // output calibration after a transform (kept for short tails).
    gpu::DeviceVector<float> m_clip_mean;
    gpu::DeviceVector<float> m_clip_inv;
    gpu::DeviceVector<float> m_out_loc;
    gpu::DeviceVector<float> m_out_scale;
    gpu::DeviceVector<unsigned long long> m_first_bad;
};

#define FROST_RFI_EXTERN_MEASURE_BANDPASS(d)                                   \
    extern template void DeviceRfi::Impl::measure_bandpass<d>(                 \
        cudaStream_t, int, int, int, prepare::rfi::RfiReport&);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_EXTERN_MEASURE_BANDPASS)
#undef FROST_RFI_EXTERN_MEASURE_BANDPASS

#define FROST_RFI_EXTERN_CHANNEL_STATS(d)                                      \
    extern template void DeviceRfi::Impl::channel_stats<d>(                    \
        cudaStream_t, int, int, int, prepare::rfi::RfiReport&);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_EXTERN_CHANNEL_STATS)
#undef FROST_RFI_EXTERN_CHANNEL_STATS

#define FROST_RFI_EXTERN_SCAN(d)                                               \
    extern template SizeType DeviceRfi::Impl::scan<d>(                         \
        cudaStream_t, int, int, int, prepare::rfi::RfiReport&);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_EXTERN_SCAN)
#undef FROST_RFI_EXTERN_SCAN

#define FROST_RFI_EXTERN_SCAN_EXTRA(d)                                         \
    extern template void DeviceRfi::Impl::validate_samples<d>(cudaStream_t,    \
                                                              int, int, int);  \
    extern template void DeviceRfi::Impl::chunk_sums<d>(cudaStream_t, int,     \
                                                        int, int);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_EXTERN_SCAN_EXTRA)
#undef FROST_RFI_EXTERN_SCAN_EXTRA

#define FROST_RFI_EXTERN_APPLY(d)                                              \
    extern template void DeviceRfi::Impl::apply<d>(                            \
        cudaStream_t, int, int, int, int, const std::vector<uint8_t>&,         \
        prepare::rfi::RfiReport&);
FROST_RFI_FOR_EACH_DEVICE_CODEC(FROST_RFI_EXTERN_APPLY)
#undef FROST_RFI_EXTERN_APPLY

} // namespace frost::pipeline::device
