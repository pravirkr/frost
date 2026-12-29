#pragma once

// Shared RFI representations and host-compiled decisions used by both
// RFICleaner (CPU) and DeviceRfi (CUDA/HIP). Each backend scans samples and
// produces identical reductions (per-window moment sums, per-chunk zdot sums
// and Kadane states, per-sample spreads); the host-compiled functions here
// turn them into channel/time flags, zdot coefficients, Kadane segments, and
// the polynomial zero-DM basis so both backends decide identically.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

// For what the host and the device kernels both run.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FROST_HD __host__ __device__
#else
#define FROST_HD
#endif

namespace frost::prepare::rfi::detail {

/** 1 / `scale`, or 0 when either is not a normal float: fast-math flushes
 * subnormals on some backends only, and a flushed scale divides by zero. */
FROST_HD inline float inverse_scale(float scale) {
    const float inv = scale >= FLT_MIN ? 1.0F / scale : 0.0F;
    return inv >= FLT_MIN ? inv : 0.0F;
}

/** In a channel's count of windows without a scale: the noise of a window is
 * so large (above about 8.5e37) that it has no normal inverse. The channel is
 * masked, as its samples would reach the search uncalibrated. */
constexpr int kTooNoisy = -1;

/** `count` of such windows after one more, whose measured scale (0 when it
 * has none) has no usable inverse. */
FROST_HD inline int count_unmeasured(int count, float scale) {
    return count == kTooNoisy || scale > 1.0F ? kTooNoisy : count + 1;
}

} // namespace frost::prepare::rfi::detail

namespace frost::prepare::codes {

// 8-bit search input (`--waterfall-nbits 8`, docs/decisions.md "Noise model
// and masks"): the calibrated, unit-noise waterfall is handed to FDMTBoxcar
// as codes `kMean + kPerSigma * z`, rounded and clipped to [0, 255]. Masked
// channels and padding sit at kMean, the code dmt also gives channels a
// per-call mask kills. Shared by the host pipeline and the device kernels.

/** dmt's `input_mean`: a whole number, as per-call masks on packed input
 * require. */
inline constexpr float kMean = 128.0F;

/** Codes per noise sigma. A power of two, so `kPerSigma * z` is exact and
 * contraction cannot change the rounding; 8 keeps -16 to +15.9 sigma per
 * cell at a rounding noise of 1/12 code^2, 0.13% of the noise variance. */
inline constexpr float kPerSigma = 8.0F;

/** rms of the codes of unit-variance input: `sqrt(kPerSigma^2 + 1/12)`. */
FROST_HD constexpr float noise_sigma(float per_sigma = kPerSigma) {
    // Newton's method on per_sigma^2 + 1/12 from per_sigma (converges to float
    // precision in three steps).
    const double v =
        (static_cast<double>(per_sigma) * per_sigma) + (1.0 / 12.0);
    double r = per_sigma > 0.0F ? per_sigma : 1.0;
    for (int i = 0; i < 8; ++i) {
        r = 0.5 * (r + (v / r));
    }
    return static_cast<float>(r);
}

/** The code of noise-unit value `z`. */
FROST_HD inline uint8_t quantise(float z, float per_sigma = kPerSigma) {
    const float y = kMean + (per_sigma * z);
    const float c = y < 0.0F ? 0.0F : (y > 255.0F ? 255.0F : y);
    return static_cast<uint8_t>(floorf(c + 0.5F));
}

} // namespace frost::prepare::codes

namespace frost::prepare::detail {

/** Largest power of five not exceeding count; zero has no such power. */
constexpr SizeType largest_power_of_five_leq(SizeType count) noexcept {
    if (count == 0) {
        return 0;
    }
    SizeType power = 1;
    while (power <= count / 5) {
        power *= 5;
    }
    return power;
}

} // namespace frost::prepare::detail

namespace frost::prepare::rfi::kernels {

// std::min and std::max of two values, which device code may not call.
template <typename T>
    requires std::is_arithmetic_v<T>
FROST_HD constexpr T ord_min(T a, T b) noexcept {
    return b < a ? b : a;
}
template <typename T>
    requires std::is_arithmetic_v<T>
FROST_HD constexpr T ord_max(T a, T b) noexcept {
    return a < b ? b : a;
}

template <typename T>
    requires std::is_arithmetic_v<T>
FROST_HD constexpr T median3(T a, T b, T c) noexcept {
    return a < b ? (b < c ? b : (a < c ? c : a))
                 : (a < c ? a : (b < c ? c : b));
}

template <typename T>
    requires std::is_arithmetic_v<T>

FROST_HD constexpr T median5(T a, T b, T c, T d, T e) noexcept {
    const T f = ord_max(ord_min(a, b), ord_min(c, d));
    const T g = ord_min(ord_max(a, b), ord_max(c, d));
    return median3(e, f, g);
}

FROST_HD constexpr uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

FROST_HD constexpr uint64_t
hash(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e) {
    return splitmix64(
        splitmix64(splitmix64(splitmix64(splitmix64(a) ^ b) ^ c) ^ d) ^ e);
}

/** Uniform integer in [lo, hi]. */
template <std::integral T>
FROST_HD constexpr T uniform_index(uint64_t h, T lo, T hi) {
    return lo + static_cast<T>(h % static_cast<uint64_t>(hi - lo + 1));
}

/** Uniform double in (0, 1). */
FROST_HD constexpr double uniform_open(uint64_t h) {
    return (static_cast<double>(h >> 11U) + 0.5) * 0x1.0p-53;
}

/** Standard normal deviate (Box-Muller). */
FROST_HD inline float normal(uint64_t h) {
    constexpr double kTwoPi = 6.283185307179586;
    const double u1         = uniform_open(h);
    const double u2         = uniform_open(splitmix64(h));
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(kTwoPi * u2));
}

} // namespace frost::prepare::rfi::kernels

namespace frost::prepare::codes {

/** Dithered 8-bit code of noise-unit value `z` for the online cutout ring.
 * Adds zero-mean uniform RPDF dither in [-0.5, 0.5) code units keyed on
 * `(chan, sample)` via `floor(raw + u)` (where `u` is in [0, 1)), so
 * quantisation error is strictly unbiased (`E[Q] = raw`) and uncorrelated
 * across channels and time, averaging down under summing rather than
 * accumulating coherently. Bit-identical on CPU and GPU. */
FROST_HD inline uint8_t quantise_dithered(float z,
                                          uint64_t chan,
                                          uint64_t sample,
                                          float per_sigma = kPerSigma) {
    const float raw = kMean + (per_sigma * z);
    if (raw <= 0.0F) {
        return 0;
    }
    if (raw >= 255.0F) {
        return 255;
    }
    const uint64_t h = rfi::kernels::splitmix64(
        rfi::kernels::splitmix64(chan ^ 0x517CC1B727220A95ULL) ^ sample);
    const float u = static_cast<float>(h >> 40U) * 0x1.0p-24F;
    const float c = raw + u;
    return c >= 255.0F ? static_cast<uint8_t>(255)
                       : static_cast<uint8_t>(floorf(c));
}

} // namespace frost::prepare::codes

namespace frost::prepare::rfi::kernels {

/** A run [start, end] of a sequence and its sum; empty when end < start. */
struct Run {
    double sum      = 0.0;
    IndexType start = 0;
    IndexType end   = -1;

    FROST_HD IndexType length() const { return end - start + 1; }
};

/**
 * Maximum-sum contiguous run (Kadane) over a sequence indexed by
 * increasing, not necessarily consecutive, positions. Built by appending
 * elements in order; states of adjacent pieces `combine` associatively,
 * so a long sequence can be split into chunks scanned independently.
 * Empty runs (sum 0) are allowed, so only positive runs are reported.
 */
struct KadaneState {
    double total    = 0.0;
    IndexType first = 0;
    IndexType last  = -1;
    bool empty      = true;
    Run prefix; // best run starting at `first`
    Run suffix; // best run ending at `last`
    Run best;

    FROST_HD void append(IndexType i, double u) {
        if (empty) {
            empty  = false;
            first  = i;
            prefix = {.sum = 0.0, .start = i, .end = i - 1};
            suffix = {.sum = 0.0, .start = i, .end = i - 1};
            best   = suffix;
        }
        last = i;
        total += u;
        if (total > prefix.sum) {
            prefix = {.sum = total, .start = first, .end = i};
        }
        if (suffix.sum + u > 0.0) {
            if (suffix.length() <= 0) {
                suffix.start = i;
            }
            suffix.sum += u;
            suffix.end = i;
        } else {
            suffix = {.sum = 0.0, .start = i + 1, .end = i};
        }
        if (suffix.sum > best.sum) {
            best = suffix;
        }
    }

    /** State of the concatenation `a` then `b`. */
    static KadaneState combine(const KadaneState& a, const KadaneState& b) {
        if (a.empty) {
            return b;
        }
        if (b.empty) {
            return a;
        }
        KadaneState r;
        r.empty  = false;
        r.first  = a.first;
        r.last   = b.last;
        r.total  = a.total + b.total;
        r.prefix = a.prefix;
        if (a.total + b.prefix.sum > r.prefix.sum) {
            r.prefix = {a.total + b.prefix.sum, a.first, b.prefix.end};
        }
        const IndexType join = a.suffix.length() > 0 ? a.suffix.start : b.first;
        r.suffix             = b.suffix;
        if (b.total + a.suffix.sum > r.suffix.sum) {
            r.suffix = {b.total + a.suffix.sum, join, b.last};
        }
        r.best = a.best;
        if (b.best.sum > r.best.sum) {
            r.best = b.best;
        }
        const double cross = a.suffix.sum + b.prefix.sum;
        if (cross > r.best.sum) {
            r.best = {cross, join, b.prefix.end};
        }
        return r;
    }
};

} // namespace frost::prepare::rfi::kernels

namespace frost::prepare::rfi::detail {

constexpr SizeType kMaxBandpassRows = 3125; // 5^5
constexpr SizeType kMinWindow       = 5;    // bandpass minimum
// Below this many spectra a per-channel median and MAD are too noisy to flag
// anything: a channel that happens to be constant across a short tail would be
// declared dead and killed for that gulp.
constexpr SizeType kMinBlockSamps = 64;
constexpr int kMaxDraws           = 10; // neighbour-fill resample attempts
constexpr float kMadToStd = 1.4826F;    // MAD -> Gaussian-equivalent std dev

inline SizeType count_zeros(std::span<const uint8_t> v) {
    return static_cast<SizeType>(std::count(v.begin(), v.end(), uint8_t{0}));
}

// Random-stream tags, so draws for different purposes never collide.
enum class Stream : uint8_t {
    kCell   = 1,
    kTime   = 2,
    kNoise  = 3,
    kMasked = 4,
};

/** Random bits of draw `attempt` for sample `t` of channel `c`. */
FROST_HD constexpr uint64_t cell_draw(uint64_t seed,
                                      uint64_t block_index,
                                      Stream stream,
                                      uint64_t t,
                                      uint64_t c,
                                      int attempt) {
    return kernels::hash(seed, block_index,
                         (static_cast<uint64_t>(stream) << 56U) ^ t, c,
                         static_cast<uint64_t>(attempt));
}

// The remedian median/MAD seed is refined by sigma clipping: on integer
// data with an rms of a few counts the MAD is itself quantised and can be
// ~30% off, which would turn a 5-sigma threshold into ~3.7 sigma. Returns
// false for a channel with no variance at all. When the clipped samples are
// all equal (a channel railed at one code but for rare excursions), the
// last estimate with spread is kept: their centred sum of squares is only
// rounding residue, and a scale of ~1e-16 would blow any sample that is
// later copied into the window up to ~1e16.
constexpr double kClipSigma   = 4.5;
constexpr int kClipIterations = 2;

template <std::integral Index>
FROST_HD inline bool refine_bandpass(const float* v,
                                     Index m,
                                     std::type_identity_t<Index> stride,
                                     float& loc,
                                     float& scale) {
    float lo = v[0];
    float hi = v[0];
    for (Index i = 1; i < m; ++i) {
        const float x = v[i * stride];
        lo            = kernels::ord_min(lo, x);
        hi            = kernels::ord_max(hi, x);
    }
    if (!(hi > lo)) {
        loc   = lo;
        scale = 0.0F;
        return false;
    }
    double centre = loc;
    double s      = scale;
    if (!(s > 0.0)) {
        double mean = 0.0;
        for (Index i = 0; i < m; ++i) {
            mean += v[i * stride];
        }
        mean /= static_cast<double>(m);
        double ss = 0.0;
        for (Index i = 0; i < m; ++i) {
            const double d = v[i * stride] - mean;
            ss += d * d;
        }
        s = std::sqrt(ss / static_cast<double>(m));
    }
    for (int it = 0; it < kClipIterations; ++it) {
        const double cut = kClipSigma * s;
        double count     = 0.0;
        double sum       = 0.0;
        float kept_lo    = 0.0F;
        float kept_hi    = 0.0F;
        for (Index i = 0; i < m; ++i) {
            const float x  = v[i * stride];
            const double d = x - centre;
            if (std::fabs(d) <= cut) {
                kept_lo = count == 0.0 ? x : kernels::ord_min(kept_lo, x);
                kept_hi = count == 0.0 ? x : kernels::ord_max(kept_hi, x);
                count += 1.0;
                sum += d;
            }
        }
        if (count < 2.0 || !(kept_hi > kept_lo)) {
            break;
        }
        const double shift = sum / count;
        double ss          = 0.0;
        for (Index i = 0; i < m; ++i) {
            const double d = v[i * stride] - centre;
            if (std::fabs(d) <= cut) {
                const double e = d - shift;
                ss += e * e;
            }
        }
        const double clipped = std::sqrt(ss / count);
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

/** Whether a zero-DM mode rewrites the cleaned samples, which are then
 * measured again; kPoly works on the normalized output instead. */
constexpr bool transforms_samples(ZeroDMMode mode) {
    return mode == ZeroDMMode::kSubtract || mode == ZeroDMMode::kZdot;
}

/** Smoothing radius of the broad-band detector: half a calibration window. */
inline SizeType smooth_radius(float baseline_length, double tsamp) {
    const double window = static_cast<double>(baseline_length) / tsamp;
    return std::max<SizeType>(static_cast<SizeType>(window / 2), 1);
}

/** How far a flagged spectrum's replacement may come from. */
inline SizeType time_fill_radius(float baseline_length, double tsamp) {
    return std::max<SizeType>(smooth_radius(baseline_length, tsamp) / 4, 1);
}

/** What a cleaner derives from its configuration and layout. */
struct CleanerGeometry {
    SizeType row_bytes        = 0;
    SizeType window_len       = 0; // calibration window
    SizeType smooth_radius    = 0;
    SizeType time_fill_radius = 0;
    SizeType chan_fill_radius = 0;
    bool narrow               = false; // narrow-band cells are replaced
    bool transform            = false; // transforms_samples(zero_dm)
};

CleanerGeometry plan_cleaner(const RfiConfig& cfg,
                             const BlockLayout& layout,
                             float baseline_length);

/** Mask from the configured channel and frequency zaps alone. */
std::vector<uint8_t> static_mask(const RfiConfig& cfg,
                                 const BlockLayout& layout);

/** Sums of z = (x - loc) / scale over one window of one channel. */
struct MomentSums {
    double n   = 0.0;
    double s1  = 0.0;
    double s2  = 0.0;
    double s3  = 0.0;
    double s4  = 0.0;
    double lag = 0.0; // sum of z_t * z_{t-1}
    double nc  = 0.0; // clipped (|z| <= clip) sums
    double c1  = 0.0;
    double c2  = 0.0;
};

/**
 * Masks channels flagged by the enabled moment tests, IQRM and mask growth
 * (docs/rfi.md "Moments", "IQRM", "Mask growth"). `moments` and `scale`
 * are `nwin * nchans`, window-major; `unmeasured[c]` counts the
 * windows of `c` with no rms (or is `kTooNoisy`). Clears `mask[c]` for every
 * flagged channel and fills `chans_moments`, `chans_iqrm` and `chans_grown` in
 * `report`.
 */
void flag_channels_from_moments(const RfiConfig& cfg,
                                SizeType nchans,
                                SizeType nwin,
                                std::span<const MomentSums> moments,
                                std::span<const float> scale,
                                std::span<const int> unmeasured,
                                std::span<uint8_t> mask,
                                RfiReport& report);

/** Mean and inverse std of the clipped samples of each window and channel,
 * 0 where there are too few or they do not vary. */
void clipped_moments(std::span<const MomentSums> moments,
                     std::vector<float>& mean,
                     std::vector<float>& inv_std);

/**
 * Basis of `--rfi-zero-dm poly`: Legendre polynomials of the channel
 * position up to `degree`, orthonormalised over the `active` channels
 * (modified Gram-Schmidt, twice). Channels are in FDMT order (low
 * frequency first). Returns `nterms * active.size()` values, term-major;
 * terms that vanish over the active channels are dropped.
 */
std::vector<float> poly_zero_dm_basis(std::span<const uint8_t> active,
                                      SizeType degree);

// The row scan is split into a fixed number of chunks that depends only
// on nsamps, so per-chunk partial sums combine identically whatever the
// thread count or backend.
constexpr SizeType kMaxChunks    = 64;
constexpr SizeType kMinChunkRows = 1024;

inline SizeType chunk_count(SizeType nsamps) {
    const SizeType by_rows = (nsamps + kMinChunkRows - 1) / kMinChunkRows;
    return std::clamp<SizeType>(by_rows, 1, kMaxChunks);
}

/** Rows of chunk `k` of `nsamps`: [k * chunk, min((k + 1) * chunk, n)). */
inline SizeType chunk_rows(SizeType nsamps) {
    const SizeType nchunks = chunk_count(nsamps);
    return (nsamps + nchunks - 1) / nchunks;
}

/** zdot regression sums of z_c against the band mean s, per chunk. */
struct ZdotSums {
    double n   = 0.0;
    double sz  = 0.0;
    double ss  = 0.0;
    double sss = 0.0;
    double szs = 0.0;
};

/** A channel range [lo, hi]; empty when lo < 0. */
struct Span {
    int32_t lo = -1;
    int32_t hi = -1;

    bool contains(SizeType c) const {
        return lo >= 0 && std::cmp_greater_equal(c, lo) &&
               std::cmp_less_equal(c, hi);
    }
};

/** When a spectrum's Kadane run counts, in channels and noise units. */
struct SpanLimits {
    double threshold   = 0.0;
    double min_chans   = 0.0;
    double whole_chans = 0.0; // longer runs flag the whole spectrum
};

SpanLimits
span_limits(const KadaneSpectrumConfig& cfg, double df, SizeType nchans);

/** Writes the run to `out` when it is significant and wide enough, and
 * returns whether it covers the whole band. `good_prefix[c]` counts the
 * unmasked channels before `c`. */
template <std::integral Count>
FROST_HD inline bool accept_span(const kernels::Run& run,
                                 const Count* good_prefix,
                                 const SpanLimits& limits,
                                 Span& out) {
    if (run.length() <= 0) {
        return false;
    }
    const Count count = good_prefix[run.end + 1] - good_prefix[run.start];
    const auto nspan  = static_cast<double>(run.length());
    const double snr  = run.sum / std::sqrt(static_cast<double>(count));
    if (snr > limits.threshold && nspan >= limits.min_chans) {
        out = {static_cast<int32_t>(run.start), static_cast<int32_t>(run.end)};
        return nspan > limits.whole_chans;
    }
    return false;
}

/** Flags the samples whose Kadane run covers the band; returns how many it
 * newly flagged in `time_flags`. */
SizeType whole_band_time_flags(std::span<const uint8_t> whole_band,
                               std::span<uint8_t> time_flags);

/** A time range [start, end]; empty when end < start. */
struct Segment {
    IndexType start = 0;
    IndexType end   = -1;

    bool contains(SizeType t) const {
        const auto i = static_cast<IndexType>(t);
        return i >= start && i <= end;
    }
};

/**
 * zdot coefficients per channel from `nchunks * n` chunk sums (chunk-
 * major), combined in chunk order: z_c ~ a_c * s + b_c.
 */
void fit_zdot(std::span<const ZdotSums> sums,
              SizeType nchunks,
              SizeType n,
              std::span<float> a,
              std::span<float> b);

/** Zeroes `killmask` (one entry per channel, 1 = keep) over each range; a
 * range may run past the last channel. */
void apply_manual_killmask(std::span<uint8_t> killmask,
                           std::span<const ChannelRange> channel_zaps);

/**
 * Flags samples of the zero-DM `series` that exceed `threshold` times its
 * robust rms, after removing a baseline smoothed over `smooth_radius`, in any
 * boxcar of up to `boxcar_max` samples. Returns how many it newly flagged.
 */
SizeType broadband_time_flags(std::vector<float> series,
                              SizeType smooth_radius,
                              float threshold,
                              SizeType boxcar_max,
                              std::span<uint8_t> flags);

/**
 * Flags samples whose spread across channels is below `min_std_fraction`
 * of the median spread, with one neighbour on each side. Returns how many
 * samples it newly flagged in `time_flags`.
 */
SizeType dropout_time_flags(std::span<const float> row_std,
                            float min_std_fraction,
                            std::span<uint8_t> time_flags);

/**
 * Kadane-channel segments: per active channel, the chunk states
 * (`nchunks * n`, chunk-major) combined in order, and the best positive
 * and negative runs kept when long and significant enough.
 */
void kadane_channel_segments(const KadaneChannelConfig& cfg,
                             double tsamp,
                             SizeType nchunks,
                             SizeType n,
                             std::span<const kernels::KadaneState> pos,
                             std::span<const kernels::KadaneState> neg,
                             std::span<const uint8_t> mask,
                             std::span<Segment> seg_pos,
                             std::span<Segment> seg_neg);

// Every check on a cleaner's configuration and layout, for RFICleaner, its
// memory estimate and DeviceRfi. Host-compiled: device fast-math flags must
// not erase checks on observing metadata.
void validate_cleaner(const RfiConfig& cfg,
                      const BlockLayout& layout,
                      float baseline_length);

// Inspect packed IEEE float32 representations before decoding or arithmetic.
void validate_float_samples(std::span<const uint8_t> bytes, SizeType nchans);

} // namespace frost::prepare::rfi::detail

#undef FROST_HD
