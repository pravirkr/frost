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
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FROST_WATERFALL_CODES_HD __host__ __device__
#else
#define FROST_WATERFALL_CODES_HD
#endif

namespace frost::prepare::rfi::detail {

/** 1 / `scale`, or 0 when either is not a normal float: fast-math flushes
 * subnormals on some backends only, and a flushed scale divides by zero. */
FROST_WATERFALL_CODES_HD inline float inverse_scale(float scale) {
    const float inv = scale >= FLT_MIN ? 1.0F / scale : 0.0F;
    return inv >= FLT_MIN ? inv : 0.0F;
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
FROST_WATERFALL_CODES_HD constexpr float
noise_sigma(float per_sigma = kPerSigma) {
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
FROST_WATERFALL_CODES_HD inline uint8_t quantise(float z,
                                                 float per_sigma = kPerSigma) {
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

/** A run [start, end] of a sequence and its sum; empty when end < start. */
struct Run {
    double sum      = 0.0;
    IndexType start = 0;
    IndexType end   = -1;

    IndexType length() const { return end - start + 1; }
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

    void append(IndexType i, double u) {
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
 * are `nwin * nchans`, window-major; `partly_unmeasured[c]` is 1 when some
 * window of `c` had no rms. Clears `mask[c]` for every flagged channel and
 * fills `chans_moments`, `chans_iqrm` and `chans_grown` in `report`.
 */
void flag_channels_from_moments(const RfiConfig& cfg,
                                SizeType nchans,
                                SizeType nwin,
                                std::span<const MomentSums> moments,
                                std::span<const float> scale,
                                std::span<const uint8_t> partly_unmeasured,
                                std::span<uint8_t> mask,
                                RfiReport& report);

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
