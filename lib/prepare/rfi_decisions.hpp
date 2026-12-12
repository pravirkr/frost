#pragma once

// RFI decisions shared by RFICleaner and DeviceRfi. Each backend scans the
// samples and produces the same reductions (per-chunk zdot sums and Kadane
// states, per-sample spreads); these host-compiled functions turn them
// into time flags, zdot coefficients and Kadane segments, so both cleaners
// decide from identical code. The structs are plain data that device code
// fills and copies back.

#include <algorithm>
#include <cstdint>
#include <span>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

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
            prefix = {0.0, i, i - 1};
            suffix = {0.0, i, i - 1};
            best   = suffix;
        }
        last = i;
        total += u;
        if (total > prefix.sum) {
            prefix = {total, first, i};
        }
        if (suffix.sum + u > 0.0) {
            if (suffix.length() <= 0) {
                suffix.start = i;
            }
            suffix.sum += u;
            suffix.end = i;
        } else {
            suffix = {0.0, i + 1, i};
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
        return lo >= 0 && static_cast<int32_t>(c) >= lo &&
               static_cast<int32_t>(c) <= hi;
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

// Host-compiled validation shared by CPU and device orchestration. Device
// fast-math flags must not erase checks on observing metadata.
void validate_layout(const BlockLayout& layout, float baseline_length);

// Inspect packed IEEE float32 representations before decoding or arithmetic.
void validate_float_samples(std::span<const uint8_t> bytes, SizeType nchans);

} // namespace frost::prepare::rfi::detail
