#pragma once

// Private parts of the cutout engine (frost/output/cutout.hpp): geometry,
// the ring of recent data with its time pyramid, the backends and the HDF5
// writer. Included by host and device code; the small functions marked
// FROST_HD run on both, so the two backends read the same samples.
//
// Frames and units used throughout:
//   channels   ascending frequency, as FDMT's waterfall. The input's stored
//              order appears only in candidate records and the masks written
//              to the file.
//   samples    absolute sample edges from the start of the input: sample i
//              covers [i, i + 1).
//   frequency  1/f^2 in MHz^-2, where dispersion is linear.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <dmt/common/backend.hpp>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/output/cutout.hpp>
#include <frost/search/candidate.hpp>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FROST_HD __host__ __device__
#else
#define FROST_HD
#endif

namespace frost::output::cutout {

// ---------------------------------------------------------------------------
// IEEE binary16, on integers: rounds to nearest even and saturates at
// +-65504, so no conversion yields an infinity (docs/architecture.md,
// "Numerics"). The device uses its own instruction with the same results.

inline constexpr float kHalfMax = 65504.0F;

FROST_HD inline uint32_t float_bits(float x) noexcept {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}
FROST_HD inline float bits_float(uint32_t bits) noexcept {
    float x = 0.0F;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

FROST_HD inline uint16_t half_from_float(float x) noexcept {
    const uint32_t bits = float_bits(x);
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const uint32_t mag  = bits & 0x7FFFFFFFU;
    // Normal results: rebias, then round the 13 dropped bits to even.
    const uint32_t rebased = mag - 0x38000000U;
    const uint32_t normal =
        (rebased + 0x0FFFU + ((rebased >> 13U) & 1U)) >> 13U;
    // Subnormal results: shift the full significand, rounding to even. Any
    // valid shift does for the others, which do not use it.
    const uint32_t exponent = mag >> 23U;
    const uint32_t shift =
        exponent < 102U || exponent >= 113U ? 24U : 126U - exponent;
    const uint32_t full = (mag & 0x007FFFFFU) | 0x00800000U;
    const uint32_t kept = full >> shift;
    const uint32_t rest = full & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1U);
    const uint32_t up =
        (rest > half || (rest == half && (kept & 1U) != 0U)) ? 1U : 0U;
    const uint32_t tiny = mag < 0x33000000U ? 0U : kept + up;
    const uint32_t out =
        mag >= 0x477FF000U ? 0x7BFFU : (mag < 0x38800000U ? tiny : normal);
    return static_cast<uint16_t>(sign | out);
}

/** Finite halves only: the writer and the pyramid never store others. */
FROST_HD inline float float_from_half(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16U;
    const uint32_t mag  = static_cast<uint32_t>(h) & 0x7FFFU;
    // A subnormal half is its significand times 2^-24, exact in float.
    const uint32_t tiny   = float_bits(static_cast<float>(mag) * 0x1p-24F);
    const uint32_t normal = (mag << 13U) + 0x38000000U;
    return bits_float(sign | (mag < 0x0400U ? tiny : normal));
}

/** Unsigned integers in the order of the finite floats they come from. */
FROST_HD inline uint32_t ordered_key(float x) noexcept {
    const uint32_t bits = float_bits(x);
    return (bits & 0x80000000U) != 0U ? ~bits : (bits | 0x80000000U);
}
FROST_HD inline float from_ordered_key(uint32_t key) noexcept {
    return bits_float((key & 0x80000000U) != 0U ? key & 0x7FFFFFFFU : ~key);
}

// ---------------------------------------------------------------------------
// Geometry

/** Sub-bands, equally spaced in 1/f^2, that a DM-time plane sums. */
inline constexpr SizeType kSubbands = 256;
/** Half the zoomed DM axis, as the sweep across the band that it adds, in
 * time bins of the plane. */
inline constexpr SizeType kZoomSweep = 128;
/** The most padding, in time bins, before a DM-time plane takes a coarser
 * time bin. */
inline constexpr SizeType kMaxPadding = 1024;
/** The longest time bin, in samples: bins of a plane, counted in blocks of the
 * coarsest level, stay within 32 bits. */
inline constexpr uint32_t kMaxTimeFactor = uint32_t{1} << 28U;

/** Time pyramid: level p holds sums over 4^p samples. */
inline constexpr int kLevels = 6;
/** Samples in a block of the coarsest level; every level's blocks tile it. */
inline constexpr SizeType kSuperblock = 1024;
FROST_HD constexpr int64_t level_factor(int level) noexcept {
    return static_cast<int64_t>(uint64_t{1}
                                << (2U * static_cast<unsigned>(level)));
}

/** A plane cell without a single valid sample. */
inline constexpr float kNoData = -3.0e38F;

/** The observing band in ascending channel order. */
struct Axis {
    Axis(SizeType nchans, double fch1, double foff, double tsamp);

    [[nodiscard]] double edge(SizeType chan) const noexcept {
        return f_bottom + (static_cast<double>(chan) * df);
    }

    SizeType nchans;
    double f_bottom; // lower edge of channel 0, MHz
    double df;       // > 0
    double tsamp;
    bool descending;            // stored order, high frequency first
    std::vector<double> inv_f2; // at each channel's centre
};

/**
 * How a contiguous channel range is reduced to rows. DM-time sub-bands are
 * equally spaced in 1/f^2, so a DM offset smears every one of them equally; a
 * range of at most kSubbands channels keeps its channels. Frequency-time rows
 * are equally spaced in frequency; with fewer channels than rows, a row takes
 * the channels it overlaps, weighted by the overlap in units of 1/nfreq
 * channel.
 */
struct Band {
    SizeType chan_lo = 0;
    SizeType nchan   = 0;
    double inv_lo    = 0.0; // 1/f^2 of the lower edge (the larger one)
    double inv_hi    = 0.0;
    // Sub-band s: channels [sub_first[s], sub_first[s + 1]) of the range.
    std::vector<int32_t> sub_first;
    std::vector<double> sub_inv; // mean 1/f^2 of its channels
    // Frequency row r: channels [row_first[r], row_last[r]).
    std::vector<int32_t> row_first, row_last;
    bool weighted = false; // rows overlap channels partly

    [[nodiscard]] SizeType nsub() const noexcept { return sub_inv.size(); }
};

/** Overlap of row `row` with channel `chan`, in units of 1/nfreq channel. */
FROST_HD constexpr uint32_t
row_weight(int64_t row, int64_t chan, int64_t nfreq, int64_t nchan) noexcept {
    const int64_t lo = row * nchan > chan * nfreq ? row * nchan : chan * nfreq;
    const int64_t a  = (row + 1) * nchan;
    const int64_t b  = (chan + 1) * nfreq;
    const int64_t hi = a < b ? a : b;
    return hi > lo ? static_cast<uint32_t>(hi - lo) : 0U;
}

/** One window of data, dedispersed at one DM: `ntime` bins of `residual`
 * blocks of `level`, starting at sample `start` at 1/f^2 = `inv_ref`. */
struct Gather {
    double start     = 0.0;
    double slope     = 0.0; // samples of delay per 1/f^2
    double inv_ref   = 0.0;
    int32_t level    = 0;
    int32_t residual = 1;
    int32_t ntime    = 0;
};

/** Sample at which bin 0 of a channel starts, rounded to the level's blocks
 * (in blocks, from sample 0). */
FROST_HD inline int64_t first_block(double sample, int level) noexcept {
    return static_cast<int64_t>(
        std::floor((sample / static_cast<double>(level_factor(level))) + 0.5));
}
FROST_HD inline int64_t first_block(const Gather& g, double inv_f2) noexcept {
    return first_block(g.start + (g.slope * (inv_f2 - g.inv_ref)), g.level);
}

/** Rows of a DM-time plane. Offsets from the candidate's DM turn about
 * `inv_pivot`: the band's middle in 1/f^2 for the zoomed axis, so that the
 * bow-tie is symmetric in time, and its upper edge for FETCH's. */
struct DmRows {
    double first       = 0.0; // offset of row 0 from the candidate's DM
    double step        = 0.0;
    double inv_pivot   = 0.0;
    double bins_per_dm = 0.0; // time bins per DM and 1/f^2
    int32_t nrows      = 0;
    int32_t pad        = 0; // bins gathered either side of the plane
};

FROST_HD inline double row_offset(const DmRows& rows, int row) noexcept {
    return rows.first + (static_cast<double>(row) * rows.step);
}
/** Bins later than the plane's own time that row `row` reads a sub-band. */
FROST_HD inline int
row_shift(const DmRows& rows, double offset, double inv_f2) noexcept {
    return static_cast<int>(std::floor(
        (rows.bins_per_dm * offset * (inv_f2 - rows.inv_pivot)) + 0.5));
}

/** Samples [first, last); empty when last <= first. */
struct SampleRange {
    int64_t first = 0;
    int64_t last  = 0;
    [[nodiscard]] bool empty() const noexcept { return last <= first; }
    void extend(const SampleRange& other) noexcept;
};

/** Bits of `dmt_extrapolated` in the file. */
inline constexpr uint8_t kNegativeDm    = 1; // the DM axis starts below 0
inline constexpr uint8_t kAboveSearchDm = 2; // and ends above the search's
inline constexpr uint8_t kCoarseDmTime  = 4; // coarser DM-time time bins

/** Everything one candidate's planes are read from. */
struct Geometry {
    double dm           = 0.0;
    double top_sample   = 0.0;   // pulse centre at the full band's top edge
    double band_sample  = 0.0;   // and at the top edge of `band`
    int32_t band        = 0;     // index into GeometryPlanner::band()
    int32_t full_band   = -1;    // of the full-band plane, when there is one
    bool full_is_ft     = false; // that plane repeats the first
    bool dm_time_shares = false; // both planes come from one gather
    bool dm_time_exact  = false; // channel by channel, without sub-bands
    Gather freq_time, dm_time, full;
    DmRows rows;
    uint32_t tfactor_ft  = 1;
    uint32_t tfactor_dmt = 1;
    uint8_t extrapolated = 0;
    // What each pyramid level must hold, and all of it together.
    std::array<SampleRange, kLevels> need{};
    SampleRange samples;
};

/** Time bin (samples) of a cutout: a power of two that puts 2 to 4 bins
 * across the pulse. */
[[nodiscard]] uint32_t time_factor(SizeType width) noexcept;

/** Turns candidates into geometry. Keeps one Band per channel range seen. */
class GeometryPlanner {
public:
    GeometryPlanner(config::CutoutConfig cfg,
                    Axis axis,
                    bool full_plane,
                    double search_dm_max);

    /** Throws std::invalid_argument for a channel extent outside the band. */
    Geometry plan(const search::Giant& candidate);

    [[nodiscard]] const Axis& axis() const noexcept { return m_axis; }
    [[nodiscard]] const Band& band(int32_t index) const {
        return m_bands.at(static_cast<std::size_t>(index));
    }
    [[nodiscard]] std::span<const Band> bands() const noexcept {
        return m_bands;
    }

private:
    int32_t band_index(SizeType chan_lo, SizeType nchan);

    config::CutoutConfig m_cfg;
    Axis m_axis;
    bool m_full_plane;
    double m_search_dm_max;
    std::vector<Band> m_bands;
    std::map<std::pair<SizeType, SizeType>, int32_t> m_index;
};

/** The strongest member's channels, ascending, as [first, second). */
std::pair<SizeType, SizeType> best_channels(const search::Giant& candidate,
                                            const Axis& axis);

/** Depth of a band that is not one of the search's. */
inline constexpr uint8_t kUnknownDepth = 255;
/** Depth of a sub-band `width` channels wide: 0 for the whole band, one more
 * for each halving. An odd number of channels does not halve evenly: the
 * search's sub-bands are less than two channels off their share. */
uint8_t band_depth(SizeType width, SizeType nchans) noexcept;

// ---------------------------------------------------------------------------
// Ring of recent data

/** Blocks each pyramid level keeps (0: the level is not used). Level 0 is
 * always kept: the coarser levels are built from it. */
using RingCapacity = std::array<SizeType, kLevels>;

/** Rounds a capacity up so that a superblock never wraps, and level 0 holds
 * at least `gulp` samples and a superblock. */
RingCapacity round_capacity(RingCapacity capacity, SizeType gulp);

/** Bytes of a ring: level 0 at `sample_bytes`, 4 per coarser block. */
SizeType ring_bytes(const RingCapacity& capacity,
                    SizeType nchans,
                    SizeType sample_bytes);

/** What the longest-lived candidate of a running search needs. */
struct SearchReach {
    double dm_min           = 0.0;
    double dm_max           = 0.0;
    SizeType boxcar_max     = 1;
    SizeType subband_levels = 0;
    // Samples a candidate can be reported after its own, less the gulp.
    SizeType report_lag = 0;
    SizeType gulp       = 0;
};
RingCapacity plan_ring(const config::CutoutConfig& cfg,
                       const Axis& axis,
                       const SearchReach& reach);

/** From `first` on (until the next epoch), channels have one mask. */
struct MaskEpoch {
    int64_t first = 0;
    uint32_t mask = 0; // index into RingClock::masks
};

/** Which samples a ring holds and which of them are masked. Shared by the
 * host ring and the device one, whose data live on the device. */
struct RingClock {
    SizeType nchans = 0;
    RingCapacity capacity{};
    int64_t begin = 0; // first sample since the start or the last gap
    int64_t end   = 0;
    std::vector<MaskEpoch> epochs;           // every one so far
    std::vector<std::vector<uint8_t>> masks; // distinct; ascending, 1 = good

    /** Records samples [start, start + n) with `mask` (ascending). A start
     * other than `end` is a gap: what the ring held is forgotten. */
    void advance(int64_t start, SizeType n, std::span<const uint8_t> mask);
    [[nodiscard]] int64_t oldest(int level) const noexcept;
    /** Index of the epoch that holds `sample` (0 before the first). */
    [[nodiscard]] SizeType epoch_of(int64_t sample) const noexcept;
    /** Whether everything `geometry` reads is still here, apart from what
     * lies before the start of the data. */
    [[nodiscard]] bool holds(const Geometry& geometry) const noexcept;
};

/** The host's ring. Level 0 is float, or 8-bit codes 128 + 8 z. */
struct HostRing {
    HostRing(SizeType nchans, const RingCapacity& capacity, bool packed);

    /** `data` holds one row of `stride` samples per channel, of which the
     * first `n` are new. A packed ring quantises floats. */
    void push(int64_t start,
              SizeType n,
              std::span<const float> data,
              SizeType stride,
              std::span<const uint8_t> mask);
    void push(int64_t start,
              SizeType n,
              std::span<const uint8_t> data,
              SizeType stride,
              std::span<const uint8_t> mask);
    /** For data that arrive a few channels at a time: `begin_push`, then
     * `push_rows` over every channel. */
    void begin_push(int64_t start, SizeType n, std::span<const uint8_t> mask);
    void push_rows(SizeType first_chan,
                   SizeType nrows,
                   const uint8_t* rows,
                   SizeType stride);

    [[nodiscard]] SizeType bytes() const noexcept;

    RingClock clock;
    bool packed;
    int64_t push_start  = 0; // the gulp being stored
    SizeType push_count = 0;
    std::unique_ptr<float[]> values;
    std::unique_ptr<uint8_t[]> codes;
    // Levels 1 and up: sums of the valid samples, and how many there are.
    std::array<std::unique_ptr<uint16_t[]>, kLevels> sums;
    std::array<std::unique_ptr<uint16_t[]>, kLevels> counts;
    // Packed: clipped samples per superblock and channel.
    std::unique_ptr<uint16_t[]> clipped;
    SizeType clipped_capacity = 0;
};

// ---------------------------------------------------------------------------
// CPU backend (lib/cpu/cutout_cpu.cpp)

/** Sums and counts of valid samples: `rows` rows of `ntime` bins. */
struct SumCount {
    std::vector<float> sum;
    std::vector<uint64_t> count;
    void reset(SizeType rows, SizeType ntime);
};

/**
 * Stage 1. Reads `gather` for every channel of `band` and adds its valid
 * samples and their count to the sub-bands (`sub`, may be null) and to the
 * frequency rows (`rows`, may be null). `rows` takes `rows_ntime` bins from bin
 * `rows_offset`. Returns the clipped samples of a packed ring in those bins.
 */
SizeType gather_cpu(const HostRing& ring,
                    const Axis& axis,
                    const Band& band,
                    const Gather& gather,
                    SumCount* sub,
                    SumCount* rows,
                    SizeType rows_offset,
                    SizeType rows_ntime);

/** S/N of each cell, sum / sqrt(count); kNoData without samples. */
void significance_cpu(const SumCount& in, std::span<float> out);

/** Extracts the 1D zero-DM time series aligned to `gather.start` (zero
 * dispersion slope, `gather.ntime` bins at `gather.level`/`gather.residual`)
 * from a 1-channel float ring. Empty bins hold kNoData. */
void gather_zerodm_cpu(const HostRing& zerodm,
                       const Gather& gather,
                       std::span<float> out);

/** Stage 2: the DM-time plane (row = DM) from the sub-bands' sums and
 * counts, each cell sum(U) / sqrt(sum(N)). */
void dm_time_cpu(const Band& band,
                 const DmRows& rows,
                 const SumCount& sub,
                 SizeType ntime,
                 std::span<float> out);

/** The same plane straight from the channels, one DM at a time. */
void exact_dm_time_cpu(const HostRing& ring,
                       const Axis& axis,
                       const Band& band,
                       const Gather& gather,
                       const DmRows& rows,
                       std::span<float> out);

/** Layout of a finished plane in the file. */
enum class PlaneOrder : uint8_t {
    kRows,           // as computed
    kTimeByFreqDown, // (time, frequency), highest frequency first
};

/** Subtracts the median and divides by the standard deviation of the valid
 * cells; cells without data, and a plane without spread, become 0. `out` is
 * float or binary16. */
void normalise_cpu(std::span<const float> plane,
                   SizeType nrows,
                   SizeType ncols,
                   PlaneOrder order,
                   config::CutoutDtype dtype,
                   std::byte* out);

// ---------------------------------------------------------------------------
// Records and the HDF5 writer (lib/output/cutout_hdf5.cpp)

/** One row of the file's /candidates group. */
struct Record {
    uint64_t uid        = 0;
    uint64_t source_row = 0;
    std::string id;
    int32_t beam = 0;
    search::Giant giant;
    uint8_t subband_level = 0;
    double dm_first       = 0.0;
    double dm_last        = 0.0;
    double dm_pivot_mhz   = 0.0;
    double top_seconds    = 0.0; // at the top of the full band
    double top_mjd        = 0.0;
    double band_seconds   = 0.0; // at the top of the band cut out
    uint32_t tfactor_ft   = 1;
    uint32_t tfactor_dmt  = 1;
    uint8_t extrapolated  = 0;
    float masked_fraction = 0.0F;
    uint32_t clipped      = 0;
    uint32_t epoch_first  = 0;
    uint32_t epoch_last   = 0;
};

/** Host memory that a batch's planes are written to. */
using PlaneMemory = std::shared_ptr<std::byte>;

/** Up to CutoutConfig::kChunk finished cutouts. */
struct Batch {
    PlaneMemory memory;
    std::vector<Record> records;
    // Planes in file order, one after the other: every candidate's
    // frequency-time, then DM-time, then full-band frequency-time.
    std::array<std::byte*, 3> planes{};
    // Optional 1D zero-DM time series (kChunk x ntime), null when disabled.
    std::byte* zerodm = nullptr;
};

/** Shapes and sizes of the planes in a batch. */
struct PlaneLayout {
    PlaneLayout(const config::CutoutConfig& cfg,
                bool full_plane,
                bool has_zerodm = false);
    [[nodiscard]] SizeType batch_bytes() const noexcept;
    void assign(Batch& batch) const;

    SizeType nplanes;
    SizeType cell_bytes;
    std::array<SizeType, 3> plane_cells{};
    SizeType zerodm_cells = 0;
};

struct WriterStats {
    SizeType written = 0;
    SizeType files   = 0;
    double seconds   = 0.0; // in libhdf5 and the file system
};

/**
 * Writes batches to HDF5, on its own thread when `async`. Every file is
 * written as `<name>.tmp` and renamed when it is complete, so an interrupted
 * run leaves no half-written cutout file under a final name. All libhdf5
 * calls hold hdf5_mutex(), never while waiting for a batch.
 */
class Writer {
public:
    using Allocate = std::shared_ptr<std::byte> (*)(SizeType);

    Writer(const config::CutoutConfig& cfg,
           CutoutObservation obs,
           std::string directory,
           std::string prefix,
           bool full_plane,
           bool async,
           SizeType nbatches,
           Allocate allocate);
    Writer(const Writer&)            = delete;
    Writer& operator=(const Writer&) = delete;
    Writer(Writer&&)                 = delete;
    Writer& operator=(Writer&&)      = delete;
    ~Writer();

    /** An empty batch; waits for one unless `wait` is false (then null when
     * all are in use). Rethrows an error of the writing thread. */
    Batch* acquire(bool wait);
    /** Hands over a batch. All but the last one must be full. */
    void submit(Batch* batch);
    /** A new mask epoch of `beam`; `mask` is ascending. */
    void add_epoch(int32_t beam,
                   uint32_t epoch,
                   int64_t first_sample,
                   std::span<const uint8_t> mask);
    /** Writes everything submitted and closes the last file. */
    void finish();
    [[nodiscard]] WriterStats stats() const;
    [[nodiscard]] const PlaneLayout& layout() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

// ---------------------------------------------------------------------------
// GPU backend (lib/cuda/cutout_cuda.cu)

/** Where one channel's window lies in the ring: blocks [lo, hi) of the window
 * are stored, block lo at ring position `at`. */
struct Window {
    int32_t at;
    int32_t lo;
    int32_t hi;
};
/** Channel windows computed at a time; the exact DM-time plane needs one set
 * per DM. */
inline constexpr SizeType kWindowBytes = SizeType{64} << 20U;

/** Host bytes of the writer's batches, which all beams of a run share: the part
 * of `estimate_cutout_memory` that is not a beam's own ring. 0 when cutouts are
 * off. */
SizeType shared_batch_bytes(const config::PipelineConfig& cfg);

/** Device bytes of a batch's buffers at most, without the ring. */
SizeType device_work_bytes(const config::CutoutConfig& cfg,
                           SizeType nchans,
                           bool full_plane);

/** Seconds spent in each step of a batch. */
struct StageSeconds {
    double stage1 = 0.0;
    double stage2 = 0.0;
    double norm   = 0.0;
};

/** One candidate of a device batch. */
struct DeviceItem {
    const Geometry* geometry = nullptr;
    SizeType slot            = 0; // row of the host batch
};

/**
 * Makes the planes on the device. The offline path keeps the ring there
 * (`create_ring`, `push`) and runs both stages (`execute`). The running search
 * keeps its ring on the host: stage 1 runs there into the pinned buffers of
 * `staging`, and `execute_staged` does the rest.
 */
class DeviceEngine {
public:
    DeviceEngine(dmt::Backend backend,
                 int device_id,
                 const config::CutoutConfig& cfg,
                 const Axis& axis,
                 bool full_plane);
    DeviceEngine(const DeviceEngine&)            = delete;
    DeviceEngine& operator=(const DeviceEngine&) = delete;
    DeviceEngine(DeviceEngine&&)                 = delete;
    DeviceEngine& operator=(DeviceEngine&&)      = delete;
    ~DeviceEngine();

    void create_ring(const RingCapacity& capacity);
    /** Stores the first `n` samples of a waterfall of `stride` samples per
     * channel. `clock` already includes them. */
    void push(const RingClock& clock,
              dmt::DeviceSpan<const float> waterfall,
              SizeType stride,
              int64_t start,
              SizeType n,
              dmt::Stream stream);
    StageSeconds execute(std::span<const Band> bands,
                         const RingClock& clock,
                         std::span<const DeviceItem> items,
                         Batch& out);

    /** Pinned host buffers of one candidate's stage 1. */
    struct Staging {
        std::span<float> sum; // sub-bands, nsub x (ntime + 2 pad)
        std::span<uint32_t> count;
        std::span<float> freq_time; // significance, nfreq x ntime
        std::span<float> dm_time;   // exact mode only, ndm x ntime
        std::span<float> full;
    };
    /** Makes room for `items` and returns their buffers. */
    std::span<const Staging> staging(std::span<const Band> bands,
                                     std::span<const DeviceItem> items);
    StageSeconds execute_staged(std::span<const Band> bands,
                                std::span<const DeviceItem> items,
                                Batch& out);

    [[nodiscard]] SizeType device_bytes() const noexcept;
    /** Page-locked host memory for Writer's batches. */
    static std::shared_ptr<std::byte> allocate_pinned(SizeType bytes);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/** Downloads a cleaned waterfall from the device into a packed host ring, a
 * few channels at a time through pinned buffers. A float waterfall is
 * quantised on the device first. */
class CodeDownload {
public:
    CodeDownload(dmt::Backend backend, int device_id);
    CodeDownload(const CodeDownload&)            = delete;
    CodeDownload& operator=(const CodeDownload&) = delete;
    CodeDownload(CodeDownload&&)                 = delete;
    CodeDownload& operator=(CodeDownload&&)      = delete;
    ~CodeDownload();

    /** `ring.begin_push()` has been called for the `n` samples. */
    void execute(dmt::DeviceSpan<const float> waterfall,
                 SizeType stride,
                 HostRing& ring,
                 dmt::Stream stream);
    void execute(dmt::DeviceSpan<const uint8_t> codes,
                 SizeType stride,
                 HostRing& ring,
                 dmt::Stream stream);
    static constexpr SizeType kBufferBytes = SizeType{32} << 20U;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/** True when `giant` falls within the configured S/N, DM, width and member
 * count limits. */
inline bool candidate_in_limits(const config::CutoutConfig& cfg,
                                const search::Giant& giant,
                                double tsamp) noexcept {
    const auto best = giant.strongest_location();
    // A NaN DM is outside any range.
    const bool dm_ok =
        best.dm >= cfg.dm_min && (cfg.dm_max <= 0.0 || best.dm <= cfg.dm_max);
    if (!dm_ok || giant.best_snr() < cfg.snr_min) {
        return false;
    }
    if (cfg.width_max > 0.0) {
        const auto width = std::max<SizeType>(best.filter_width, 1);
        if (static_cast<double>(width) * tsamp * 1.0e3 > cfg.width_max) {
            return false;
        }
    }
    return cfg.members_min == 0 || giant.members >= cfg.members_min;
}

} // namespace frost::output::cutout

namespace frost::output {

class CutoutRing::Impl {
public:
    Impl(SizeType nchans,
         const cutout::RingCapacity& capacity,
         bool packed,
         bool on_device);

    [[nodiscard]] cutout::RingClock& clock() noexcept {
        return host ? host->clock : device_clock;
    }
    [[nodiscard]] const cutout::RingClock& clock() const noexcept {
        return host ? host->clock : device_clock;
    }

    std::unique_ptr<cutout::HostRing> host;
    std::unique_ptr<cutout::HostRing>
        zerodm;                     // 1-channel float pre-zero-DM ring
    cutout::RingClock device_clock; // of a ring that DeviceEngine holds
    SizeType epochs_sent = 0;       // to the writer
};

/** Access to the private parts of the public classes. */
struct CutoutAccess {
    static CutoutRing::Impl& impl(CutoutRing& ring) { return *ring.m_impl; }
    static CutoutRing make_ring(std::unique_ptr<CutoutRing::Impl> impl);
    static cutout::DeviceEngine* engine(CutoutPlan& plan);
};

/** The ring one beam of a running search needs. */
cutout::RingCapacity online_ring(const config::PipelineConfig& cfg,
                                 const cutout::Axis& axis,
                                 SizeType max_delay,
                                 SizeType search_latency);

} // namespace frost::output

#undef FROST_HD
