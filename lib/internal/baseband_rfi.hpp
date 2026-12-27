#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <dmt/algorithms/cfdmt_boxcar.hpp>
#include <dmt/common/backend.hpp>
#include <dmt/common/baseband.hpp>
#include <dmt/common/plans.hpp>
#include <psrio/baseband.hpp>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

namespace frost::pipeline::baseband {

/** dmt's description of `source` as frost reads it: recorded subband order
 * (`descending` when the channel width is negative), one group per
 * stitched band, sample encoding from the header, and the sideband, which
 * headers do not record. */
dmt::BasebandFormat baseband_format(const psrio::BasebandSource& source,
                                    config::Sideband sideband);

/** The CohFDMTBoxcar configuration of `cfg` against `source`: skewed input,
 * normalised channels, the automatic block within `max_memory_bytes`
 * (0: no limit), the time resolution `cfg.baseband.tsamp` and the search
 * settings of `cfg.search`. */
dmt::CohFDMTBoxcarConfig
make_cohfdmt_config(const config::PipelineConfig& cfg,
                    const psrio::BasebandSource& source,
                    SizeType max_memory_bytes);

/** Reads and writes the real elements (pol-major, real first) of one
 * whole-byte voltage sample in a dmt::BasebandFormat encoding. */
class VoltageCodec {
public:
    explicit VoltageCodec(const dmt::BasebandFormat& format);

    [[nodiscard]] float decode(const std::byte* sample, SizeType e) const;
    /** Writes the code nearest to `value` (clipped to the encoding). */
    void encode(std::byte* sample, SizeType e, float value) const;

private:
    unsigned m_nbits;
    bool m_signed;
    bool m_msb_first;
    std::array<float, 4> m_levels;
};

/** Elements of one dual-polarisation complex sample. */
inline constexpr SizeType kSampleElements = 4;

/** Bytes of one time sample of one subband: two polarisations, complex. */
inline SizeType subband_sample_bytes(const psrio::BasebandSource& source) {
    const auto bits = static_cast<SizeType>(source.npol()) *
                      static_cast<SizeType>(source.ndim()) *
                      static_cast<SizeType>(source.nbit());
    if (bits % 8 != 0) {
        throw std::invalid_argument(
            "frost baseband: a subband sample is not a whole number of bytes");
    }
    return bits / 8;
}

/** Geometry of the zero-DM view the RFI analysis runs on. */
struct RfiViewGeometry {
    SizeType n_v      = 0; // channels per subband
    SizeType hop      = 0; // raw samples between overlapping frames
    SizeType tscrunch = 0; // frames per view row
    SizeType rows     = 0; // view rows per analysis block
    SizeType block    = 0; // raw samples per analysis block
    SizeType stride   = 0; // raw samples between analysis blocks
};

/** Bytes an analysis would hold, for the memory plan. */
struct RfiMemory {
    SizeType host   = 0;
    SizeType device = 0;
};

/** What the analyses found so far. */
struct RfiTotals {
    SizeType rows          = 0; // view rows analysed
    SizeType rows_flagged  = 0;
    SizeType samples_gap   = 0; // raw samples the recorder lost
    SizeType samples_noise = 0; // raw samples replaced (gaps included)
    double view_s          = 0.0;
    double clean_s         = 0.0;
    double stats_s         = 0.0; // noise statistics
    prepare::rfi::RfiReport last{};
};

/**
 * RFI excision for baseband search, in front of CohFDMTBoxcar.
 *
 * The raw stream is cut into analysis blocks that tile it with the
 * filterbank's 50% frame overlap. Each block is channelised into a
 * zero-DM view with the search's channels (dmt::BasebandFilterbank, on the
 * search backend), and the host RFICleaner runs on the view: its time flags
 * and the recorder's gaps become raw sample spans to replace with noise.
 * Each search block gets one channel mask: every channel the cleaner
 * flagged in the data that block reads, per subband. The analysis therefore
 * runs ahead of the search by a block and its largest read offset.
 */
class BasebandRfi {
public:
    BasebandRfi(const config::PipelineConfig& cfg,
                const psrio::BasebandSource& source,
                const dmt::plans::CohFDMTPlan& plan,
                const dmt::Exec& exec,
                std::span<const std::uint64_t> groups,
                SizeType search_stride);
    BasebandRfi(const BasebandRfi&)            = delete;
    BasebandRfi& operator=(const BasebandRfi&) = delete;
    BasebandRfi(BasebandRfi&&) noexcept;
    BasebandRfi& operator=(BasebandRfi&&) noexcept;
    ~BasebandRfi();

    /** View geometry (no allocation): `n_p` channels per subband, the
     * search's own channelisation, in [1, 4096]. */
    static RfiViewGeometry geometry(const psrio::BasebandSource& source,
                                    SizeType n_p,
                                    SizeType search_stride);
    /** Memory an instance would hold, without allocating it. */
    static RfiMemory estimate_memory(const config::PipelineConfig& cfg,
                                     const psrio::BasebandSource& source,
                                     const dmt::Exec& exec,
                                     std::span<const std::uint64_t> groups,
                                     SizeType n_p,
                                     SizeType search_stride);
    [[nodiscard]] const RfiViewGeometry& view() const noexcept;
    [[nodiscard]] RfiMemory memory() const noexcept;
    [[nodiscard]] const RfiTotals& totals() const noexcept;

    /** Host staging of group `g`: FTPRI, view().block samples per channel,
     * in recorded order. The caller fills it before analyse(). */
    [[nodiscard]] std::span<std::uint8_t> staging(SizeType g);

    /** Analyses the staged block that starts at stream sample `start`, of
     * which the first `valid` samples are data (the rest zero) and `gaps`
     * (stream samples, sorted) were lost. Returns the sorted, disjoint
     * stream spans whose voltages fill() must replace, gaps included. */
    std::span<const psrio::SampleSpan>
    analyse(SizeType start,
            SizeType valid,
            std::span<const psrio::SampleSpan> gaps,
            dmt::Stream stream);

    /** Writes `n` noise samples of recorded subband `m` from stream sample
     * `t` to `dst` (consecutive samples), matched to the last analysis. */
    void fill(SizeType m, SizeType t, std::byte* dst, SizeType n) const;

    /** Channel mask (plan channels, 0 = killed) of the search block that
     * starts at stream sample `p` (subband read offsets `offsets`, block
     * length `block`): every channel flagged in an analysis that overlaps
     * the subband's read window [p + offset, p + offset + block). Empty
     * when nothing is flagged. Forgets analyses no later block reads. */
    std::span<const std::uint8_t>
    plan_mask(SizeType p, std::span<const SizeType> offsets, SizeType block);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline::baseband
