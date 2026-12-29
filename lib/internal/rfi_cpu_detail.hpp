#pragma once

// Private implementation detail of RFICleaner, split by phase (see
// docs/rfi.md) across lib/cpu/rfi_cpu_measure.cpp (bandpass/moments
// measurement and the per-row scan feeding the time- and cell-level
// detectors) and lib/cpu/rfi_cpu.cpp (orchestration, flag combination
// and the final write-back pass). Each .cpp defines a subset of
// RFICleaner::Impl's member functions; this header is the single
// declaration all of them implement against. Not a public header: never
// included outside lib/cpu/.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <span>
#include <vector>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

#include "lib/internal/rfi_kernels.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::prepare::rfi {

namespace detail {

/**
 * Bandpass and rms of `nchans` channels from `nsamps` time samples (row-major,
 * time then channel), by a recursive median of 5 ("remedian", Rousseeuw &
 * Bassett 1990) of evenly spaced spectra. Needs finite input and
 * `nsamps >= 5`; bad geometry throws before any output is written.
 */
void measure_bandpass(std::span<const float> h_in,
                      std::span<float> h_bandpass,
                      std::span<float> rms,
                      SizeType nsamps,
                      SizeType nchans);

using Clock = std::chrono::steady_clock;

constexpr SizeType kChanBlock = 64;

enum class CellState : uint8_t {
    kClean,
    kMasked,
    kUnmeasured, // no rms in this window: left as is, never a fill source
    kNarrow,
    kKadaneSpectrum,
    kKadaneChannel,
};

} // namespace detail

class RFICleaner::Impl {
public:
    Impl(RfiConfig cfg, const BlockLayout& layout, float baseline_length);

    /** Rejects a block execute() cannot clean, before anything changes. */
    void validate_block(std::span<const float> block) const;
    /** Cleans a block that passed validate_block(). */
    void execute(std::span<float> block);
    std::span<const float> execute_normalized(std::span<const uint8_t> block,
                                              SizeType valid);

    SizeType memory_usage() const noexcept;
    void skip_blocks(uint64_t count) noexcept { m_block_index += count; }

    std::span<const uint8_t> channel_mask() const { return m_mask; }
    std::span<const uint8_t> time_flags() const { return m_time_flags; }
    std::span<const float> zero_dm_series() const { return m_s_det; }
    const RfiReport& report() const { return m_report; }
    const RfiConfig& config() const { return m_cfg; }

private:
    RfiConfig m_cfg;
    BlockLayout m_layout;
    SizeType m_nchans;
    detail::CleanerGeometry m_geom;
    float m_clip           = 0.0F;
    bool m_need_moments    = false;
    uint64_t m_block_index = 0;

    std::vector<uint8_t> m_static_mask;
    std::vector<uint8_t> m_mask;
    RfiReport m_report;

    std::vector<float> m_work;
    std::vector<float> m_normalized;
    // Last reliable window, before and after cleaning/transforms. Short
    // normalized tails reuse it without fitting their own signal away.
    bool m_tail_ready = false;
    std::vector<float> m_tail_loc, m_tail_scale;
    std::vector<float> m_tail_output_loc, m_tail_output_scale;
    void normalize_short(SizeType capacity, SizeType valid);
    // ZeroDMMode::kPoly on m_normalized ([channel][capacity], FDMT order).
    void remove_polynomial(SizeType capacity, SizeType valid);

    // Current block.
    float* m_data     = nullptr; // [time][channel]
    SizeType m_nsamps = 0;
    SizeType m_nwin   = 0;

    // Per window x channel.
    std::vector<float> m_loc;
    std::vector<float> m_scale;
    std::vector<float> m_inv_scale;
    std::vector<detail::MomentSums> m_moments;
    std::vector<float> m_clip_mean;
    std::vector<float> m_clip_inv_std;
    std::vector<float> m_bandpass_rows;
    std::vector<int> m_unmeasured; // windows with no rms, or kTooNoisy

    // Per time sample.
    std::vector<float> m_s_det;  // clipped band mean: detection series
    std::vector<float> m_s_keep; // band mean of non-outlier cells
    std::vector<float> m_row_std;
    std::vector<detail::Span> m_kspec_pos;
    std::vector<detail::Span> m_kspec_neg;
    std::vector<uint8_t> m_kspec_whole;
    std::vector<uint8_t> m_time_flags;
    std::vector<SizeType> m_good_prefix; // good channels before c

    // Per channel.
    std::vector<float> m_zdot_a;
    std::vector<float> m_zdot_b;
    std::vector<detail::Segment> m_kchan_pos;
    std::vector<detail::Segment> m_kchan_neg;

    // Per chunk x channel.
    std::vector<detail::ZdotSums> m_zdot_sums;
    std::vector<kernels::KadaneState> m_kchan_state_pos;
    std::vector<kernels::KadaneState> m_kchan_state_neg;
    std::vector<float> m_chunk_min; // over unmeasured cells only
    std::vector<float> m_chunk_max;

    // Inline, so that rfi_cpu_measure.cpp and rfi_cpu.cpp both inline them.
    SizeType window_of(SizeType t) const {
        return std::min(t / m_geom.window_len, m_nwin - 1);
    }
    SizeType window_begin(SizeType w) const { return w * m_geom.window_len; }
    SizeType window_end(SizeType w) const {
        return w + 1 == m_nwin ? m_nsamps : (w + 1) * m_geom.window_len;
    }
    float* row(SizeType t) const { return m_data + (t * m_nchans); }
    SizeType chunk_count() const { return detail::chunk_count(m_nsamps); }

    // Robust per-window bandpass level and rms (lib/cpu/rfi_cpu_measure.cpp).
    void measure_bandpass();

    // Per window/channel raw and clipped moments, and the dynamic channel
    // mask (moments outliers, IQRM, mask growth) built from them
    // (lib/cpu/rfi_cpu_measure.cpp).
    void measure_moments();
    void build_channel_mask();

    // One pass over every row feeding the time- and cell-level detectors:
    // zero-DM series, spectral spread, Kadane along frequency and time,
    // zdot (lib/cpu/rfi_cpu_measure.cpp).
    void scan_rows();

    // Combines the scan's per-row and per-channel statistics into the
    // final time-sample and channel flags (lib/cpu/rfi_cpu.cpp).
    void build_flags();

    // Cleans the block in place: fills flagged cells/rows, and applies
    // any zero-DM transform (lib/cpu/rfi_cpu.cpp).
    float zero_dm_term(SizeType c, SizeType t) const;
    uint64_t
    draw(detail::Stream stream, SizeType t, SizeType c, int attempt) const;
    float level(SizeType w, SizeType c, float v) const;
    float to_noise_units(SizeType w, SizeType c, float out) const;
    float
    fill_value(detail::Stream stream, SizeType w, SizeType t, SizeType c) const;
    void apply();
};

} // namespace frost::prepare::rfi
