#pragma once

// Host-facing device RFI. This header does not include a CUDA or HIP
// header, so lib/pipeline/pipeline.cpp can include it in a CPU build. The
// kernels live in lib/cuda/device_rfi_measure_cuda.cu (bandpass, scan),
// lib/cuda/device_rfi_apply_cuda.cu (apply, normalization, codes) and
// lib/cuda/device_rfi_cuda.cu (core, flags), and are linked only when
// FROST_GPU is CUDA or HIP.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <dmt/common/backend.hpp>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

namespace frost::pipeline::device {

SizeType available_memory(dmt::Backend backend, int device_id);

/**
 * Absolute margin, in noise units, for device float passes that are not
 * bit-exact with `RFICleaner` under `-ffast-math` / `-use_fast_math`:
 * polynomial zero-DM, `fill=noise`, subtract, zdot and equalise.
 */
inline constexpr float kFloatFillAbsTol = 1.0e-3F;

/**
 * How DeviceRfi writes an 8-bit waterfall (`--waterfall-nbits 8`) without
 * a float copy of the whole block: in time chunks of `chunk` samples, each
 * cleaned into a float scratch with `halo` samples either side (flagged
 * rows are refilled from up to `halo` samples away), calibrated, freed of
 * the polynomial zero-DM fit and quantised. `chunk` is 0 when the
 * configuration needs whole-window output moments first (zero-DM subtract
 * or zdot, equalise): then the whole float block is kept and quantised.
 */
struct CodesChunk {
    SizeType chunk = 0;
    SizeType halo  = 0;
};

inline CodesChunk codes_chunk(const prepare::rfi::RfiConfig& cfg,
                              float baseline_length,
                              double tsamp) {
    const bool transform = cfg.zero_dm == prepare::rfi::ZeroDMMode::kSubtract ||
                           cfg.zero_dm == prepare::rfi::ZeroDMMode::kZdot ||
                           cfg.equalize;
    // DeviceRfi's time-fill radius: a quarter of the broad-band smoothing
    // radius, half a calibration window.
    const double window = static_cast<double>(baseline_length) / tsamp;
    const SizeType smooth =
        std::max<SizeType>(static_cast<SizeType>(window / 2), 1);
    CodesChunk out;
    out.halo  = std::max<SizeType>(smooth / 4, 1);
    out.chunk = transform ? 0 : std::max<SizeType>(16384, 4 * out.halo);
    return out;
}

/** Host mask and report from one device clean. */
struct RfiDeviceOutput {
    std::vector<uint8_t> channel_mask;
    prepare::rfi::RfiReport report;
};

/**
 * RFI excision on the device. The raw block is uploaded once and never
 * modified or downloaded: the cleaned block is written, in float, into the
 * FDMT-order waterfall FDMTBoxcar reads, as `RFICleaner::execute_normalized`
 * does on the host. Only reductions come back to the host, where the
 * decisions shared with `RFICleaner` are made: broad-band flags
 * (`broadband_time_flags` on the device's zero-DM series), channel moments,
 * IQRM and mask growth (lib/internal/rfi_shared.hpp), and the polynomial
 * zero-DM basis. Masks, flags and counts match `RFICleaner`; the
 * normalized output agrees within `kFloatFillAbsTol`. Neighbour draws use
 * the same counter hash as the host, not cuRAND.
 */
class DeviceRfi {
public:
    /** `waterfall_codes`: the block goes to codes_to_fdmt(), never to
     * normalize_to_fdmt(); with a non-zero codes_chunk() it is cleaned
     * chunk by chunk there, without a whole float copy. */
    DeviceRfi(dmt::Backend backend,
              int device_id,
              prepare::rfi::RfiConfig cfg,
              const prepare::rfi::BlockLayout& layout,
              float baseline_length,
              bool waterfall_codes = false);
    DeviceRfi(const DeviceRfi&)            = delete;
    DeviceRfi& operator=(const DeviceRfi&) = delete;
    DeviceRfi(DeviceRfi&&) noexcept;
    DeviceRfi& operator=(DeviceRfi&&) noexcept;
    ~DeviceRfi();

    [[nodiscard]] SizeType memory_usage() const noexcept;
    /** Host bytes of the reductions downloaded for the host decisions. */
    [[nodiscard]] SizeType host_memory_usage() const noexcept;

    /**
     * Upload the first `nsamps` tightly packed rows of `host` (`stride`
     * must equal the row size) and clean them on the device into a
     * `block`-sample float waterfall; the raw block is not modified and
     * never returns to the host. Synchronises `stream` before returning.
     * `stream` must be the pipeline's explicit stream, not the null
     * stream.
     */
    RfiDeviceOutput execute(std::span<const uint8_t> host,
                            SizeType stride,
                            SizeType nsamps,
                            SizeType block,
                            dmt::Stream stream);

    /**
     * Writable device view of `DeviceRfi`'s internal float32 input buffer
     * (`block * nchans` floats, time-major), sized once for `block` samples so
     * a GPU-side decoder (e.g. `DevicePsrfitsDecoder`) can decode straight into
     * it and call `execute_device()` without bouncing through the host.
     * Requires `layout.dtype == DataType::kFloat32`.
     */
    dmt::DeviceSpan<float> input_float_buffer(SizeType block);

    /**
     * Cleans `nsamps` float32 spectra already written into
     * `input_float_buffer(block)` on the device. Identical validation and RFI
     * behaviour to `execute()`, with no host-to-device copy.
     */
    RfiDeviceOutput
    execute_device(SizeType nsamps, SizeType block, dmt::Stream stream);

    /** Calibrated channel-major float waterfall (FDMT order: `flip_chans`
     * must be `df < 0`), with masked channels and samples past
     * valid_nsamps zeroed. Matches `RFICleaner::execute_normalized`. The
     * returned device view is reused. */
    dmt::DeviceSpan<const float> normalize_to_fdmt(SizeType nchans,
                                                   SizeType nsamps,
                                                   SizeType valid_nsamps,
                                                   bool flip_chans,
                                                   dmt::Stream stream);

    /** The same waterfall as 8-bit codes (lib/internal/rfi_shared.hpp,
     * `--waterfall-nbits 8`): each sample is `codes::quantise` of the
     * value normalize_to_fdmt() gives, masked channels and padding at the
     * mean code. The returned device view is reused. A chunked clean
     * (codes_chunk()) replaces cells here, so its counters (narrow-band
     * and Kadane cells, fill fallbacks, apply time) are added to `report`
     * here rather than by execute(). */
    dmt::DeviceSpan<const uint8_t>
    codes_to_fdmt(SizeType nchans,
                  SizeType nsamps,
                  SizeType valid_nsamps,
                  bool flip_chans,
                  dmt::Stream stream,
                  prepare::rfi::RfiReport& report);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/** Owns the pipeline's device queue. */
class WaterfallBuffer {
public:
    WaterfallBuffer(dmt::Backend backend, int device_id);
    ~WaterfallBuffer();
    WaterfallBuffer(WaterfallBuffer&&) noexcept;
    WaterfallBuffer& operator=(WaterfallBuffer&&) noexcept;
    WaterfallBuffer(const WaterfallBuffer&)            = delete;
    WaterfallBuffer& operator=(const WaterfallBuffer&) = delete;
    dmt::Stream stream() const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/**
 * Host copy of the CPU broad-band detector, compiled with the host
 * fast-math flags so a `boxcar_max > 1` widening matches `RFICleaner`.
 */
SizeType broadband_time_flags(std::vector<float> series,
                              SizeType smooth_radius,
                              float threshold,
                              SizeType boxcar_max,
                              std::span<uint8_t> flags);

/**
 * Pinned host staging and device copies of one baseband search block, one
 * buffer per subband group. The host fills `host(g)`; `upload()` copies
 * every group to the device on the caller's stream and returns the device
 * views CohFDMTBoxcar reads. Implemented in lib/cuda/baseband_device_cuda.cu.
 */
class BasebandUpload {
public:
    BasebandUpload(dmt::Backend backend,
                   int device_id,
                   std::span<const SizeType> group_bytes);
    BasebandUpload(const BasebandUpload&)            = delete;
    BasebandUpload& operator=(const BasebandUpload&) = delete;
    BasebandUpload(BasebandUpload&&) noexcept;
    BasebandUpload& operator=(BasebandUpload&&) noexcept;
    ~BasebandUpload();

    [[nodiscard]] std::span<std::uint8_t> host(SizeType group);
    std::span<const dmt::DeviceSpan<const std::uint8_t>>
    upload(dmt::Stream stream);
    /** Device bytes (the group copies); the same again is pinned host. */
    [[nodiscard]] SizeType device_bytes() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/**
 * A device float32 buffer the GPU fills (the RFI filterbank view) and the
 * host reads back: `download()` copies it on the caller's stream and waits.
 * Implemented in lib/cuda/baseband_device_cuda.cu.
 */
class DeviceFloats {
public:
    DeviceFloats(dmt::Backend backend, int device_id, SizeType count);
    DeviceFloats(const DeviceFloats&)            = delete;
    DeviceFloats& operator=(const DeviceFloats&) = delete;
    DeviceFloats(DeviceFloats&&) noexcept;
    DeviceFloats& operator=(DeviceFloats&&) noexcept;
    ~DeviceFloats();

    [[nodiscard]] dmt::DeviceSpan<float> device();
    /** Copies the first `host.size()` floats to `host` and synchronises. */
    void download(std::span<float> host, dmt::Stream stream);
    [[nodiscard]] SizeType device_bytes() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline::device
