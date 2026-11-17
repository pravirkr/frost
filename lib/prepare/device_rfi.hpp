#pragma once

// Host-facing device RFI. This header does not include a CUDA or HIP
// header, so lib/pipeline/pipeline.cpp can include it in a CPU build. The
// kernels live in lib/cuda/device_rfi_measure_cuda.cu (bandpass, scan,
// normalization) and lib/cuda/device_rfi_cuda.cu (core, flags, apply),
// and are linked only when FROST_GPU is CUDA or HIP.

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
 * polynomial zero-DM now, and `fill=noise`, subtract, zdot and equalise
 * if they move to the device.
 */
inline constexpr float kFloatFillAbsTol = 1.0e-3F;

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
 * IQRM and mask growth (lib/prepare/channel_stats.hpp), and the polynomial
 * zero-DM basis. Masks, flags and counts match `RFICleaner`; the
 * normalized output agrees within `kFloatFillAbsTol`. Neighbour draws use
 * the same counter hash as the host, not cuRAND.
 */
class DeviceRfi {
public:
    DeviceRfi(dmt::Backend backend,
              int device_id,
              prepare::rfi::RfiConfig cfg,
              const prepare::rfi::BlockLayout& layout,
              float baseline_length);
    DeviceRfi(const DeviceRfi&)            = delete;
    DeviceRfi& operator=(const DeviceRfi&) = delete;
    DeviceRfi(DeviceRfi&&) noexcept;
    DeviceRfi& operator=(DeviceRfi&&) noexcept;
    ~DeviceRfi();

    [[nodiscard]] SizeType memory_usage() const noexcept;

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

    /** Calibrated channel-major float waterfall (FDMT order: `flip_chans`
     * must be `df < 0`), with masked channels and samples past
     * valid_nsamps zeroed. Matches `RFICleaner::execute_normalized`. The
     * returned device view is reused. */
    dmt::DeviceSpan<const float> normalize_to_fdmt(SizeType nchans,
                                                   SizeType nsamps,
                                                   SizeType valid_nsamps,
                                                   bool flip_chans,
                                                   dmt::Stream stream);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/** Owns the pipeline's device queue and the upload buffer for host RFI. */
class WaterfallBuffer {
public:
    WaterfallBuffer(dmt::Backend backend, int device_id, SizeType capacity);
    ~WaterfallBuffer();
    WaterfallBuffer(WaterfallBuffer&&) noexcept;
    WaterfallBuffer& operator=(WaterfallBuffer&&) noexcept;
    WaterfallBuffer(const WaterfallBuffer&)            = delete;
    WaterfallBuffer& operator=(const WaterfallBuffer&) = delete;
    dmt::Stream stream() const;
    [[nodiscard]] SizeType memory_usage() const noexcept;
    dmt::DeviceSpan<const float> upload(std::span<const float> waterfall);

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

} // namespace frost::pipeline::device
