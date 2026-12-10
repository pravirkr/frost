#pragma once

// Host-facing GPU PSRFITS raw decoder. Kept free of CUDA/HIP headers so
// lib/pipeline/pipeline.cpp compiles identically when FROST_GPU=OFF. The
// implementation lives in lib/cuda/device_psrfits_cuda.cu.

#include <cstddef>
#include <memory>
#include <span>

#include <dmt/common/backend.hpp>
#include <psrio/formats/psrfits/reader.hpp>

#include <frost/common/policies.hpp>

namespace frost::pipeline::device {

/**
 * Streams raw 8- or 16-bit search-mode PSRFITS chunks from pinned host
 * staging onto the device and decodes them directly into a device float32
 * Stokes-I gulp buffer (`[sample][channel]`, with optional channel reversal
 * for `--fswap`).
 *
 * When constructed with `double_buffer == true`, owns a dedicated non-blocking
 * device stream and events so a background reader thread can overlap disk
 * reads, H2D transfers and GPU decode of gulp N+1 with FDMTBoxcar and host
 * clustering of gulp N, synchronising against `DeviceRfi`'s input buffer via
 * `record_rfi_done()` / `wait_rfi_on_decode_stream()`.
 */
class DevicePsrfitsDecoder {
public:
    DevicePsrfitsDecoder(dmt::Backend backend,
                         int device_id,
                         const psrio::formats::psrfits::RawLayout& layout,
                         bool fswap,
                         SizeType max_chunk_samples,
                         bool double_buffer);
    DevicePsrfitsDecoder(const DevicePsrfitsDecoder&)            = delete;
    DevicePsrfitsDecoder& operator=(const DevicePsrfitsDecoder&) = delete;
    DevicePsrfitsDecoder(DevicePsrfitsDecoder&&) noexcept;
    DevicePsrfitsDecoder& operator=(DevicePsrfitsDecoder&&) noexcept;
    ~DevicePsrfitsDecoder();

    /** Selects the decoder's device on the calling host thread (required once
     * on a background reader thread before calling decode methods). */
    void bind_device() const;

    /** Pinned host raw buffer for `slot` (0, or 0/1 when double-buffered). */
    [[nodiscard]] std::span<std::byte> pinned_host(int slot);

    /** Waits until any previous H2D copy from `slot` has completed. */
    void wait_slot(int slot);

    /** Records on `compute_stream` that `DeviceRfi` has finished reading its
     * input buffer for the current gulp. */
    void record_rfi_done(dmt::Stream compute_stream);

    /** Makes the internal decode stream wait for the last `record_rfi_done()`
     * before writing into `DeviceRfi`'s input buffer for the next gulp. */
    void wait_rfi_on_decode_stream();

    /** Uploads `nsamps` raw samples from `pinned_host(slot)` together with
     * `cal` and decodes them directly into `dest` at `sample_offset`. Uses
     * `stream` when non-null, else the internal decode stream. Records the
     * per-slot completion event so `wait_slot(slot)` knows when `slot` may be
     * refilled. */
    void decode_chunk(int slot,
                      SizeType nsamps,
                      const psrio::formats::psrfits::RawCalibration& cal,
                      dmt::DeviceSpan<float> dest,
                      SizeType sample_offset,
                      dmt::Stream stream = {});

    /** Records completion of the current gulp on the internal decode stream. */
    void record_decode_done();

    /** Makes `compute_stream` wait until the last `record_decode_done()`
     * completes. */
    void wait_decode_on_stream(dmt::Stream compute_stream);

    /** Synchronises the internal decode stream (used before teardown). */
    void synchronize_decode_stream();

    [[nodiscard]] SizeType max_chunk_samples() const noexcept;
    [[nodiscard]] SizeType device_bytes() const noexcept;
    [[nodiscard]] SizeType host_pinned_bytes() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline::device
