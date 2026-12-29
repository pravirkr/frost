#pragma once

// Helpers for inspecting and reading raw search-mode PSRFITS streams without
// breaking the psrio::BlockSource boundary shared across frost.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

#include <dmt/common/backend.hpp>
#include <psrio/block_source.hpp>
#include <psrio/formats/psrfits/reader.hpp>
#include <psrio/formats/psrfits/stream.hpp>

#include <frost/common/policies.hpp>

namespace frost::pipeline::detail {

// Cap each pinned host / device raw PSRFITS staging chunk at 64 MiB (128 MiB
// total for the two-slot ping-pong ring). Large enough to saturate BeeGFS and
// PCIe while keeping GPU-run host RSS small.
inline constexpr SizeType kPsrfitsRawChunkBytes = SizeType{64} << 20U;

inline bool is_psrfits_source(const psrio::BlockSource& source) noexcept {
    using psrio::formats::psrfits::SearchStream;
    return source.target<SearchStream>() != nullptr;
}

// Samples to ask of read_block() at a time for a block of `block`. psrio
// decodes a PSRFITS request into a float buffer of the same length before it
// copies it out, so long blocks are read in pieces.
inline SizeType host_read_samples(const psrio::BlockSource& source,
                                  SizeType block) {
    const auto stride = static_cast<SizeType>(source.bytes_per_sample());
    if (!is_psrfits_source(source) || stride == 0) {
        return block;
    }
    return std::min(block,
                    std::max<SizeType>(kPsrfitsRawChunkBytes / stride, 1));
}

// Bytes of that buffer, which psrio holds next to the caller's.
inline SizeType host_read_scratch_bytes(const psrio::BlockSource& source,
                                        SizeType block) {
    return is_psrfits_source(source)
               ? host_read_samples(source, block) *
                     static_cast<SizeType>(source.bytes_per_sample())
               : 0;
}

inline std::optional<psrio::formats::psrfits::RawLayout>
psrfits_raw_layout(const psrio::BlockSource& source) {
    using psrio::formats::psrfits::SearchStream;
    if (source.sample_type() != psrio::SampleType::kFloat32) {
        return std::nullopt;
    }
    const auto* stream = source.target<SearchStream>();
    if (stream == nullptr || !stream->raw_supported()) {
        return std::nullopt;
    }
    return stream->raw_layout();
}

inline SizeType
psrfits_raw_chunk_samples(const psrio::formats::psrfits::RawLayout& layout,
                          SizeType block) noexcept {
    if (layout.sample_bytes == 0 || block == 0) {
        return 0;
    }
    const SizeType max_samps = std::max<SizeType>(
        kPsrfitsRawChunkBytes / static_cast<SizeType>(layout.sample_bytes), 1);
    return std::min(block, max_samps);
}

inline SizeType
psrfits_raw_chunk_bytes(const psrio::formats::psrfits::RawLayout& layout,
                        SizeType block) noexcept {
    return psrfits_raw_chunk_samples(layout, block) *
           static_cast<SizeType>(layout.sample_bytes);
}

// Device calibration staging for one chunk: DAT_SCL and DAT_OFFS per
// (pol, chan), DAT_WTS per chan and one RawSegment per SUBINT row the chunk
// touches (a chunk can start mid-row and cross a file boundary).
inline SizeType
psrfits_raw_calibration_bytes(const psrio::BlockSource& source,
                              const psrio::formats::psrfits::RawLayout& layout,
                              SizeType block) noexcept {
    using psrio::formats::psrfits::SearchStream;
    if (!layout.calibrated) {
        return 0;
    }
    std::uint64_t nsblk = 0;
    if (const auto* stream = source.target<SearchStream>()) {
        nsblk = stream->subint_samples();
    }
    const SizeType chunk = psrfits_raw_chunk_samples(layout, block);
    const SizeType rows =
        (nsblk > 0 ? (chunk + nsblk - 1) / static_cast<SizeType>(nsblk)
                   : chunk) +
        2;
    const SizeType per_row =
        (((2 * layout.npol) + 1) * layout.nchan * sizeof(float)) +
        sizeof(psrio::formats::psrfits::RawSegment);
    return rows * per_row;
}

inline SizeType read_psrfits_raw(psrio::BlockSource& source,
                                 SizeType count,
                                 std::span<std::byte> dest,
                                 psrio::formats::psrfits::RawCalibration& cal) {
    using psrio::formats::psrfits::SearchStream;
    if (auto* stream = source.target<SearchStream>()) {
        return static_cast<SizeType>(stream->read_raw(count, dest, cal));
    }
    throw std::logic_error(
        "read_psrfits_raw: source is not a raw PSRFITS SearchStream");
}

} // namespace frost::pipeline::detail

namespace frost::pipeline::device {

/**
 * Streams raw contiguous time-major 1-, 2-, 4-, 8-, or 16-bit search-mode
 * PSRFITS chunks from pinned host staging onto the device and decodes them
 * directly into a device float32 Stokes-I gulp buffer (`[sample][channel]`).
 * Implemented in lib/cuda/device_psrfits_cuda.cu.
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

    [[nodiscard]] SizeType device_bytes() const noexcept;
    [[nodiscard]] SizeType host_pinned_bytes() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline::device
