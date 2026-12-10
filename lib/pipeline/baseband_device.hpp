#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <dmt/common/backend.hpp>

#include <frost/common/policies.hpp>

namespace frost::pipeline::device {

/**
 * Pinned host staging and device copies of one baseband search block, one
 * buffer per subband group. The host fills `host(g)`; `upload()` copies
 * every group to the device on the caller's stream and returns the device
 * views CohFDMTBoxcar reads. The engine returns only once the block is
 * searched, so the staging may be refilled after its call.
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
