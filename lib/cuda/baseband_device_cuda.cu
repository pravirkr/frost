#include <stdexcept>
#include <vector>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/device.hpp"

namespace frost::pipeline::device {

class BasebandUpload::Impl {
public:
    Impl(dmt::Backend backend,
         int device_id,
         std::span<const SizeType> group_bytes)
        : device{backend, device_id} {
        if (backend != gpu::kBackend)
            throw std::invalid_argument("unavailable GPU backend");
        FROST_CUDA_CHECK(cudaSetDevice(device_id));
        host.reserve(group_bytes.size());
        dev.reserve(group_bytes.size());
        for (const auto bytes : group_bytes) {
            host.emplace_back(bytes);
            dev.emplace_back(bytes);
            views.emplace_back(gpu::raw(dev.back()), bytes, device);
            total += bytes;
        }
    }

    dmt::Device device;
    std::vector<gpu::PinnedBuffer<std::uint8_t>> host;
    std::vector<gpu::DeviceVector<std::uint8_t>> dev;
    std::vector<dmt::DeviceSpan<const std::uint8_t>> views;
    SizeType total = 0;
};

BasebandUpload::BasebandUpload(dmt::Backend backend,
                               int device_id,
                               std::span<const SizeType> group_bytes)
    : m_impl(std::make_unique<Impl>(backend, device_id, group_bytes)) {}
BasebandUpload::BasebandUpload(BasebandUpload&&) noexcept            = default;
BasebandUpload& BasebandUpload::operator=(BasebandUpload&&) noexcept = default;
BasebandUpload::~BasebandUpload()                                    = default;

std::span<std::uint8_t> BasebandUpload::host(SizeType group) {
    auto& buffer = m_impl->host.at(group);
    return {buffer.data, buffer.size};
}

std::span<const dmt::DeviceSpan<const std::uint8_t>>
BasebandUpload::upload(dmt::Stream stream) {
    if (stream.native == nullptr)
        throw std::invalid_argument(
            "baseband upload needs the pipeline's explicit stream");
    auto* queue = static_cast<cudaStream_t>(stream.native);
    for (std::size_t g = 0; g < m_impl->host.size(); ++g) {
        const auto& pinned = m_impl->host[g];
        FROST_CUDA_CHECK(cudaMemcpyAsync(gpu::raw(m_impl->dev[g]), pinned.data,
                                         pinned.size, cudaMemcpyHostToDevice,
                                         queue));
    }
    return m_impl->views;
}

SizeType BasebandUpload::device_bytes() const noexcept { return m_impl->total; }

class DeviceFloats::Impl {
public:
    Impl(dmt::Backend backend, int device_id, SizeType count)
        : device{backend, device_id} {
        if (backend != gpu::kBackend)
            throw std::invalid_argument("unavailable GPU backend");
        FROST_CUDA_CHECK(cudaSetDevice(device_id));
        dev.resize(count);
    }

    dmt::Device device;
    gpu::DeviceVector<float> dev;
};

DeviceFloats::DeviceFloats(dmt::Backend backend, int device_id, SizeType count)
    : m_impl(std::make_unique<Impl>(backend, device_id, count)) {}
DeviceFloats::DeviceFloats(DeviceFloats&&) noexcept            = default;
DeviceFloats& DeviceFloats::operator=(DeviceFloats&&) noexcept = default;
DeviceFloats::~DeviceFloats()                                  = default;

dmt::DeviceSpan<float> DeviceFloats::device() {
    return {gpu::raw(m_impl->dev), m_impl->dev.size(), m_impl->device};
}

void DeviceFloats::download(std::span<float> host, dmt::Stream stream) {
    if (stream.native == nullptr)
        throw std::invalid_argument(
            "baseband download needs the pipeline's explicit stream");
    if (host.size() > m_impl->dev.size())
        throw std::invalid_argument("baseband download larger than buffer");
    auto* queue = static_cast<cudaStream_t>(stream.native);
    FROST_CUDA_CHECK(cudaMemcpyAsync(host.data(), gpu::raw(m_impl->dev),
                                     host.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, queue));
    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
}

} // namespace frost::pipeline::device
