#include "lib/pipeline/baseband_device.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

#include "lib/cuda/gpu_utils.cuh"

namespace frost::pipeline::device {

namespace {

constexpr dmt::Backend kGpuBackend =
#ifdef FROST_ENABLE_HIP
    dmt::Backend::kHIP;
#else
    dmt::Backend::kCUDA;
#endif

// Page-locked host memory, so the copy to the device runs asynchronously.
struct PinnedBytes {
    explicit PinnedBytes(SizeType n) : size(n) {
        if (n > 0) {
            void* raw = nullptr;
            FROST_CUDA_CHECK(cudaHostAlloc(&raw, n, cudaHostAllocDefault));
            data = static_cast<std::uint8_t*>(raw);
        }
    }
    PinnedBytes(const PinnedBytes&)            = delete;
    PinnedBytes& operator=(const PinnedBytes&) = delete;
    PinnedBytes(PinnedBytes&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          size(std::exchange(other.size, 0)) {}
    PinnedBytes& operator=(PinnedBytes&&) = delete;
    ~PinnedBytes() {
        if (data != nullptr)
            cudaFreeHost(data);
    }
    std::uint8_t* data = nullptr;
    SizeType size      = 0;
};

} // namespace

class BasebandUpload::Impl {
public:
    Impl(dmt::Backend backend,
         int device_id,
         std::span<const SizeType> group_bytes)
        : device{backend, device_id} {
        if (backend != kGpuBackend)
            throw std::invalid_argument("unavailable GPU backend");
        FROST_CUDA_CHECK(cudaSetDevice(device_id));
        host.reserve(group_bytes.size());
        dev.reserve(group_bytes.size());
        for (const auto bytes : group_bytes) {
            host.emplace_back(bytes);
            dev.emplace_back(bytes);
            total += bytes;
        }
        views.resize(group_bytes.size());
    }

    dmt::Device device;
    std::vector<PinnedBytes> host;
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
        auto* dst        = thrust::raw_pointer_cast(m_impl->dev[g].data());
        const auto bytes = m_impl->host[g].size;
        FROST_CUDA_CHECK(cudaMemcpyAsync(dst, m_impl->host[g].data, bytes,
                                         cudaMemcpyHostToDevice, queue));
        m_impl->views[g] =
            dmt::DeviceSpan<const std::uint8_t>(dst, bytes, m_impl->device);
    }
    return m_impl->views;
}

SizeType BasebandUpload::device_bytes() const noexcept { return m_impl->total; }

class DeviceFloats::Impl {
public:
    Impl(dmt::Backend backend, int device_id, SizeType count)
        : device{backend, device_id} {
        if (backend != kGpuBackend)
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
    return {thrust::raw_pointer_cast(m_impl->dev.data()), m_impl->dev.size(),
            m_impl->device};
}

void DeviceFloats::download(std::span<float> host, dmt::Stream stream) {
    if (stream.native == nullptr)
        throw std::invalid_argument(
            "baseband download needs the pipeline's explicit stream");
    if (host.size() > m_impl->dev.size())
        throw std::invalid_argument("baseband download larger than buffer");
    auto* queue = static_cast<cudaStream_t>(stream.native);
    FROST_CUDA_CHECK(cudaMemcpyAsync(
        host.data(), thrust::raw_pointer_cast(m_impl->dev.data()),
        host.size() * sizeof(float), cudaMemcpyDeviceToHost, queue));
    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
}

SizeType DeviceFloats::device_bytes() const noexcept {
    return m_impl->dev.size() * sizeof(float);
}

} // namespace frost::pipeline::device
