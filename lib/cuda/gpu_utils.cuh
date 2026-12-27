#pragma once

// Included only from device translation units (lib/cuda/*.cu and the GPU
// tests), in place of <cuda_runtime.h>. Host .cpp files and public headers
// stay free of the CUDA/HIP toolkits.
//
// One GPU source serves CUDA and HIP: it uses the CUDA names, and a HIP build
// (FROST_ENABLE_HIP, compiled by hip-clang) maps the ones below onto HIP. No
// CUDA header is ever included there, so the macros cannot collide with the
// real CUDA API. Only the names in use are mapped: add a line when a new one
// is needed. Kernel-side syntax (__global__, <<<>>>, threadIdx,
// __syncthreads, __restrict__) is the same in both languages.

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <dmt/common/backend.hpp>
#include <thrust/device_vector.h>

// After Thrust, which must not see the macros.
#if defined(FROST_ENABLE_HIP)

#include <hip/hip_runtime.h>

// Runtime: types and constants
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaHostAllocDefault hipHostMallocDefault

// Runtime: functions
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaMemGetInfo hipMemGetInfo
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize

#else // CUDA

#include <cuda_runtime.h>

#endif

#define FROST_CUDA_CHECK(expr)                                                 \
    do {                                                                       \
        const cudaError_t frost_cuda_status = (expr);                          \
        if (frost_cuda_status != cudaSuccess) {                                \
            throw std::runtime_error(std::string("GPU error: ") +              \
                                     cudaGetErrorString(frost_cuda_status));   \
        }                                                                      \
    } while (0)

namespace frost::gpu {

/** The one GPU backend this build has. */
inline constexpr dmt::Backend kBackend =
#ifdef FROST_ENABLE_HIP
    dmt::Backend::kHIP;
#else
    dmt::Backend::kCUDA;
#endif

template <typename T> using DeviceVector = thrust::device_vector<T>;

template <typename T> T* raw(DeviceVector<T>& vec) {
    return thrust::raw_pointer_cast(vec.data());
}
template <typename T> const T* raw(const DeviceVector<T>& vec) {
    return thrust::raw_pointer_cast(vec.data());
}

/** Grows `vec` to at least `n` elements. */
template <typename T> void fit(DeviceVector<T>& vec, std::size_t n) {
    if (vec.size() < n) {
        vec.resize(n);
    }
}

/** Page-locked host memory, so copies to the device run asynchronously. */
template <typename T> struct PinnedBuffer {
    explicit PinnedBuffer(std::size_t n) : size(n) {
        if (n > 0) {
            void* memory = nullptr;
            FROST_CUDA_CHECK(
                cudaHostAlloc(&memory, n * sizeof(T), cudaHostAllocDefault));
            data = static_cast<T*>(memory);
        }
    }
    PinnedBuffer(const PinnedBuffer&)            = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          size(std::exchange(other.size, 0)) {}
    PinnedBuffer& operator=(PinnedBuffer&&) = delete;
    ~PinnedBuffer() {
        if (data != nullptr) {
            cudaFreeHost(data);
        }
    }

    T* data          = nullptr;
    std::size_t size = 0;
};

} // namespace frost::gpu
