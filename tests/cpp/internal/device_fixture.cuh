#pragma once

// What every GPU test starts from.

#include <dmt/common/backend.hpp>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/device.hpp"

namespace frost::test {

// A missing device is a skip; any other CUDA/HIP failure must fail the test.
inline bool have_device() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/** A stream of device 0, released when a test leaves early too. */
class Queue {
public:
    // NOLINTNEXTLINE(google-explicit-constructor)
    operator cudaStream_t() const {
        return static_cast<cudaStream_t>(m_queue.stream().native);
    }

private:
    pipeline::device::DeviceQueue m_queue{gpu::kBackend, 0};
};

} // namespace frost::test
