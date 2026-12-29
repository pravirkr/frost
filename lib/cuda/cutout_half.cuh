#pragma once

// binary16 on the device, for the cutout kernels and their test.

#include <cstdint>
#include <cstring>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/cutout_internal.hpp"

#ifdef FROST_ENABLE_HIP
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

namespace frost::output::cutout {

/** binary16 of a finite float, saturating like half_from_float(). */
__device__ inline uint16_t device_half(float x) {
    constexpr uint32_t kMaxBits = 0x477FE000U; // 65504
    const uint32_t bits         = float_bits(x);
    const uint32_t mag          = bits & 0x7FFFFFFFU;
    const __half h              = __float2half_rn(
        bits_float((bits & 0x80000000U) | (mag > kMaxBits ? kMaxBits : mag)));
    static_assert(sizeof(h) == sizeof(uint16_t));
    uint16_t out = 0;
    memcpy(&out, &h, sizeof(out));
    return out;
}

} // namespace frost::output::cutout
