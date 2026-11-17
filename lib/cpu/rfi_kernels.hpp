#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

#include <frost/common/policies.hpp>

#include "lib/prepare/rfi_decisions.hpp"
#include "lib/prepare/sample_codec.hpp"

namespace frost::prepare::rfi::kernels {

constexpr uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

constexpr uint64_t
hash(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e) {
    return splitmix64(
        splitmix64(splitmix64(splitmix64(splitmix64(a) ^ b) ^ c) ^ d) ^ e);
}

/** Uniform integer in [lo, hi]. */
constexpr SizeType uniform_index(uint64_t h, SizeType lo, SizeType hi) {
    return lo + static_cast<SizeType>(h % static_cast<uint64_t>(hi - lo + 1));
}

/** Uniform double in (0, 1). */
constexpr double uniform_open(uint64_t h) {
    return (static_cast<double>(h >> 11U) + 0.5) * 0x1.0p-53;
}

/** Standard normal deviate (Box-Muller). */
inline float normal(uint64_t h) {
    constexpr double kTwoPi = 6.283185307179586;
    const double u1         = uniform_open(h);
    const double u2         = uniform_open(splitmix64(h));
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(kTwoPi * u2));
}

/** numpy-style (linear interpolation) quantile of ascending `sorted`. */
inline double quantile_sorted(std::span<const double> sorted, double q) {
    const double h  = static_cast<double>(sorted.size() - 1) * q;
    const auto lo   = static_cast<SizeType>(h);
    const auto hi   = std::min(lo + 1, sorted.size() - 1);
    const double fr = h - static_cast<double>(lo);
    return sorted[lo] + (fr * (sorted[hi] - sorted[lo]));
}

} // namespace frost::prepare::rfi::kernels
