#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include <frost/common/policies.hpp>

#include "lib/internal/rfi_shared.hpp"

namespace frost::prepare::rfi::kernels {

// Rows are byte-aligned. Sub-byte samples sit LSB-first within each byte,
// which matches `psrio::DataExtractor`'s LSB-first layout on a
// little-endian host.
template <DataType D> struct Codec {
    static constexpr unsigned kBits = static_cast<unsigned>(bits_of(D));
    static constexpr bool kIsFloat  = is_floating(D);

    static float read(const uint8_t* __restrict__ row, SizeType c) {
        if constexpr (D == DataType::kUInt8) {
            return static_cast<float>(row[c]);
        } else if constexpr (D == DataType::kUInt16) {
            uint16_t v = 0;
            std::memcpy(&v, row + (c * 2), sizeof(v));
            return static_cast<float>(v);
        } else if constexpr (D == DataType::kUInt32) {
            uint32_t v = 0;
            std::memcpy(&v, row + (c * 4), sizeof(v));
            return static_cast<float>(v);
        } else if constexpr (D == DataType::kFloat32) {
            float v = 0.0F;
            std::memcpy(&v, row + (c * 4), sizeof(v));
            return v;
        } else {
            const SizeType bit       = c * kBits;
            constexpr unsigned kMask = (1U << kBits) - 1U;
            return static_cast<float>(
                (static_cast<unsigned>(row[bit >> 3U]) >> (bit & 7U)) & kMask);
        }
    }

    // `v` must already be quantised (see `quantise`).
    static void write(uint8_t* __restrict__ row, SizeType c, float v) {
        if constexpr (D == DataType::kUInt8) {
            row[c] = static_cast<uint8_t>(v);
        } else if constexpr (D == DataType::kUInt16) {
            const auto raw = static_cast<uint16_t>(v);
            std::memcpy(row + (c * 2), &raw, sizeof(raw));
        } else if constexpr (D == DataType::kUInt32) {
            const auto raw = static_cast<uint32_t>(v);
            std::memcpy(row + (c * 4), &raw, sizeof(raw));
        } else if constexpr (D == DataType::kFloat32) {
            std::memcpy(row + (c * 4), &v, sizeof(v));
        } else {
            const SizeType bit       = c * kBits;
            constexpr unsigned kMask = (1U << kBits) - 1U;
            const unsigned shift     = bit & 7U;
            auto& byte               = row[bit >> 3U];
            byte                     = static_cast<uint8_t>(
                (byte & ~(kMask << shift)) |
                ((static_cast<unsigned>(v) & kMask) << shift));
        }
    }

    // Bit-exact copy of sample `c` from `src` to `dst`.
    static void copy(const uint8_t* __restrict__ src,
                     uint8_t* __restrict__ dst,
                     SizeType c) {
        if constexpr (kBits >= 8) {
            constexpr SizeType kBytes = kBits / 8;
            std::memcpy(dst + (c * kBytes), src + (c * kBytes), kBytes);
        } else {
            write(dst, c, read(src, c));
        }
    }

    static void unpack(const uint8_t* __restrict__ row,
                       SizeType c0,
                       SizeType n,
                       float* __restrict__ out) {
        for (SizeType i = 0; i < n; ++i) {
            out[i] = read(row, c0 + i);
        }
    }

    // Largest float that still converts to a representable sample.
    static float max_value() {
        if constexpr (kIsFloat) {
            return std::numeric_limits<float>::max();
        } else if constexpr (kBits < 32) {
            return static_cast<float>((1U << kBits) - 1U);
        } else {
            // 2^32 - 1 rounds up to 2^32 in float.
            constexpr auto kMax =
                static_cast<double>((uint64_t{1} << kBits) - 1U);
            return std::nextafter(static_cast<float>(kMax + 1.0), 0.0F);
        }
    }

    static float quantise(float v) {
        if constexpr (kIsFloat) {
            return v;
        } else {
            return std::clamp(std::nearbyint(v), 0.0F, max_value());
        }
    }
};

/** Calls `f(Codec<D>{})` for the runtime `dtype`. */
template <typename F> decltype(auto) dispatch(DataType dtype, F&& f) {
    switch (dtype) {
    case DataType::kUInt1:
        return std::forward<F>(f)(Codec<DataType::kUInt1>{});
    case DataType::kUInt2:
        return std::forward<F>(f)(Codec<DataType::kUInt2>{});
    case DataType::kUInt4:
        return std::forward<F>(f)(Codec<DataType::kUInt4>{});
    case DataType::kUInt8:
        return std::forward<F>(f)(Codec<DataType::kUInt8>{});
    case DataType::kUInt16:
        return std::forward<F>(f)(Codec<DataType::kUInt16>{});
    case DataType::kUInt32:
        return std::forward<F>(f)(Codec<DataType::kUInt32>{});
    case DataType::kFloat32:
        break;
    }
    return std::forward<F>(f)(Codec<DataType::kFloat32>{});
}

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

template <Arithmetic T> constexpr T median3(T a, T b, T c) noexcept {
    return a < b ? (b < c ? b : (a < c ? c : a))
                 : (a < c ? a : (b < c ? c : b));
}

template <Arithmetic T> constexpr T median5(T a, T b, T c, T d, T e) noexcept {
    const auto f = std::max(std::min(a, b), std::min(c, d));
    const auto g = std::min(std::max(a, b), std::max(c, d));
    return median3(e, f, g);
}

} // namespace frost::prepare::rfi::kernels

namespace frost::prepare::rfi::detail {

// The remedian median/MAD seed is refined by sigma clipping: on integer
// data with an rms of a few counts the MAD is itself quantised and can be
// ~30% off, which would turn a 5-sigma threshold into ~3.7 sigma. Returns
// false for a channel with no variance at all. When the clipped samples are
// all equal (a channel railed at one code but for rare excursions), the
// last estimate with spread is kept: their centred sum of squares is only
// rounding residue, and a scale of ~1e-16 would blow any sample that is
// later copied into the window up to ~1e16.
constexpr double kClipSigma   = 4.5;
constexpr int kClipIterations = 2;

inline bool refine_bandpass(
    const float* v, SizeType m, SizeType stride, float& loc, float& scale) {
    float lo = v[0];
    float hi = v[0];
    for (SizeType i = 1; i < m; ++i) {
        lo = std::min(lo, v[i * stride]);
        hi = std::max(hi, v[i * stride]);
    }
    if (!(hi > lo)) {
        loc   = lo;
        scale = 0.0F;
        return false;
    }
    double centre = loc;
    double s      = scale;
    if (!(s > 0.0)) {
        double mean = 0.0;
        for (SizeType i = 0; i < m; ++i) {
            mean += v[i * stride];
        }
        mean /= static_cast<double>(m);
        double ss = 0.0;
        for (SizeType i = 0; i < m; ++i) {
            ss += (v[i * stride] - mean) * (v[i * stride] - mean);
        }
        s = std::sqrt(ss / static_cast<double>(m));
    }
    for (int it = 0; it < kClipIterations; ++it) {
        const double cut = kClipSigma * s;
        double count     = 0.0;
        double sum       = 0.0;
        float kept_lo    = 0.0F;
        float kept_hi    = 0.0F;
        for (SizeType i = 0; i < m; ++i) {
            const double d = v[i * stride] - centre;
            if (std::abs(d) <= cut) {
                kept_lo = count == 0.0 ? v[i * stride]
                                       : std::min(kept_lo, v[i * stride]);
                kept_hi = count == 0.0 ? v[i * stride]
                                       : std::max(kept_hi, v[i * stride]);
                count += 1.0;
                sum += d;
            }
        }
        if (count < 2.0 || !(kept_hi > kept_lo)) {
            break;
        }
        const double shift = sum / count;
        double ss          = 0.0;
        for (SizeType i = 0; i < m; ++i) {
            const double d = v[i * stride] - centre;
            if (std::abs(d) <= cut) {
                ss += (d - shift) * (d - shift);
            }
        }
        const double clipped = std::sqrt(ss / count);
        if (!(clipped > 0.0)) {
            break;
        }
        centre += shift;
        s = clipped;
    }
    loc   = static_cast<float>(centre);
    scale = static_cast<float>(s);
    return true;
}

} // namespace frost::prepare::rfi::detail
