#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

#include <frost/common/policies.hpp>

namespace frost::prepare::rfi::kernels {

// Rows are byte-aligned. Sub-byte samples sit LSB-first within each byte,
// which matches `psrio::DataExtractor`'s LSB-first layout on a
// little-endian host.
template <DataType D> struct Codec {
    static constexpr unsigned kBits = static_cast<unsigned>(bits_of(D));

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

    static void unpack(const uint8_t* __restrict__ row,
                       SizeType n,
                       float* __restrict__ out) {
        for (SizeType i = 0; i < n; ++i) {
            out[i] = read(row, i);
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

/** numpy-style (linear interpolation) quantile of ascending `sorted`. */
inline double quantile_sorted(std::span<const double> sorted, double q) {
    const double h  = static_cast<double>(sorted.size() - 1) * q;
    const auto lo   = static_cast<SizeType>(h);
    const auto hi   = std::min(lo + 1, sorted.size() - 1);
    const double fr = h - static_cast<double>(lo);
    return sorted[lo] + (fr * (sorted[hi] - sorted[lo]));
}

} // namespace frost::prepare::rfi::kernels
