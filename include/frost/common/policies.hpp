#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <psrio/common/types.hpp>

namespace frost {

// Basic Type Definitions
using SizeType  = std::size_t;    // Common size type
using IndexType = std::ptrdiff_t; // Common index type (for signed indexing)

/**
 * @enum DataType
 * @brief Sample storage type for a single channel/polarisation value,
 * covering every bit depth the packed formats (sigproc, GUPPI RAW, ...) and
 * the dedispersion boundary need to describe.
 */
enum class DataType : uint8_t {
    kUInt1,
    kUInt2,
    kUInt4,
    kUInt8,
    kUInt16,
    kUInt32,
    kFloat32,
};

/** Number of bits a single sample of `dtype` occupies. */
constexpr int bits_of(DataType dtype) noexcept {
    switch (dtype) {
    case DataType::kUInt1:
        return 1;
    case DataType::kUInt2:
        return 2;
    case DataType::kUInt4:
        return 4;
    case DataType::kUInt8:
        return 8;
    case DataType::kUInt16:
        return 16;
    case DataType::kUInt32:
    case DataType::kFloat32:
        return 32;
    }
    return 0;
}

constexpr bool is_floating(DataType dtype) noexcept {
    return dtype == DataType::kFloat32;
}

/**
 * Maps a psrio intensity sample type onto the dtype the search path
 * unpacks. Signed intensity types have no `DataType`.
 */
inline DataType to_data_type(psrio::SampleType type) {
    switch (type) {
    case psrio::SampleType::kUInt1:
        return DataType::kUInt1;
    case psrio::SampleType::kUInt2:
        return DataType::kUInt2;
    case psrio::SampleType::kUInt4:
        return DataType::kUInt4;
    case psrio::SampleType::kUInt8:
        return DataType::kUInt8;
    case psrio::SampleType::kUInt16:
        return DataType::kUInt16;
    case psrio::SampleType::kUInt32:
        return DataType::kUInt32;
    case psrio::SampleType::kFloat32:
        return DataType::kFloat32;
    case psrio::SampleType::kInt8:
        throw std::invalid_argument(
            "frost: signed 8-bit intensity is not supported");
    case psrio::SampleType::kInt16:
        throw std::invalid_argument(
            "frost: signed 16-bit intensity is not supported");
    }
    throw std::invalid_argument("frost: unsupported sample type");
}

} // namespace frost
