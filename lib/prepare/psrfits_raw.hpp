#pragma once

// Helpers for inspecting and reading raw search-mode PSRFITS streams without
// breaking the psrio::BlockSource boundary shared across frost.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include <psrio/block_source.hpp>
#include <psrio/formats/psrfits/reader.hpp>
#include <psrio/formats/psrfits/stream.hpp>

#include <frost/common/policies.hpp>

namespace frost::pipeline::detail {

// Cap each pinned host / device raw PSRFITS staging chunk at 64 MiB (128 MiB
// total for the two-slot ping-pong ring). Large enough to saturate BeeGFS and
// PCIe while keeping GPU-run host RSS small.
inline constexpr SizeType kPsrfitsRawChunkBytes = SizeType{64} << 20U;

inline bool is_psrfits_source(const psrio::BlockSource& source) noexcept {
    using psrio::formats::psrfits::SearchFile;
    using psrio::formats::psrfits::SearchStream;
    return source.target<SearchStream>() != nullptr ||
           source.target<SearchFile>() != nullptr;
}

inline std::optional<psrio::formats::psrfits::RawLayout>
psrfits_raw_layout(const psrio::BlockSource& source) {
    using psrio::formats::psrfits::SearchFile;
    using psrio::formats::psrfits::SearchStream;
    if (source.sample_type() != psrio::SampleType::kFloat32) {
        return std::nullopt;
    }
    if (const auto* stream = source.target<SearchStream>()) {
        if (stream->raw_supported()) {
            return stream->raw_layout();
        }
        return std::nullopt;
    }
    if (const auto* file = source.target<SearchFile>()) {
        if (file->raw_supported()) {
            return file->raw_layout();
        }
        return std::nullopt;
    }
    return std::nullopt;
}

inline SizeType
psrfits_raw_chunk_samples(const psrio::formats::psrfits::RawLayout& layout,
                          SizeType block) noexcept {
    if (layout.sample_bytes == 0 || block == 0) {
        return 0;
    }
    const SizeType max_samps = std::max<SizeType>(
        kPsrfitsRawChunkBytes / static_cast<SizeType>(layout.sample_bytes), 1);
    return std::min(block, max_samps);
}

inline SizeType
psrfits_raw_chunk_bytes(const psrio::formats::psrfits::RawLayout& layout,
                        SizeType block) noexcept {
    return psrfits_raw_chunk_samples(layout, block) *
           static_cast<SizeType>(layout.sample_bytes);
}

inline SizeType read_psrfits_raw(psrio::BlockSource& source,
                                 SizeType count,
                                 std::span<std::byte> dest,
                                 psrio::formats::psrfits::RawCalibration& cal) {
    using psrio::formats::psrfits::SearchFile;
    using psrio::formats::psrfits::SearchStream;
    if (auto* stream = source.target<SearchStream>()) {
        return static_cast<SizeType>(stream->read_raw(count, dest, cal));
    }
    if (auto* file = source.target<SearchFile>()) {
        return static_cast<SizeType>(file->read_raw(count, dest, cal));
    }
    throw std::logic_error("read_psrfits_raw: source is not a raw PSRFITS "
                           "SearchStream or SearchFile");
}

} // namespace frost::pipeline::detail
