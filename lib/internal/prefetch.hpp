#pragma once

// Input validation and synchronous / double-buffered background prefetch
// readers for intensity gulps, raw GPU PSRFITS, and baseband chunks.
// Implemented in lib/pipeline/input.cpp.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <dmt/common/backend.hpp>
#include <psrio/baseband.hpp>
#include <psrio/block_source.hpp>

#include <frost/common/policies.hpp>

namespace psrio::formats::psrfits {
struct RawLayout;
} // namespace psrio::formats::psrfits

namespace frost::pipeline {

// Validates that an intensity BlockSource has one IF, nonzero channels in
// stored order, and a supported sample type. Called by open_input() and
// Pipeline (for sources that bypass open_input, such as MemoryBlock).
void require_searchable(const psrio::BlockSource& source);

// Recorded channel and band order for baseband reads: dmt reads descending
// subbands directly, so nothing is reversed on the host.
inline constexpr psrio::VoltageRead kRecorded{
    .order               = psrio::VoltageOrder::kFreqMajor,
    .frequency_ascending = false,
};

namespace detail {
// Whether reading `source` calls libhdf5 (see lib/internal/hdf5_lock.hpp).
bool is_hdf5_source(const psrio::BlockSource& source) noexcept;
} // namespace detail

// One beam, one raw buffer (two with async prefetch). The reader thread fills
// the idle buffer while the caller searches the other. `starts`, when not
// empty, lists the first sample of every block to read, ascending; the source
// seeks over the gaps.
class GulpPrefetch {
public:
    struct Gulp {
        uint8_t* data  = nullptr;
        SizeType nread = 0;
    };

    GulpPrefetch(psrio::BlockSource& source,
                 SizeType block,
                 SizeType stride,
                 bool async,
                 int threads,
                 std::vector<SizeType> starts = {});
    GulpPrefetch(const GulpPrefetch&)            = delete;
    GulpPrefetch& operator=(const GulpPrefetch&) = delete;
    GulpPrefetch(GulpPrefetch&&) noexcept;
    GulpPrefetch& operator=(GulpPrefetch&&) noexcept;
    ~GulpPrefetch();

    Gulp next();
    [[nodiscard]] double read_seconds() const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

// Double-buffered baseband chunk reader: when `async` is true, one reader
// thread fills the idle buffer while the caller analyses RFI and searches.
class BasebandPrefetch {
public:
    struct Chunk {
        std::span<const std::vector<std::byte>> groups;
        SizeType nread = 0;
    };

    BasebandPrefetch(psrio::BasebandSource& source,
                     std::span<const std::uint64_t> groups,
                     SizeType chunk,
                     SizeType slot_bytes,
                     bool async);
    BasebandPrefetch(const BasebandPrefetch&)            = delete;
    BasebandPrefetch& operator=(const BasebandPrefetch&) = delete;
    BasebandPrefetch(BasebandPrefetch&&) noexcept;
    BasebandPrefetch& operator=(BasebandPrefetch&&) noexcept;
    ~BasebandPrefetch();

    Chunk next();
    void shutdown();
    [[nodiscard]] double read_seconds() const;
    [[nodiscard]] SizeType bytes() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

// Streams raw 1-, 2-, 4-, 8-, or 16-bit search-mode PSRFITS chunks through a
// small pinned host ring straight into DeviceRfi's float32 device input buffer.
// With `async == true`, a single reader thread overlaps disk reads, H2D
// transfers and GPU decode of gulp N+1 with FDMTBoxcar and host clustering of
// gulp N. `starts` is as for GulpPrefetch. Defined only in GPU builds.
class RawPsrfitsPrefetch {
public:
    RawPsrfitsPrefetch(psrio::BlockSource& source,
                       dmt::Backend backend,
                       int device_id,
                       const psrio::formats::psrfits::RawLayout& layout,
                       SizeType block,
                       dmt::DeviceSpan<float> dest,
                       bool async,
                       std::vector<SizeType> starts = {});
    RawPsrfitsPrefetch(const RawPsrfitsPrefetch&)            = delete;
    RawPsrfitsPrefetch& operator=(const RawPsrfitsPrefetch&) = delete;
    RawPsrfitsPrefetch(RawPsrfitsPrefetch&&) noexcept;
    RawPsrfitsPrefetch& operator=(RawPsrfitsPrefetch&&) noexcept;
    ~RawPsrfitsPrefetch();

    SizeType take(dmt::Stream compute_stream);
    void prefetch_next(dmt::Stream compute_stream);
    [[nodiscard]] double read_seconds() const;
    [[nodiscard]] SizeType device_bytes() const noexcept;
    [[nodiscard]] SizeType host_pinned_bytes() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline
