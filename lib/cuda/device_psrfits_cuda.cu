// GPU PSRFITS raw decoder (CUDA and HIP via gpu_compat.cuh).
// Mirrors psrio::formats::psrfits::decode_raw() (reader.hpp) with optional
// channel reversal for --fswap, writing float32 Stokes I directly into
// DeviceRfi's device input buffer.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/psrfits_raw.hpp"

namespace frost::pipeline::device {

namespace {

constexpr dmt::Backend kGpuBackend =
#ifdef FROST_ENABLE_HIP
    dmt::Backend::kHIP;
#else
    dmt::Backend::kCUDA;
#endif

constexpr int kDecodeThreads = 128;

struct PinnedHostBytes {
    PinnedHostBytes() = default;
    explicit PinnedHostBytes(SizeType n) : size(n) {
        if (n > 0) {
            void* raw = nullptr;
            FROST_CUDA_CHECK(cudaHostAlloc(&raw, n, cudaHostAllocDefault));
            data = static_cast<std::byte*>(raw);
        }
    }
    PinnedHostBytes(const PinnedHostBytes&)            = delete;
    PinnedHostBytes& operator=(const PinnedHostBytes&) = delete;
    PinnedHostBytes(PinnedHostBytes&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          size(std::exchange(other.size, 0)) {}
    PinnedHostBytes& operator=(PinnedHostBytes&&) = delete;
    ~PinnedHostBytes() {
        if (data != nullptr) {
            cudaFreeHost(data);
        }
    }

    std::byte* data = nullptr;
    SizeType size   = 0;
};

template <typename T> void fit_vec(gpu::DeviceVector<T>& vec, std::size_t n) {
    if (vec.size() < n) {
        vec.resize(n);
    }
}

using RawSegment = psrio::formats::psrfits::RawSegment;
static_assert(std::is_trivially_copyable_v<RawSegment>);

struct DecodeParams {
    const uint8_t* raw;
    const RawSegment* segments;
    const float* scales;
    const float* offsets;
    const float* weights;
    float* out;
    int nseg;
    int nchan;
    int npol;
    int pol0;
    size_t sample_bytes;
    float zero;
    int nbits;
    int sum;
    int signint;
    int little_endian;
    int calibrated;
    int fswap;
};

__device__ inline int
find_segment(const RawSegment* segments, int nseg, uint64_t sample) {
    int lo = 0;
    int hi = nseg - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) / 2);
        if (segments[mid].first <= sample) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

__device__ inline float load_u8(const uint8_t* ptr, int c, int signint) {
    const uint8_t b = ptr[c];
    return signint != 0 ? static_cast<float>(static_cast<int8_t>(b))
                        : static_cast<float>(b);
}

__device__ inline float load_i16(const uint8_t* ptr, int c, int little_endian) {
    const size_t off  = static_cast<size_t>(c) * 2U;
    const unsigned b0 = ptr[off];
    const unsigned b1 = ptr[off + 1U];
    const uint16_t u  = little_endian != 0
                            ? static_cast<uint16_t>(b0 | (b1 << 8U))
                            : static_cast<uint16_t>((b0 << 8U) | b1);
    return static_cast<float>(static_cast<int16_t>(u));
}

// One block column (blockIdx.x) per time sample, threads along channels so
// raw loads, calibration loads and float writes are coalesced and the
// segment lookup is uniform across every warp.
__global__ void decode_psrfits_kernel(DecodeParams p) {
    const int s = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>((blockIdx.y * blockDim.x) + threadIdx.x);
    if (c >= p.nchan) {
        return;
    }
    const size_t bytes_per_val = static_cast<size_t>(p.nbits / 8);
    const size_t chan_bytes    = static_cast<size_t>(p.nchan) * bytes_per_val;
    const uint8_t* first  = p.raw + (static_cast<size_t>(s) * p.sample_bytes) +
                            (static_cast<size_t>(p.pol0) * chan_bytes);
    const uint8_t* second = first + chan_bytes;

    float v0 = 0.0F;
    float v1 = 0.0F;
    if (p.nbits == 8) {
        v0 = load_u8(first, c, p.signint);
        if (p.sum != 0) {
            v1 = load_u8(second, c, p.signint);
        }
    } else {
        v0 = load_i16(first, c, p.little_endian);
        if (p.sum != 0) {
            v1 = load_i16(second, c, p.little_endian);
        }
    }

    float value = 0.0F;
    if (p.calibrated != 0) {
        const int seg =
            find_segment(p.segments, p.nseg, static_cast<uint64_t>(s));
        const size_t nchan_sz = static_cast<size_t>(p.nchan);
        const size_t per_row  = static_cast<size_t>(p.npol) * nchan_sz;
        const size_t base     = static_cast<size_t>(seg) * per_row;
        const size_t i0 = base + (static_cast<size_t>(p.pol0) * nchan_sz) +
                          static_cast<size_t>(c);
        const float z0  = p.nbits == 8 ? (v0 - p.zero) : v0;
        value           = (z0 * p.scales[i0]) + p.offsets[i0];
        if (p.sum != 0) {
            const size_t i1 = base +
                              (static_cast<size_t>(p.pol0 + 1) * nchan_sz) +
                              static_cast<size_t>(c);
            const float z1  = p.nbits == 8 ? (v1 - p.zero) : v1;
            value += (z1 * p.scales[i1]) + p.offsets[i1];
        }
        value *= p.weights[(static_cast<size_t>(seg) * nchan_sz) +
                           static_cast<size_t>(c)];
    } else {
        value = p.sum != 0 ? (v0 + v1) : v0;
    }

    const int out_c                   = p.fswap != 0 ? (p.nchan - 1 - c) : c;
    p.out[(static_cast<size_t>(s) * static_cast<size_t>(p.nchan)) +
          static_cast<size_t>(out_c)] = value;
}

} // namespace

class DevicePsrfitsDecoder::Impl {
public:
    Impl(dmt::Backend backend,
         int device_id,
         const psrio::formats::psrfits::RawLayout& layout,
         bool fswap,
         SizeType max_chunk_samples,
         bool double_buffer)
        : m_device_id(device_id),
          m_layout(layout),
          m_fswap(fswap),
          m_max_chunk_samples(max_chunk_samples),
          m_slots(double_buffer ? 2 : 1) {
        if (backend != kGpuBackend) {
            throw std::invalid_argument("DevicePsrfitsDecoder: unavailable GPU "
                                        "backend");
        }
        if (device_id < 0) {
            throw std::invalid_argument("DevicePsrfitsDecoder: device_id < 0");
        }
        if ((layout.nbits != 8 && layout.nbits != 16) || layout.nchan == 0 ||
            layout.npol == 0 || layout.pol0 >= layout.npol ||
            (layout.sum && layout.pol0 + 1U >= layout.npol) ||
            layout.sample_bytes !=
                layout.npol * layout.nchan *
                    static_cast<std::uint64_t>(layout.nbits / 8)) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: invalid PSRFITS RawLayout");
        }
        if (max_chunk_samples == 0) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: max_chunk_samples must be > 0");
        }
        if (layout.nchan >
                static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
            layout.npol >
                static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: layout dimensions exceed int");
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
        const SizeType chunk_bytes =
            m_max_chunk_samples * static_cast<SizeType>(m_layout.sample_bytes);
        m_host_slots.reserve(static_cast<std::size_t>(m_slots));
        for (int s = 0; s < m_slots; ++s) {
            m_host_slots.emplace_back(chunk_bytes);
        }
        m_dev_raw.resize(chunk_bytes);
        try {
            FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&m_decode_stream,
                                                       cudaStreamNonBlocking));
            for (int s = 0; s < m_slots; ++s) {
                FROST_CUDA_CHECK(cudaEventCreateWithFlags(
                    &m_slot_free[s], cudaEventDisableTiming));
            }
            FROST_CUDA_CHECK(cudaEventCreateWithFlags(&m_decode_done,
                                                      cudaEventDisableTiming));
            FROST_CUDA_CHECK(
                cudaEventCreateWithFlags(&m_rfi_done, cudaEventDisableTiming));
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // Destroys the stream and events created so far; safe on a partially
    // constructed decoder and never throws.
    void release() noexcept {
        cudaSetDevice(m_device_id);
        if (m_decode_stream != nullptr) {
            cudaStreamSynchronize(m_decode_stream);
            cudaStreamDestroy(m_decode_stream);
        }
        for (int s = 0; s < m_slots; ++s) {
            if (m_slot_free[s] != nullptr) {
                // The caller's stream may still be copying from the slot.
                if (m_slot_recorded[s]) {
                    cudaEventSynchronize(m_slot_free[s]);
                    m_slot_recorded[s] = false;
                }
                cudaEventDestroy(m_slot_free[s]);
            }
        }
        if (m_decode_done != nullptr) {
            cudaEventDestroy(m_decode_done);
        }
        if (m_rfi_done != nullptr) {
            cudaEventDestroy(m_rfi_done);
        }
        m_decode_stream = nullptr;
        m_decode_done   = nullptr;
        m_rfi_done      = nullptr;
        for (int s = 0; s < m_slots; ++s) {
            m_slot_free[s] = nullptr;
        }
    }

    void bind_device() const { FROST_CUDA_CHECK(cudaSetDevice(m_device_id)); }

    std::span<std::byte> pinned_host(int slot) {
        if (slot < 0 || slot >= m_slots) {
            throw std::out_of_range("DevicePsrfitsDecoder: invalid slot");
        }
        auto& buf = m_host_slots[static_cast<std::size_t>(slot)];
        return {buf.data, buf.size};
    }

    void wait_slot(int slot) {
        if (slot < 0 || slot >= m_slots) {
            throw std::out_of_range("DevicePsrfitsDecoder: invalid slot");
        }
        if (!m_slot_recorded[slot]) {
            return;
        }
        bind_device();
        FROST_CUDA_CHECK(cudaEventSynchronize(m_slot_free[slot]));
        m_slot_recorded[slot] = false;
    }

    void record_rfi_done(dmt::Stream compute_stream) {
        if (compute_stream.native == nullptr) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: compute_stream must not be null");
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
        FROST_CUDA_CHECK(cudaEventRecord(
            m_rfi_done, static_cast<cudaStream_t>(compute_stream.native)));
    }

    void wait_rfi_on_decode_stream() {
        FROST_CUDA_CHECK(cudaStreamWaitEvent(m_decode_stream, m_rfi_done, 0));
    }

    void decode_chunk(int slot,
                      SizeType nsamps,
                      const psrio::formats::psrfits::RawCalibration& cal,
                      dmt::DeviceSpan<float> dest,
                      SizeType sample_offset,
                      dmt::Stream stream) {
        if (slot < 0 || slot >= m_slots) {
            throw std::out_of_range("DevicePsrfitsDecoder: invalid slot");
        }
        if (nsamps == 0) {
            return;
        }
        if (nsamps > m_max_chunk_samples) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: chunk exceeds max_chunk_samples");
        }
        const SizeType nchan = static_cast<SizeType>(m_layout.nchan);
        if ((sample_offset + nsamps) * nchan > dest.size()) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: destination buffer too small");
        }
        const auto nseg = cal.segments.size();
        if (m_layout.calibrated) {
            if (nseg == 0) {
                throw std::invalid_argument(
                    "DevicePsrfitsDecoder: calibrated chunk has no segments");
            }
            const auto per_row =
                static_cast<std::size_t>(m_layout.npol * m_layout.nchan);
            if (cal.scales.size() < nseg * per_row ||
                cal.offsets.size() < nseg * per_row ||
                cal.weights.size() < nseg * static_cast<std::size_t>(nchan)) {
                throw std::invalid_argument(
                    "DevicePsrfitsDecoder: calibration buffers too small");
            }
        }
        bind_device();
        cudaStream_t q = stream.native != nullptr
                             ? static_cast<cudaStream_t>(stream.native)
                             : m_decode_stream;
        const std::size_t raw_bytes =
            static_cast<std::size_t>(nsamps) *
            static_cast<std::size_t>(m_layout.sample_bytes);
        auto* d_raw = thrust::raw_pointer_cast(m_dev_raw.data());
        FROST_CUDA_CHECK(cudaMemcpyAsync(
            d_raw, m_host_slots[static_cast<std::size_t>(slot)].data, raw_bytes,
            cudaMemcpyHostToDevice, q));

        const RawSegment* d_seg = nullptr;
        const float* d_scl      = nullptr;
        const float* d_off      = nullptr;
        const float* d_wts      = nullptr;
        if (m_layout.calibrated) {
            // Growing a calibration vector frees the old device storage while
            // the previous chunk's decode on `q` may still read it.
            if (m_dev_segments.size() < nseg ||
                m_dev_scales.size() < cal.scales.size() ||
                m_dev_offsets.size() < cal.offsets.size() ||
                m_dev_weights.size() < cal.weights.size()) {
                FROST_CUDA_CHECK(cudaStreamSynchronize(q));
            }
            fit_vec(m_dev_segments, nseg);
            fit_vec(m_dev_scales, cal.scales.size());
            fit_vec(m_dev_offsets, cal.offsets.size());
            fit_vec(m_dev_weights, cal.weights.size());
            d_seg = thrust::raw_pointer_cast(m_dev_segments.data());
            d_scl = thrust::raw_pointer_cast(m_dev_scales.data());
            d_off = thrust::raw_pointer_cast(m_dev_offsets.data());
            d_wts = thrust::raw_pointer_cast(m_dev_weights.data());
            FROST_CUDA_CHECK(
                cudaMemcpyAsync(thrust::raw_pointer_cast(m_dev_segments.data()),
                                cal.segments.data(), nseg * sizeof(RawSegment),
                                cudaMemcpyHostToDevice, q));
            FROST_CUDA_CHECK(cudaMemcpyAsync(
                thrust::raw_pointer_cast(m_dev_scales.data()),
                cal.scales.data(), cal.scales.size() * sizeof(float),
                cudaMemcpyHostToDevice, q));
            FROST_CUDA_CHECK(cudaMemcpyAsync(
                thrust::raw_pointer_cast(m_dev_offsets.data()),
                cal.offsets.data(), cal.offsets.size() * sizeof(float),
                cudaMemcpyHostToDevice, q));
            FROST_CUDA_CHECK(cudaMemcpyAsync(
                thrust::raw_pointer_cast(m_dev_weights.data()),
                cal.weights.data(), cal.weights.size() * sizeof(float),
                cudaMemcpyHostToDevice, q));
        }
        // Host raw slot and its calibration arrays are free once H2D completes.
        FROST_CUDA_CHECK(cudaEventRecord(m_slot_free[slot], q));
        m_slot_recorded[slot] = true;

        DecodeParams params{};
        params.raw           = d_raw;
        params.segments      = d_seg;
        params.scales        = d_scl;
        params.offsets       = d_off;
        params.weights       = d_wts;
        params.out           = dest.data() + (sample_offset * nchan);
        params.nseg          = static_cast<int>(nseg);
        params.nchan         = static_cast<int>(m_layout.nchan);
        params.npol          = static_cast<int>(m_layout.npol);
        params.pol0          = static_cast<int>(m_layout.pol0);
        params.sample_bytes  = static_cast<size_t>(m_layout.sample_bytes);
        params.zero          = m_layout.zero;
        params.nbits         = m_layout.nbits;
        params.sum           = m_layout.sum ? 1 : 0;
        params.signint       = m_layout.signint ? 1 : 0;
        params.little_endian = m_layout.little_endian ? 1 : 0;
        params.calibrated    = m_layout.calibrated ? 1 : 0;
        params.fswap         = m_fswap ? 1 : 0;

        const unsigned chan_blocks = static_cast<unsigned>(
            (params.nchan + kDecodeThreads - 1) / kDecodeThreads);
        decode_psrfits_kernel<<<dim3(static_cast<unsigned>(nsamps),
                                     chan_blocks),
                                kDecodeThreads, 0, q>>>(params);
        FROST_CUDA_CHECK(cudaGetLastError());
    }

    void record_decode_done() {
        FROST_CUDA_CHECK(cudaEventRecord(m_decode_done, m_decode_stream));
    }

    void wait_decode_on_stream(dmt::Stream compute_stream) {
        if (compute_stream.native == nullptr) {
            throw std::invalid_argument(
                "DevicePsrfitsDecoder: compute_stream must not be null");
        }
        bind_device();
        FROST_CUDA_CHECK(cudaStreamWaitEvent(
            static_cast<cudaStream_t>(compute_stream.native), m_decode_done,
            0));
    }

    void synchronize_decode_stream() {
        FROST_CUDA_CHECK(cudaSetDevice(m_device_id));
        FROST_CUDA_CHECK(cudaStreamSynchronize(m_decode_stream));
    }

    [[nodiscard]] SizeType max_chunk_samples() const noexcept {
        return m_max_chunk_samples;
    }

    [[nodiscard]] SizeType device_bytes() const noexcept {
        return m_dev_raw.capacity() * sizeof(uint8_t) +
               m_dev_segments.capacity() * sizeof(RawSegment) +
               (m_dev_scales.capacity() + m_dev_offsets.capacity() +
                m_dev_weights.capacity()) *
                   sizeof(float);
    }

    [[nodiscard]] SizeType host_pinned_bytes() const noexcept {
        SizeType total = 0;
        for (const auto& slot : m_host_slots) {
            total += slot.size;
        }
        return total;
    }

private:
    int m_device_id = 0;
    psrio::formats::psrfits::RawLayout m_layout;
    bool m_fswap                 = false;
    SizeType m_max_chunk_samples = 0;
    int m_slots                  = 1;
    cudaStream_t m_decode_stream = nullptr;
    cudaEvent_t m_slot_free[2]   = {nullptr, nullptr};
    bool m_slot_recorded[2]      = {false, false};
    cudaEvent_t m_decode_done    = nullptr;
    cudaEvent_t m_rfi_done       = nullptr;
    std::vector<PinnedHostBytes> m_host_slots;
    gpu::DeviceVector<uint8_t> m_dev_raw;
    gpu::DeviceVector<RawSegment> m_dev_segments;
    gpu::DeviceVector<float> m_dev_scales;
    gpu::DeviceVector<float> m_dev_offsets;
    gpu::DeviceVector<float> m_dev_weights;
};

DevicePsrfitsDecoder::DevicePsrfitsDecoder(
    dmt::Backend backend,
    int device_id,
    const psrio::formats::psrfits::RawLayout& layout,
    bool fswap,
    SizeType max_chunk_samples,
    bool double_buffer)
    : m_impl(std::make_unique<Impl>(backend,
                                    device_id,
                                    layout,
                                    fswap,
                                    max_chunk_samples,
                                    double_buffer)) {}

DevicePsrfitsDecoder::~DevicePsrfitsDecoder() = default;
DevicePsrfitsDecoder::DevicePsrfitsDecoder(DevicePsrfitsDecoder&&) noexcept =
    default;
DevicePsrfitsDecoder&
DevicePsrfitsDecoder::operator=(DevicePsrfitsDecoder&&) noexcept = default;

void DevicePsrfitsDecoder::bind_device() const { m_impl->bind_device(); }

std::span<std::byte> DevicePsrfitsDecoder::pinned_host(int slot) {
    return m_impl->pinned_host(slot);
}

void DevicePsrfitsDecoder::wait_slot(int slot) { m_impl->wait_slot(slot); }

void DevicePsrfitsDecoder::record_rfi_done(dmt::Stream compute_stream) {
    m_impl->record_rfi_done(compute_stream);
}

void DevicePsrfitsDecoder::wait_rfi_on_decode_stream() {
    m_impl->wait_rfi_on_decode_stream();
}

void DevicePsrfitsDecoder::decode_chunk(
    int slot,
    SizeType nsamps,
    const psrio::formats::psrfits::RawCalibration& cal,
    dmt::DeviceSpan<float> dest,
    SizeType sample_offset,
    dmt::Stream stream) {
    m_impl->decode_chunk(slot, nsamps, cal, dest, sample_offset, stream);
}

void DevicePsrfitsDecoder::record_decode_done() {
    m_impl->record_decode_done();
}

void DevicePsrfitsDecoder::wait_decode_on_stream(dmt::Stream compute_stream) {
    m_impl->wait_decode_on_stream(compute_stream);
}

void DevicePsrfitsDecoder::synchronize_decode_stream() {
    m_impl->synchronize_decode_stream();
}

SizeType DevicePsrfitsDecoder::max_chunk_samples() const noexcept {
    return m_impl->max_chunk_samples();
}

SizeType DevicePsrfitsDecoder::device_bytes() const noexcept {
    return m_impl->device_bytes();
}

SizeType DevicePsrfitsDecoder::host_pinned_bytes() const noexcept {
    return m_impl->host_pinned_bytes();
}

} // namespace frost::pipeline::device
