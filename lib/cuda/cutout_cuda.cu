// Device backend of the cutout engine: the ring with its time pyramid, the
// two dedispersion stages and the normalisation, as lib/cpu/cutout_cpu.cpp.
//
// A kernel's grid is a list of tasks (a tile of one row of one job); a block
// finds its job by bisection, so one launch serves a whole batch.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <frost/common/config.hpp>

#include "lib/cuda/cutout_half.cuh"
#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::output::cutout {

namespace {

using prepare::rfi::kernels::ord_max;
using prepare::rfi::kernels::ord_min;
using Clock = std::chrono::steady_clock;

constexpr int kTile = 256; // threads per block, one per cell of a tile

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

SizeType tiles(SizeType n) { return (n + kTile - 1) / kTile; }

// The ring as kernels see it.
struct RingView {
    float* values = nullptr;
    uint16_t* sums[kLevels]{};
    uint16_t* counts[kLevels]{};
    int64_t capacity[kLevels]{};
    int32_t nchans = 0;
};

// Computes the windows of `nchan` channels of one gather.
struct WindowJob {
    Gather gather;
    // Extra delay per 1/f^2 about `inv_pivot`: one row of an exact DM-time
    // plane.
    double extra;
    double inv_pivot;
    int64_t oldest; // blocks of the gather's level that the ring holds
    int64_t newest;
    int64_t capacity;
    int64_t first_window; // index into the window buffer
    int32_t chan_lo;
    int32_t nchan;
};

// Sums channels into the rows of one plane.
struct RowJob {
    const int32_t* row_first; // null: a single row of every channel
    const int32_t* row_last;
    float* sum; // with `count`, sums and counts; without, significance
    uint32_t* count;
    int64_t first_task;
    int64_t first_window;
    int32_t chan_lo;
    int32_t nchan;
    int32_t nrows;
    int32_t ntime;
    int32_t level;
    int32_t residual;
    int32_t weighted;
};

struct DmJob {
    const float* sum;
    const uint32_t* count;
    const double* sub_inv;
    float* out;
    DmRows rows;
    int64_t first_task;
    int32_t nsub;
    int32_t ntime;
};

struct NormJob {
    const float* plane;
    std::byte* out;
    int32_t nrows;
    int32_t ncols;
    int32_t transpose;
    int32_t half;
};

// The last job whose first task is not after `task`.
template <typename Job>
__device__ const Job& find_job(const Job* jobs, int njobs, int64_t task) {
    int lo = 0;
    int hi = njobs;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (jobs[mid].first_task <= task) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return jobs[lo];
}

__device__ float significance(float sum, uint64_t count) {
    const float z = sum / sqrtf(static_cast<float>(count == 0 ? 1ULL : count));
    return count == 0 ? kNoData : z;
}

// Stores one gulp in level 0; masked channels hold kNoData.
__global__ void store_kernel(RingView ring,
                             const float* waterfall,
                             int64_t stride,
                             const uint8_t* mask,
                             int64_t start,
                             int64_t n) {
    const int64_t ntiles = (n + kTile - 1) / kTile;
    const int64_t chan   = blockIdx.x / ntiles;
    const int64_t i      = ((blockIdx.x % ntiles) * kTile) + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float value =
        mask[chan] != 0 ? waterfall[(chan * stride) + i] : kNoData;
    ring.values[(chan * ring.capacity[0]) + ((start + i) % ring.capacity[0])] =
        value;
}

// Rebuilds the coarse levels of one superblock of one channel. A level can be
// shorter than the gulp, and superblocks run in any order: only the blocks that
// the level holds up to `end` are written (RingClock::oldest).
__global__ void pyramid_kernel(RingView ring,
                               int64_t first_block,
                               int nblocks,
                               int64_t begin,
                               int64_t end,
                               int levels) {
    constexpr int kFine = kSuperblock / 4;
    static_assert(kFine == kTile);
    __shared__ float sums[kFine];
    __shared__ uint32_t counts[kFine];
    const int64_t chan   = blockIdx.x / nblocks;
    const int64_t block  = first_block + (blockIdx.x % nblocks);
    const int64_t origin = block * static_cast<int64_t>(kSuperblock);
    const int i          = threadIdx.x;
    float sum            = 0.0F;
    uint32_t count       = 0;
    for (int q = 0; q < 4; ++q) {
        const int64_t sample = origin + (4 * i) + q;
        if (sample >= begin && sample < end) {
            const float x = ring.values[(chan * ring.capacity[0]) +
                                        (sample % ring.capacity[0])];
            if (x != kNoData) {
                sum += x;
                ++count;
            }
        }
    }
    sums[i]    = sum;
    counts[i]  = count;
    int blocks = kFine;
    for (int level = 1; level < levels; ++level) {
        if (level > 1) {
            __syncthreads();
            if (i < blocks) {
                sum   = (sums[4 * i] + sums[(4 * i) + 1]) +
                        (sums[(4 * i) + 2] + sums[(4 * i) + 3]);
                count = counts[4 * i] + counts[(4 * i) + 1] +
                        counts[(4 * i) + 2] + counts[(4 * i) + 3];
            }
            __syncthreads();
            if (i < blocks) {
                sums[i]   = sum;
                counts[i] = count;
            }
        }
        const int64_t capacity = ring.capacity[level];
        const int64_t factor   = kSuperblock / blocks;
        const int64_t newest   = (end + factor - 1) / factor;
        const int64_t index    = (block * blocks) + i;
        if (i < blocks && index < newest && index >= newest - capacity) {
            const int64_t at       = (chan * capacity) + (index % capacity);
            ring.sums[level][at]   = device_half(sum);
            ring.counts[level][at] = static_cast<uint16_t>(count);
        }
        blocks /= 4;
    }
}

__global__ void
window_kernel(const WindowJob* job, const double* inv_f2, Window* out) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (c >= job->nchan) {
        return;
    }
    const auto& g        = job->gather;
    const double inv     = inv_f2[job->chan_lo + c];
    const double at      = g.start + (g.slope * (inv - g.inv_ref)) +
                           (job->extra * (inv - job->inv_pivot));
    const int64_t first  = first_block(at, g.level);
    const int64_t length = static_cast<int64_t>(g.ntime) * g.residual;
    const int64_t lo =
        ord_min(ord_max(job->oldest - first, int64_t{0}), length);
    const int64_t hi = ord_max(ord_min(job->newest - first, length), lo);
    out[job->first_window + c] = {
        static_cast<int32_t>((first + lo) % job->capacity),
        static_cast<int32_t>(lo), static_cast<int32_t>(hi)};
}

// Stage 1: one tile of time bins of one row.
__global__ void row_kernel(const RowJob* jobs,
                           int njobs,
                           RingView ring,
                           const Window* windows) {
    const RowJob& job  = find_job(jobs, njobs, blockIdx.x);
    const int64_t task = blockIdx.x - job.first_task;
    const int ntiles   = (job.ntime + kTile - 1) / kTile;
    const int row      = static_cast<int>(task / ntiles);
    const int t        = (static_cast<int>(task % ntiles) * kTile) +
                         static_cast<int>(threadIdx.x);
    if (t >= job.ntime) {
        return;
    }
    const int first        = job.row_first ? job.row_first[row] : 0;
    const int last         = job.row_first ? job.row_last[row] : job.nchan;
    const int64_t capacity = ring.capacity[job.level];
    const Window* window   = windows + job.first_window;
    float sum              = 0.0F;
    uint64_t count         = 0;
    for (int c = first; c < last; ++c) {
        const Window w   = window[c];
        const int64_t at = (job.chan_lo + static_cast<int64_t>(c)) * capacity;
        float acc        = 0.0F;
        uint32_t num     = 0;
        for (int q = 0; q < job.residual; ++q) {
            const int i = (t * job.residual) + q;
            if (i < w.lo || i >= w.hi) {
                continue;
            }
            int64_t p = static_cast<int64_t>(w.at) + (i - w.lo);
            p -= p >= capacity ? capacity : 0;
            if (job.level == 0) {
                const float x = ring.values[at + p];
                if (x != kNoData) {
                    acc += x;
                    ++num;
                }
            } else {
                acc += float_from_half(ring.sums[job.level][at + p]);
                num += ring.counts[job.level][at + p];
            }
        }
        const uint32_t weight =
            job.weighted ? row_weight(row, c, job.nrows, job.nchan) : 1U;
        sum += static_cast<float>(weight) * acc;
        count += static_cast<uint64_t>(weight) * weight * num;
    }
    const int64_t cell = (static_cast<int64_t>(row) * job.ntime) + t;
    if (job.count != nullptr) {
        job.sum[cell]   = sum;
        job.count[cell] = static_cast<uint32_t>(count);
    } else {
        job.sum[cell] = significance(sum, count);
    }
}

// Stage 2: one tile of time bins of one DM.
__global__ void dm_time_kernel(const DmJob* jobs, int njobs) {
    __shared__ int shifts[kSubbands];
    const DmJob& job    = find_job(jobs, njobs, blockIdx.x);
    const int64_t task  = blockIdx.x - job.first_task;
    const int ntiles    = (job.ntime + kTile - 1) / kTile;
    const int row       = static_cast<int>(task / ntiles);
    const int t         = (static_cast<int>(task % ntiles) * kTile) +
                          static_cast<int>(threadIdx.x);
    const double offset = row_offset(job.rows, row);
    for (int s = threadIdx.x; s < job.nsub; s += blockDim.x) {
        shifts[s] = job.rows.pad + row_shift(job.rows, offset, job.sub_inv[s]);
    }
    __syncthreads();
    if (t >= job.ntime) {
        return;
    }
    const int64_t stride = job.ntime + (2 * job.rows.pad);
    float sum            = 0.0F;
    uint32_t count       = 0;
    for (int s = 0; s < job.nsub; ++s) {
        const int64_t at = (s * stride) + shifts[s] + t;
        sum += job.sum[at];
        count += job.count[at];
    }
    job.out[(static_cast<int64_t>(row) * job.ntime) + t] =
        significance(sum, count);
}

// Normalises one plane per block. The median comes from four passes over the
// ordered keys, each fixing 8 bits with a histogram in shared memory, so it
// is a cell's exact value as on the CPU.
__global__ void normalise_kernel(const NormJob* jobs) {
    constexpr int kBins = 256;
    static_assert(kBins == kTile);
    __shared__ uint32_t histogram[kBins];
    __shared__ double partial[2][kTile];
    __shared__ uint32_t found[2]; // key so far, rank left
    const NormJob& job = jobs[blockIdx.x];
    const int cells    = job.nrows * job.ncols;
    const int me       = threadIdx.x;

    uint32_t key   = 0;
    uint32_t valid = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - (8 * pass);
        histogram[me]   = 0;
        __syncthreads();
        for (int i = me; i < cells; i += kTile) {
            const float x = job.plane[i];
            if (x == kNoData) {
                continue;
            }
            const uint32_t k = ordered_key(x);
            if (pass == 0 || (k >> (shift + 8)) == (key >> (shift + 8))) {
                atomicAdd(&histogram[(k >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();
        if (me == 0) {
            if (pass == 0) {
                uint32_t total = 0;
                for (int b = 0; b < kBins; ++b) {
                    total += histogram[b];
                }
                found[0]      = 0;
                found[1]      = total / 2;
                partial[0][0] = total;
            }
            uint32_t rank = found[1];
            uint32_t bin  = 0;
            while (bin < kBins - 1 && rank >= histogram[bin]) {
                rank -= histogram[bin++];
            }
            found[0] |= bin << shift;
            found[1] = rank;
        }
        __syncthreads();
        key = found[0];
        if (pass == 0) {
            valid = static_cast<uint32_t>(partial[0][0]);
        }
        __syncthreads();
    }
    const double centre = valid > 0 ? from_ordered_key(key) : 0.0;

    double sum     = 0.0;
    double squares = 0.0;
    for (int i = me; i < cells; i += kTile) {
        const float x = job.plane[i];
        if (x != kNoData) {
            const double d = static_cast<double>(x) - centre;
            sum += d;
            squares += d * d;
        }
    }
    partial[0][me] = sum;
    partial[1][me] = squares;
    for (int half = kTile / 2; half > 0; half /= 2) {
        __syncthreads();
        if (me < half) {
            partial[0][me] += partial[0][me + half];
            partial[1][me] += partial[1][me + half];
        }
    }
    __syncthreads();
    double scale = 0.0;
    if (valid > 0) {
        const double mean     = partial[0][0] / valid;
        const double variance = (partial[1][0] / valid) - (mean * mean);
        scale                 = variance > 1.0e-24 ? 1.0 / sqrt(variance) : 0.0;
    }
    for (int i = me; i < cells; i += kTile) {
        const float x = job.plane[i];
        const float out =
            x == kNoData
                ? 0.0F
                : static_cast<float>((static_cast<double>(x) - centre) * scale);
        int64_t to = i;
        if (job.transpose) {
            // (frequency up, time) to (time, frequency down).
            const int row = i / job.ncols;
            const int col = i % job.ncols;
            to =
                (static_cast<int64_t>(col) * job.nrows) + (job.nrows - 1 - row);
        }
        if (job.half) {
            reinterpret_cast<uint16_t*>(job.out)[to] = device_half(out);
        } else {
            reinterpret_cast<float*>(job.out)[to] = out;
        }
    }
}

__global__ void quantise_kernel(const float* in,
                                uint8_t* out,
                                int64_t n,
                                uint64_t first_chan,
                                uint64_t stride,
                                uint64_t push_start) {
    const int64_t i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n) {
        const auto row = static_cast<uint64_t>(i) / stride;
        const auto col = static_cast<uint64_t>(i) % stride;
        out[i] = prepare::codes::quantise_dithered(in[i], first_chan + row,
                                                   push_start + col);
    }
}

// A stream of its own, so that cutouts never wait for unrelated work.
class OwnStream {
public:
    OwnStream() {
        FROST_CUDA_CHECK(
            cudaStreamCreateWithFlags(&m_stream, cudaStreamNonBlocking));
    }
    ~OwnStream() { cudaStreamDestroy(m_stream); }
    OwnStream(const OwnStream&)            = delete;
    OwnStream& operator=(const OwnStream&) = delete;
    OwnStream(OwnStream&&)                 = delete;
    OwnStream& operator=(OwnStream&&)      = delete;
    [[nodiscard]] cudaStream_t get() const noexcept { return m_stream; }

private:
    cudaStream_t m_stream = nullptr;
};

template <typename T>
void upload(gpu::DeviceVector<T>& to,
            const T* from,
            std::size_t n,
            cudaStream_t stream) {
    gpu::fit(to, n);
    if (n > 0) {
        FROST_CUDA_CHECK(cudaMemcpyAsync(gpu::raw(to), from, n * sizeof(T),
                                         cudaMemcpyHostToDevice, stream));
    }
}

template <typename T> SizeType bytes_of(const gpu::DeviceVector<T>& vec) {
    return vec.capacity() * sizeof(T);
}

void grow(std::optional<gpu::PinnedBuffer<std::byte>>& buffer, SizeType bytes) {
    if (!buffer || buffer->size < bytes) {
        buffer.reset();
        buffer.emplace(bytes);
    }
}

void require_backend(dmt::Backend backend, int device_id) {
    if (backend != gpu::kBackend) {
        throw std::invalid_argument("unavailable GPU backend");
    }
    FROST_CUDA_CHECK(cudaSetDevice(device_id));
}

} // namespace

class DeviceEngine::Impl {
public:
    Impl(dmt::Backend backend,
         int device_id,
         const config::CutoutConfig& cfg,
         const Axis& axis,
         bool full_plane)
        : m_device(device_id),
          m_cfg(cfg),
          m_layout(cfg, full_plane) {
        require_backend(backend, device_id);
        m_stream.emplace();
        m_ring.nchans = static_cast<int32_t>(axis.nchans);
        upload(m_inv_f2, axis.inv_f2.data(), axis.inv_f2.size(), stream());
        sync();
    }

    void create_ring(const RingCapacity& capacity) {
        FROST_CUDA_CHECK(cudaSetDevice(m_device));
        const auto nchans = static_cast<SizeType>(m_ring.nchans);
        m_values.resize(nchans * capacity[0]);
        m_ring.values      = gpu::raw(m_values);
        m_ring.capacity[0] = static_cast<int64_t>(capacity[0]);
        for (std::size_t level = 1; level < capacity.size(); ++level) {
            m_ring.capacity[level] = static_cast<int64_t>(capacity[level]);
            if (capacity[level] == 0) {
                continue;
            }
            m_levels = static_cast<int>(level) + 1;
            m_sums[level].resize(nchans * capacity[level]);
            m_counts[level].resize(nchans * capacity[level]);
            m_ring.sums[level]   = gpu::raw(m_sums[level]);
            m_ring.counts[level] = gpu::raw(m_counts[level]);
        }
    }

    void push(const RingClock& clock,
              dmt::DeviceSpan<const float> waterfall,
              SizeType stride,
              int64_t start,
              SizeType n,
              dmt::Stream caller) {
        const auto nchans = static_cast<SizeType>(m_ring.nchans);
        if (caller.native == nullptr) {
            throw std::invalid_argument("cutouts need an explicit stream");
        }
        if (n > stride || waterfall.size() < nchans * stride ||
            static_cast<int64_t>(n + kSuperblock) > m_ring.capacity[0]) {
            throw std::invalid_argument("cutouts: invalid block");
        }
        if (n == 0) {
            return;
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device));
        auto* queue      = static_cast<cudaStream_t>(caller.native);
        const auto& mask = clock.masks[clock.epochs.back().mask];
        upload(m_mask, mask.data(), mask.size(), queue);
        store_kernel<<<grid(nchans * tiles(n)), kTile, 0, queue>>>(
            m_ring, waterfall.data(), static_cast<int64_t>(stride),
            gpu::raw(m_mask), start, static_cast<int64_t>(n));
        FROST_CUDA_CHECK(cudaGetLastError());
        if (m_levels > 1) {
            constexpr auto kSamples = static_cast<int64_t>(kSuperblock);
            const int64_t first     = start / kSamples;
            const int64_t last      = (clock.end + kSamples - 1) / kSamples;
            const auto blocks       = static_cast<int>(last - first);
            pyramid_kernel<<<grid(nchans * static_cast<SizeType>(blocks)),
                             kTile, 0, queue>>>(
                m_ring, first, blocks, clock.begin, clock.end, m_levels);
            FROST_CUDA_CHECK(cudaGetLastError());
        }
        FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
    }

    StageSeconds execute(std::span<const Band> bands,
                         const RingClock& clock,
                         std::span<const DeviceItem> items,
                         Batch& out) {
        if (items.empty()) {
            return {};
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device));
        StageSeconds spent;
        auto t = Clock::now();
        prepare(bands, items);
        add_stage1(bands, clock, items);
        run_rows();
        sync();
        spent.stage1 = seconds_since(t);
        finish(bands, items, out, spent);
        return spent;
    }

    std::span<const Staging> staging(std::span<const Band> bands,
                                     std::span<const DeviceItem> items) {
        if (items.empty()) {
            m_views.clear();
            return m_views;
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device));
        prepare(bands, items);
        const auto ft  = m_cfg.nfreq * m_cfg.ntime;
        const auto dmt = m_cfg.ndm * m_cfg.ntime;
        // One block: sums, counts, then the significance planes.
        const SizeType cells =
            (2 * m_sub_cells) + (items.size() * ((2 * ft) + dmt));
        grow(m_staging, cells * sizeof(float));
        auto* base   = reinterpret_cast<float*>(m_staging->data);
        auto* counts = reinterpret_cast<uint32_t*>(base + m_sub_cells);
        auto* planes = base + (2 * m_sub_cells);
        m_views.clear();
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto n = m_sub_count[i];
            m_views.push_back({
                .sum       = {base + m_sub_offset[i], n},
                .count     = {counts + m_sub_offset[i], n},
                .freq_time = {planes + (i * ft), ft},
                .dm_time = {planes + (2 * items.size() * ft) + (i * dmt), dmt},
                .full    = {planes + ((items.size() + i) * ft), ft},
            });
        }
        return m_views;
    }

    StageSeconds execute_staged(std::span<const Band> bands,
                                std::span<const DeviceItem> items,
                                Batch& out) {
        if (items.empty()) {
            return {};
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device));
        StageSeconds spent;
        const auto t     = Clock::now();
        const auto ft    = m_cfg.nfreq * m_cfg.ntime * items.size();
        const auto dmt   = m_cfg.ndm * m_cfg.ntime * items.size();
        const auto* base = reinterpret_cast<const float*>(m_staging->data);
        const auto* count =
            reinterpret_cast<const uint32_t*>(base + m_sub_cells);
        const auto* plane = base + (2 * m_sub_cells);
        upload(m_sub_sum, base, m_sub_cells, stream());
        upload(m_sub_num, count, m_sub_cells, stream());
        upload(m_ft, plane, ft, stream());
        if (std::ranges::any_of(items, [](const auto& item) {
                return item.geometry->full_band >= 0 &&
                       !item.geometry->full_is_ft;
            })) {
            upload(m_full, plane + ft, ft, stream());
        }
        if (std::ranges::any_of(items, [](const auto& item) {
                return item.geometry->dm_time_exact;
            })) {
            upload(m_dmt, plane + (2 * ft), dmt, stream());
        }
        sync();
        spent.stage1 = seconds_since(t);
        finish(bands, items, out, spent);
        return spent;
    }

    [[nodiscard]] SizeType device_bytes() const noexcept {
        SizeType total =
            bytes_of(m_values) + bytes_of(m_sub_sum) + bytes_of(m_sub_num) +
            bytes_of(m_ft) + bytes_of(m_dmt) + bytes_of(m_full) +
            bytes_of(m_windows) + bytes_of(m_out) + bytes_of(m_inv_f2) +
            bytes_of(m_mask) + bytes_of(m_jobs);
        for (std::size_t level = 1; level < m_sums.size(); ++level) {
            total += bytes_of(m_sums[level]) + bytes_of(m_counts[level]);
        }
        for (const auto& band : m_bands) {
            total += bytes_of(band->ints) + bytes_of(band->sub_inv);
        }
        return total;
    }

private:
    // A band's tables on the device.
    struct BandTables {
        gpu::DeviceVector<int32_t> ints; // sub_first, row_first, row_last
        gpu::DeviceVector<double> sub_inv;
    };

    static unsigned grid(SizeType tasks) {
        if (tasks > static_cast<SizeType>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("cutouts: too much work for one launch");
        }
        return static_cast<unsigned>(tasks);
    }
    [[nodiscard]] cudaStream_t stream() const noexcept {
        return m_stream->get();
    }
    void sync() const { FROST_CUDA_CHECK(cudaStreamSynchronize(stream())); }

    // Uploads new bands and sizes the batch's buffers.
    void prepare(std::span<const Band> bands,
                 std::span<const DeviceItem> items) {
        while (m_bands.size() < bands.size()) {
            const auto& band = bands[m_bands.size()];
            auto& tables = m_bands.emplace_back(std::make_unique<BandTables>());
            std::vector<int32_t> ints(band.sub_first);
            ints.insert(ints.end(), band.row_first.begin(),
                        band.row_first.end());
            ints.insert(ints.end(), band.row_last.begin(), band.row_last.end());
            upload(tables->ints, ints.data(), ints.size(), stream());
            upload(tables->sub_inv, band.sub_inv.data(), band.sub_inv.size(),
                   stream());
            sync();
        }
        m_sub_cells = 0;
        m_sub_offset.clear();
        m_sub_count.clear();
        for (const auto& item : items) {
            const auto& g    = *item.geometry;
            const auto cells = g.dm_time_exact
                                   ? 0
                                   : band_of(bands, g.band).nsub() *
                                         static_cast<SizeType>(g.dm_time.ntime);
            m_sub_offset.push_back(m_sub_cells);
            m_sub_count.push_back(cells);
            m_sub_cells += cells;
        }
        const auto ft = m_cfg.nfreq * m_cfg.ntime * items.size();
        gpu::fit(m_sub_sum, m_sub_cells);
        gpu::fit(m_sub_num, m_sub_cells);
        gpu::fit(m_ft, ft);
        gpu::fit(m_dmt, m_cfg.ndm * m_cfg.ntime * items.size());
        if (m_layout.nplanes == 3) {
            gpu::fit(m_full, ft);
        }
    }

    static const Band& band_of(std::span<const Band> bands, int32_t index) {
        return bands[static_cast<std::size_t>(index)];
    }

    // Queues one gather; runs what is queued when its windows no longer fit.
    void add_rows(const RingClock& clock,
                  const Band& band,
                  const Gather& gather,
                  RowJob job,
                  double extra     = 0.0,
                  double inv_pivot = 0.0) {
        const auto room =
            std::max<SizeType>(kWindowBytes / sizeof(Window), band.nchan);
        if (m_nwindows + band.nchan > room) {
            run_rows();
            sync(); // the queued jobs are uploaded from host memory
        }
        const auto factor = level_factor(gather.level);
        m_window_jobs.push_back(
            {.gather       = gather,
             .extra        = extra,
             .inv_pivot    = inv_pivot,
             .oldest       = clock.oldest(gather.level) / factor,
             .newest       = (clock.end + factor - 1) / factor,
             .capacity     = m_ring.capacity[gather.level],
             .first_window = static_cast<int64_t>(m_nwindows),
             .chan_lo      = static_cast<int32_t>(band.chan_lo),
             .nchan        = static_cast<int32_t>(band.nchan)});
        job.first_window = static_cast<int64_t>(m_nwindows);
        job.first_task   = static_cast<int64_t>(m_ntasks);
        job.chan_lo      = static_cast<int32_t>(band.chan_lo);
        job.nchan        = static_cast<int32_t>(band.nchan);
        job.ntime        = gather.ntime;
        job.level        = gather.level;
        job.residual     = gather.residual;
        m_row_jobs.push_back(job);
        m_nwindows += band.nchan;
        m_ntasks += static_cast<SizeType>(job.nrows) *
                    tiles(static_cast<SizeType>(gather.ntime));
    }

    void add_stage1(std::span<const Band> bands,
                    const RingClock& clock,
                    std::span<const DeviceItem> items) {
        const auto ft  = m_cfg.nfreq * m_cfg.ntime;
        const auto dmt = m_cfg.ndm * m_cfg.ntime;
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& g    = *items[i].geometry;
            const auto& band = band_of(bands, g.band);
            add_rows(clock, band, g.freq_time,
                     freq_rows(g.band, band, gpu::raw(m_ft) + (i * ft)));
            if (g.full_band >= 0 && !g.full_is_ft) {
                const auto& full = band_of(bands, g.full_band);
                add_rows(
                    clock, full, g.full,
                    freq_rows(g.full_band, full, gpu::raw(m_full) + (i * ft)));
            }
            if (!g.dm_time_exact) {
                const auto* ints =
                    gpu::raw(m_bands[static_cast<std::size_t>(g.band)]->ints);
                RowJob job{};
                job.row_first = ints;
                job.row_last  = ints + 1;
                job.sum       = gpu::raw(m_sub_sum) + m_sub_offset[i];
                job.count     = gpu::raw(m_sub_num) + m_sub_offset[i];
                job.nrows     = static_cast<int32_t>(band.nsub());
                add_rows(clock, band, g.dm_time, job);
                continue;
            }
            const auto bin =
                static_cast<double>(level_factor(g.dm_time.level) *
                                    static_cast<int64_t>(g.dm_time.residual));
            for (int row = 0; row < g.rows.nrows; ++row) {
                RowJob job{};
                job.sum   = gpu::raw(m_dmt) + (i * dmt) +
                            (static_cast<SizeType>(row) * m_cfg.ntime);
                job.nrows = 1;
                add_rows(clock, band, g.dm_time, job,
                         g.rows.bins_per_dm * bin * row_offset(g.rows, row),
                         g.rows.inv_pivot);
            }
        }
    }

    RowJob freq_rows(int32_t index, const Band& band, float* out) {
        const auto* rows =
            gpu::raw(m_bands[static_cast<std::size_t>(index)]->ints) +
            band.sub_first.size();
        RowJob job{};
        job.row_first = rows;
        job.row_last  = rows + m_cfg.nfreq;
        job.sum       = out;
        job.nrows     = static_cast<int32_t>(m_cfg.nfreq);
        job.weighted  = band.weighted ? 1 : 0;
        return job;
    }

    // Uploads job lists one after the other; the caller synchronises before
    // the host copies change.
    template <typename Job>
    const Job* upload_jobs(const std::vector<Job>& jobs, SizeType& used) {
        constexpr SizeType kAlign = 64;
        const auto bytes          = jobs.size() * sizeof(Job);
        auto* to                  = gpu::raw(m_jobs) + used;
        FROST_CUDA_CHECK(cudaMemcpyAsync(to, jobs.data(), bytes,
                                         cudaMemcpyHostToDevice, stream()));
        used += (bytes + kAlign - 1) / kAlign * kAlign;
        return reinterpret_cast<const Job*>(to);
    }

    void run_rows() {
        if (m_row_jobs.empty()) {
            return;
        }
        gpu::fit(m_windows, m_nwindows);
        gpu::fit(m_jobs, (m_window_jobs.size() * sizeof(WindowJob)) +
                             (m_row_jobs.size() * sizeof(RowJob)) + 128);
        SizeType used       = 0;
        const auto* windows = upload_jobs(m_window_jobs, used);
        const auto* rows    = upload_jobs(m_row_jobs, used);
        for (std::size_t k = 0; k < m_window_jobs.size(); ++k) {
            window_kernel<<<grid(tiles(
                                static_cast<SizeType>(m_window_jobs[k].nchan))),
                            kTile, 0, stream()>>>(
                windows + k, gpu::raw(m_inv_f2), gpu::raw(m_windows));
        }
        row_kernel<<<grid(m_ntasks), kTile, 0, stream()>>>(
            rows, static_cast<int>(m_row_jobs.size()), m_ring,
            gpu::raw(m_windows));
        FROST_CUDA_CHECK(cudaGetLastError());
        sync();
        m_window_jobs.clear();
        m_row_jobs.clear();
        m_nwindows = 0;
        m_ntasks   = 0;
    }

    // Stage 2, normalisation and download.
    void finish(std::span<const Band> bands,
                std::span<const DeviceItem> items,
                Batch& out,
                StageSeconds& spent) {
        const auto ft  = m_cfg.nfreq * m_cfg.ntime;
        const auto dmt = m_cfg.ndm * m_cfg.ntime;
        auto t         = Clock::now();
        std::vector<DmJob> dm_jobs;
        SizeType tasks = 0;
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& g = *items[i].geometry;
            if (g.dm_time_exact) {
                continue;
            }
            dm_jobs.push_back(
                {.sum     = gpu::raw(m_sub_sum) + m_sub_offset[i],
                 .count   = gpu::raw(m_sub_num) + m_sub_offset[i],
                 .sub_inv = gpu::raw(
                     m_bands[static_cast<std::size_t>(g.band)]->sub_inv),
                 .out        = gpu::raw(m_dmt) + (i * dmt),
                 .rows       = g.rows,
                 .first_task = static_cast<int64_t>(tasks),
                 .nsub  = static_cast<int32_t>(band_of(bands, g.band).nsub()),
                 .ntime = static_cast<int32_t>(m_cfg.ntime)});
            tasks += m_cfg.ndm * tiles(m_cfg.ntime);
        }
        std::vector<NormJob> norm_jobs;
        const auto cell  = m_layout.cell_bytes;
        const auto n     = items.size();
        const auto fetch = m_layout.plane_cells;
        gpu::fit(m_out, (fetch[0] + fetch[1] + fetch[2]) * cell * n);
        std::array<std::byte*, 3> planes{
            gpu::raw(m_out), gpu::raw(m_out) + (fetch[0] * cell * n),
            gpu::raw(m_out) + ((fetch[0] + fetch[1]) * cell * n)};
        const int half = cell == 2 ? 1 : 0;
        const auto add = [&](std::size_t plane, std::size_t i, const float* z,
                             SizeType nrows) {
            norm_jobs.push_back(
                {.plane     = z,
                 .out       = planes[plane] + (i * fetch[plane] * cell),
                 .nrows     = static_cast<int32_t>(nrows),
                 .ncols     = static_cast<int32_t>(m_cfg.ntime),
                 .transpose = plane == 1 ? 0 : 1,
                 .half      = half});
        };
        for (std::size_t i = 0; i < n; ++i) {
            const auto& g   = *items[i].geometry;
            const auto* own = gpu::raw(m_ft) + (i * ft);
            add(0, i, own, m_cfg.nfreq);
            add(1, i, gpu::raw(m_dmt) + (i * dmt), m_cfg.ndm);
            if (g.full_band >= 0) {
                add(2, i, g.full_is_ft ? own : gpu::raw(m_full) + (i * ft),
                    m_cfg.nfreq);
            }
        }
        gpu::fit(m_jobs, (dm_jobs.size() * sizeof(DmJob)) +
                             (norm_jobs.size() * sizeof(NormJob)) + 128);
        SizeType used = 0;
        if (!dm_jobs.empty()) {
            const auto* jobs = upload_jobs(dm_jobs, used);
            dm_time_kernel<<<grid(tasks), kTile, 0, stream()>>>(
                jobs, static_cast<int>(dm_jobs.size()));
            FROST_CUDA_CHECK(cudaGetLastError());
            sync();
        }
        spent.stage2     = seconds_since(t);
        t                = Clock::now();
        const auto* jobs = upload_jobs(norm_jobs, used);
        normalise_kernel<<<grid(norm_jobs.size()), kTile, 0, stream()>>>(jobs);
        FROST_CUDA_CHECK(cudaGetLastError());
        // Slots are consecutive: one copy per plane.
        const auto slot = items.front().slot;
        for (std::size_t p = 0; p < m_layout.nplanes; ++p) {
            const auto bytes = fetch[p] * cell;
            FROST_CUDA_CHECK(cudaMemcpyAsync(out.planes[p] + (slot * bytes),
                                             planes[p], bytes * n,
                                             cudaMemcpyDeviceToHost, stream()));
        }
        sync();
        spent.norm = seconds_since(t);
    }

    int m_device;
    config::CutoutConfig m_cfg;
    PlaneLayout m_layout;
    std::optional<OwnStream> m_stream;
    // Ring
    RingView m_ring;
    int m_levels = 1;
    gpu::DeviceVector<float> m_values;
    std::array<gpu::DeviceVector<uint16_t>, kLevels> m_sums, m_counts;
    gpu::DeviceVector<uint8_t> m_mask;
    // Tables
    gpu::DeviceVector<double> m_inv_f2;
    std::vector<std::unique_ptr<BandTables>> m_bands;
    // Batch
    gpu::DeviceVector<float> m_sub_sum, m_ft, m_dmt, m_full;
    gpu::DeviceVector<uint32_t> m_sub_num;
    gpu::DeviceVector<Window> m_windows;
    gpu::DeviceVector<std::byte> m_out, m_jobs;
    std::vector<WindowJob> m_window_jobs;
    std::vector<RowJob> m_row_jobs;
    SizeType m_nwindows = 0, m_ntasks = 0, m_sub_cells = 0;
    std::vector<SizeType> m_sub_offset, m_sub_count;
    std::optional<gpu::PinnedBuffer<std::byte>> m_staging;
    std::vector<Staging> m_views;
};

DeviceEngine::DeviceEngine(dmt::Backend backend,
                           int device_id,
                           const config::CutoutConfig& cfg,
                           const Axis& axis,
                           bool full_plane)
    : m_impl(
          std::make_unique<Impl>(backend, device_id, cfg, axis, full_plane)) {}
DeviceEngine::~DeviceEngine() = default;
void DeviceEngine::create_ring(const RingCapacity& capacity) {
    m_impl->create_ring(capacity);
}
void DeviceEngine::push(const RingClock& clock,
                        dmt::DeviceSpan<const float> waterfall,
                        SizeType stride,
                        int64_t start,
                        SizeType n,
                        dmt::Stream stream) {
    m_impl->push(clock, waterfall, stride, start, n, stream);
}
StageSeconds DeviceEngine::execute(std::span<const Band> bands,
                                   const RingClock& clock,
                                   std::span<const DeviceItem> items,
                                   Batch& out) {
    return m_impl->execute(bands, clock, items, out);
}
std::span<const DeviceEngine::Staging>
DeviceEngine::staging(std::span<const Band> bands,
                      std::span<const DeviceItem> items) {
    return m_impl->staging(bands, items);
}
StageSeconds DeviceEngine::execute_staged(std::span<const Band> bands,
                                          std::span<const DeviceItem> items,
                                          Batch& out) {
    return m_impl->execute_staged(bands, items, out);
}
SizeType DeviceEngine::device_bytes() const noexcept {
    return m_impl->device_bytes();
}

std::shared_ptr<std::byte> DeviceEngine::allocate_pinned(SizeType bytes) {
    auto buffer = std::make_shared<gpu::PinnedBuffer<std::byte>>(bytes);
    return {buffer, buffer->data};
}

// ---------------------------------------------------------------------------

class CodeDownload::Impl {
public:
    Impl(dmt::Backend backend, int device_id) : m_device(device_id) {
        require_backend(backend, device_id);
        for (auto& event : m_events) {
            FROST_CUDA_CHECK(
                cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
    }
    ~Impl() {
        cudaSetDevice(m_device);
        for (auto* event : m_events) {
            cudaEventDestroy(event);
        }
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;

    // Copies tiles of channels into two buffers in turn; while one arrives,
    // the host files the other.
    template <typename T>
    void execute(dmt::DeviceSpan<const T> waterfall,
                 SizeType stride,
                 HostRing& ring,
                 dmt::Stream stream) {
        const auto nchans = ring.clock.nchans;
        if (stream.native == nullptr || waterfall.size() < nchans * stride) {
            throw std::invalid_argument("cutouts: invalid device block");
        }
        FROST_CUDA_CHECK(cudaSetDevice(m_device));
        auto* queue     = static_cast<cudaStream_t>(stream.native);
        const auto rows = std::clamp<SizeType>(
            kBufferBytes / 2 / std::max<SizeType>(stride, 1), 1, nchans);
        const auto cells = rows * stride;
        for (auto& buffer : m_buffers) {
            grow(buffer, cells);
        }
        const auto send = [&](SizeType tile) {
            const auto first    = tile * rows;
            const auto n        = std::min(rows, nchans - first) * stride;
            const uint8_t* from = nullptr;
            if constexpr (std::is_same_v<T, float>) {
                gpu::fit(m_codes, cells);
                quantise_kernel<<<static_cast<unsigned>(tiles(n)), kTile, 0,
                                  queue>>>(
                    waterfall.data() + (first * stride), gpu::raw(m_codes),
                    static_cast<int64_t>(n), static_cast<uint64_t>(first),
                    static_cast<uint64_t>(stride),
                    static_cast<uint64_t>(ring.push_start));
                FROST_CUDA_CHECK(cudaGetLastError());
                from = gpu::raw(m_codes);
            } else {
                from = waterfall.data() + (first * stride);
            }
            FROST_CUDA_CHECK(cudaMemcpyAsync(m_buffers[tile % 2]->data, from, n,
                                             cudaMemcpyDeviceToHost, queue));
            FROST_CUDA_CHECK(cudaEventRecord(m_events[tile % 2], queue));
        };
        const auto count = (nchans + rows - 1) / rows;
        send(0);
        for (SizeType tile = 0; tile < count; ++tile) {
            if (tile + 1 < count) {
                send(tile + 1);
            }
            FROST_CUDA_CHECK(cudaEventSynchronize(m_events[tile % 2]));
            const auto first = tile * rows;
            ring.push_rows(
                first, std::min(rows, nchans - first),
                reinterpret_cast<const uint8_t*>(m_buffers[tile % 2]->data),
                stride);
        }
    }

private:
    int m_device;
    std::array<std::optional<gpu::PinnedBuffer<std::byte>>, 2> m_buffers;
    std::array<cudaEvent_t, 2> m_events{};
    gpu::DeviceVector<uint8_t> m_codes;
};

CodeDownload::CodeDownload(dmt::Backend backend, int device_id)
    : m_impl(std::make_unique<Impl>(backend, device_id)) {}
CodeDownload::~CodeDownload() = default;
void CodeDownload::execute(dmt::DeviceSpan<const float> waterfall,
                           SizeType stride,
                           HostRing& ring,
                           dmt::Stream stream) {
    m_impl->execute(waterfall, stride, ring, stream);
}
void CodeDownload::execute(dmt::DeviceSpan<const uint8_t> codes,
                           SizeType stride,
                           HostRing& ring,
                           dmt::Stream stream) {
    m_impl->execute(codes, stride, ring, stream);
}

} // namespace frost::output::cutout
