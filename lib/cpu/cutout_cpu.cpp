// CPU backend of the cutout engine: the host ring with its time pyramid, the
// two dedispersion stages and the normalisation. Loops run over contiguous
// time so that the compiler vectorises them.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>

#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::output::cutout {

namespace {

// The value of an 8-bit code, in noise units.
constexpr float kCodeScale = 1.0F / prepare::codes::kPerSigma;
constexpr int kCodeMean    = static_cast<int>(prepare::codes::kMean);
constexpr uint8_t kCodeMax = 255;

// Adds samples [rel, rel + n) of a window to its bins of `m` samples.
// `load(i)` is sample i of the run, `scale` turns a bin's sum into noise units.
template <typename Sum, typename Load>
void add_samples(Load load,
                 int64_t rel,
                 int64_t n,
                 int m,
                 float scale,
                 float* __restrict__ sum,
                 uint32_t* __restrict__ count) {
    if (m == 1) {
        float* const s    = sum + rel;
        uint32_t* const c = count + rel;
#pragma omp simd
        for (int64_t i = 0; i < n; ++i) {
            s[i] += scale * static_cast<float>(load(i));
            c[i] += 1U;
        }
        return;
    }
    int64_t i = 0;
    // A run may start or end inside a bin.
    const auto part = [&](int64_t until) {
        Sum acc            = 0;
        const int64_t bin  = (rel + i) / m;
        const int64_t from = i;
        for (; i < until; ++i) {
            acc += load(i);
        }
        sum[bin] += scale * static_cast<float>(acc);
        count[bin] += static_cast<uint32_t>(until - from);
    };
    if (rel % m != 0) {
        part(std::min(n, m - (rel % m)));
    }
    const int64_t bins = (n - i) / m;
    const int64_t base = i;
    float* const s     = sum + ((rel + i) / m);
    uint32_t* const c  = count + ((rel + i) / m);
    const auto whole   = [&](auto width) {
#pragma omp simd
        for (int64_t b = 0; b < bins; ++b) {
            Sum acc = 0;
            for (int q = 0; q < width; ++q) {
                acc += load(base + (b * width) + q);
            }
            s[b] += scale * static_cast<float>(acc);
            c[b] += static_cast<uint32_t>(width);
        }
    };
    if (bins > 0) {
        switch (m) {
        case 2:
            whole(std::integral_constant<int, 2>{});
            break;
        case 4:
            whole(std::integral_constant<int, 4>{});
            break;
        default:
            whole(m);
        }
        i += bins * m;
    }
    if (i < n) {
        part(n);
    }
}

// The same for blocks of a coarse level, which carry their own counts.
void add_blocks(const uint16_t* __restrict__ sums,
                const uint16_t* __restrict__ counts,
                int64_t rel,
                int64_t n,
                int m,
                float* __restrict__ sum,
                uint32_t* __restrict__ count) {
    if (rel % m == 0 && n % m == 0) {
        float* const s     = sum + (rel / m);
        uint32_t* const c  = count + (rel / m);
        const int64_t bins = n / m;
        const auto whole   = [&](auto width) {
#pragma omp simd
            for (int64_t b = 0; b < bins; ++b) {
                float acc    = 0.0F;
                uint32_t num = 0;
                for (int q = 0; q < width; ++q) {
                    acc += float_from_half(sums[(b * width) + q]);
                    num += counts[(b * width) + q];
                }
                s[b] += acc;
                c[b] += num;
            }
        };
        if (m == 2) {
            whole(std::integral_constant<int, 2>{});
        } else if (m == 4) {
            whole(std::integral_constant<int, 4>{});
        } else {
            whole(m);
        }
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        const int64_t bin = (rel + i) / m;
        sum[bin] += float_from_half(sums[i]);
        count[bin] += counts[i];
    }
}

// Calls `run(position, first, n)` for the contiguous pieces of blocks
// [first, last) in a circular row of `capacity`.
template <typename Run>
void for_pieces(int64_t first, int64_t last, int64_t capacity, Run run) {
    while (first < last) {
        const int64_t position = first % capacity;
        const int64_t n        = std::min(last - first, capacity - position);
        run(position, first, n);
        first += n;
    }
}

// Calls `run(first, last)` for the parts of samples [first, last) in which
// `chan` is unmasked.
template <typename Run>
void for_valid(const RingClock& clock,
               SizeType chan,
               int64_t first,
               int64_t last,
               Run run) {
    for (auto e = clock.epoch_of(first); first < last; ++e) {
        const int64_t until = e + 1 < clock.epochs.size()
                                  ? std::min(last, clock.epochs[e + 1].first)
                                  : last;
        if (until > first && clock.masks[clock.epochs[e].mask][chan] != 0) {
            run(first, until);
        }
        first = std::max(first, until);
    }
}

void add_level0(const HostRing& ring,
                SizeType chan,
                int64_t first,
                int64_t last,
                int64_t origin,
                int m,
                float* sum,
                uint32_t* count) {
    const auto capacity = static_cast<int64_t>(ring.clock.capacity[0]);
    const auto row      = chan * ring.clock.capacity[0];
    for_valid(ring.clock, chan, first, last, [&](int64_t a, int64_t b) {
        for_pieces(a, b, capacity, [&](int64_t at, int64_t from, int64_t n) {
            if (ring.packed) {
                const uint8_t* codes = ring.codes.get() + row + at;
                add_samples<int>(
                    [codes](int64_t i) {
                        return static_cast<int>(codes[i]) - kCodeMean;
                    },
                    from - origin, n, m, kCodeScale, sum, count);
            } else {
                const float* values = ring.values.get() + row + at;
                add_samples<float>([values](int64_t i) { return values[i]; },
                                   from - origin, n, m, 1.0F, sum, count);
            }
        });
    });
}

// One channel's window: valid sums and counts per time bin. Nothing outside
// the stored samples is added.
void gather_channel(const HostRing& ring,
                    SizeType chan,
                    int64_t block,
                    int level,
                    int m,
                    int64_t ntime,
                    float* sum,
                    uint32_t* count) {
    const auto& clock   = ring.clock;
    const auto factor   = level_factor(level);
    const int64_t have  = (clock.end + factor - 1) / factor;
    const int64_t first = std::max(block, clock.oldest(level) / factor);
    const int64_t last  = std::min(block + (ntime * m), have);
    if (first >= last) {
        return;
    }
    if (level == 0) {
        add_level0(ring, chan, first, last, block, m, sum, count);
        return;
    }
    const auto at  = static_cast<std::size_t>(level);
    const auto cap = clock.capacity[at];
    for_pieces(first, last, static_cast<int64_t>(cap),
               [&](int64_t position, int64_t from, int64_t n) {
                   const auto offset =
                       (chan * cap) + static_cast<SizeType>(position);
                   add_blocks(ring.sums[at].get() + offset,
                              ring.counts[at].get() + offset, from - block, n,
                              m, sum, count);
               });
}

// Clipped samples of a channel in blocks [first, last) of `level`: exact at
// level 0, by whole superblocks at the coarser ones.
SizeType clipped_samples(const HostRing& ring,
                         SizeType chan,
                         int64_t first,
                         int64_t last,
                         int level) {
    const auto& clock = ring.clock;
    const auto factor = level_factor(level);
    first             = std::max(first * factor, clock.oldest(level));
    last              = std::min(last * factor, clock.end);
    if (first >= last) {
        return 0;
    }
    SizeType total = 0;
    if (level == 0) {
        const auto cap = clock.capacity[0];
        for_pieces(first, last, static_cast<int64_t>(cap),
                   [&](int64_t at, int64_t, int64_t n) {
                       const uint8_t* codes = ring.codes.get() + (chan * cap) +
                                              static_cast<SizeType>(at);
                       uint32_t found       = 0;
                       for (int64_t i = 0; i < n; ++i) {
                           found += (codes[i] == 0 || codes[i] == kCodeMax)
                                        ? 1U
                                        : 0U;
                       }
                       total += found;
                   });
        return total;
    }
    constexpr auto kSamples = static_cast<int64_t>(kSuperblock);
    for (int64_t b = first / kSamples; b * kSamples < last; ++b) {
        total +=
            ring.clipped[(chan * ring.clipped_capacity) +
                         (static_cast<SizeType>(b) % ring.clipped_capacity)];
    }
    return total;
}

// Rebuilds the coarse levels of `chan` for every superblock the last push
// touched, from level 0. A superblock that is not complete yet is rebuilt by
// the next push, so blocks never lose samples at a gulp boundary. Blocks past
// the last sample are not written: their place still holds the oldest ones.
void build_pyramid(HostRing& ring, SizeType chan, int levels) {
    constexpr auto kSamples = static_cast<int64_t>(kSuperblock);
    const auto& clock       = ring.clock;
    std::array<float, kSuperblock / 4> sum{};
    std::array<uint32_t, kSuperblock / 4> count{};
    for (int64_t b = ring.push_start / kSamples; b * kSamples < clock.end;
         ++b) {
        const int64_t origin = b * kSamples;
        const int64_t first  = std::max(origin, clock.begin);
        const int64_t last   = std::min(origin + kSamples, clock.end);
        sum.fill(0.0F);
        count.fill(0);
        add_level0(ring, chan, first, last, origin, 4, sum.data(),
                   count.data());
        SizeType blocks = sum.size();
        for (int level = 1; level < levels; ++level, blocks /= 4) {
            if (level > 1) {
                for (SizeType i = 0; i < blocks; ++i) {
                    sum[i]   = (sum[4 * i] + sum[(4 * i) + 1]) +
                               (sum[(4 * i) + 2] + sum[(4 * i) + 3]);
                    count[i] = count[4 * i] + count[(4 * i) + 1] +
                               count[(4 * i) + 2] + count[(4 * i) + 3];
                }
            }
            const auto at  = static_cast<std::size_t>(level);
            const auto cap = clock.capacity[at];
            if (cap == 0) {
                continue;
            }
            const SizeType offset =
                (chan * cap) + ((static_cast<SizeType>(b) * blocks) % cap);
            const auto factor = level_factor(level);
            const auto filled =
                static_cast<SizeType>((last - origin + factor - 1) / factor);
            uint16_t* __restrict__ out_sum   = ring.sums[at].get() + offset;
            uint16_t* __restrict__ out_count = ring.counts[at].get() + offset;
#pragma omp simd
            for (SizeType i = 0; i < filled; ++i) {
                out_sum[i]   = half_from_float(sum[i]);
                out_count[i] = static_cast<uint16_t>(count[i]);
            }
        }
        if (ring.clipped) {
            ring.clipped[(chan * ring.clipped_capacity) +
                         (static_cast<SizeType>(b) % ring.clipped_capacity)] =
                static_cast<uint16_t>(
                    clipped_samples(ring, chan, first, last, 0));
        }
    }
}

int used_levels(const RingCapacity& capacity) {
    int levels = 1;
    for (int level = 1; level < kLevels; ++level) {
        if (capacity[static_cast<std::size_t>(level)] > 0) {
            levels = level + 1;
        }
    }
    return levels;
}

// Copies the new samples of one channel into level 0.
template <typename T, typename Copy>
void store_row(HostRing& ring, SizeType chan, T* store, Copy copy) {
    const auto cap = ring.clock.capacity[0];
    for_pieces(ring.push_start,
               ring.push_start + static_cast<int64_t>(ring.push_count),
               static_cast<int64_t>(cap),
               [&](int64_t at, int64_t from, int64_t n) {
                   copy(store + (chan * cap) + at,
                        static_cast<SizeType>(from - ring.push_start),
                        static_cast<SizeType>(n));
               });
}

void check_block(SizeType cells, SizeType nchans, SizeType stride, SizeType n) {
    if (n > stride || cells < nchans * stride) {
        throw std::invalid_argument(
            "cutouts: the block is shorter than its samples");
    }
}

// Value of rank `rank` (from 0) among the valid cells: a histogram of the
// upper 16 bits of the ordered keys finds its bin, a selection inside the bin
// the value.
float select_rank(std::span<const float> cells, SizeType rank) {
    thread_local std::vector<uint32_t> histogram;
    thread_local std::vector<uint32_t> keys;
    histogram.assign(SizeType{1} << 16U, 0U);
    for (const float x : cells) {
        if (x != kNoData) {
            ++histogram[ordered_key(x) >> 16U];
        }
    }
    uint32_t bin = 0;
    while (rank >= histogram[bin]) {
        rank -= histogram[bin++];
    }
    keys.clear();
    for (const float x : cells) {
        if (x != kNoData && (ordered_key(x) >> 16U) == bin) {
            keys.push_back(ordered_key(x));
        }
    }
    const auto at = keys.begin() + static_cast<std::ptrdiff_t>(rank);
    std::nth_element(keys.begin(), at, keys.end());
    return from_ordered_key(*at);
}

} // namespace

HostRing::HostRing(SizeType nchans,
                   const RingCapacity& capacity,
                   bool is_packed)
    : packed(is_packed) {
    clock.nchans   = nchans;
    clock.capacity = capacity;
    // Left uninitialised: nothing is read before it is written, and the
    // buffers are many GB on wide bands.
    if (packed) {
        codes = std::make_unique_for_overwrite<uint8_t[]>(nchans * capacity[0]);
    } else {
        values = std::make_unique_for_overwrite<float[]>(nchans * capacity[0]);
    }
    SizeType span = capacity[0];
    for (std::size_t level = 1; level < capacity.size(); ++level) {
        if (const auto cells = nchans * capacity[level]; cells > 0) {
            sums[level]   = std::make_unique_for_overwrite<uint16_t[]>(cells);
            counts[level] = std::make_unique_for_overwrite<uint16_t[]>(cells);
        }
        span =
            std::max(span, capacity[level] * static_cast<SizeType>(level_factor(
                                                 static_cast<int>(level))));
    }
    if (packed && used_levels(capacity) > 1) {
        // One more than the levels span: the newest one may be incomplete.
        clipped_capacity = (span / kSuperblock) + 1;
        clipped = std::make_unique_for_overwrite<uint16_t[]>(nchans *
                                                             clipped_capacity);
    }
}

SizeType HostRing::bytes() const noexcept {
    return ring_bytes(clock.capacity, clock.nchans,
                      packed ? 1 : sizeof(float)) +
           (clock.nchans * clipped_capacity * sizeof(uint16_t));
}

void HostRing::begin_push(int64_t start,
                          SizeType n,
                          std::span<const uint8_t> mask) {
    if (n + kSuperblock > clock.capacity[0]) {
        throw std::invalid_argument(
            "cutouts: the block is longer than the ring");
    }
    clock.advance(start, n, mask);
    push_start = start;
    push_count = n;
}

void HostRing::push_rows(SizeType first_chan,
                         SizeType nrows,
                         const uint8_t* rows,
                         SizeType stride) {
    const int levels = used_levels(clock.capacity);
#pragma omp parallel for schedule(static)
    for (SizeType r = 0; r < nrows; ++r) {
        const auto chan = first_chan + r;
        store_row(*this, chan, codes.get(),
                  [&](uint8_t* to, SizeType from, SizeType n) {
                      std::memcpy(to, rows + (r * stride) + from, n);
                  });
        build_pyramid(*this, chan, levels);
    }
}

void HostRing::push(int64_t start,
                    SizeType n,
                    std::span<const uint8_t> data,
                    SizeType stride,
                    std::span<const uint8_t> mask) {
    if (!packed) {
        throw std::logic_error("cutouts: this ring stores floats");
    }
    check_block(data.size(), clock.nchans, stride, n);
    begin_push(start, n, mask);
    push_rows(0, clock.nchans, data.data(), stride);
}

void HostRing::push(int64_t start,
                    SizeType n,
                    std::span<const float> data,
                    SizeType stride,
                    std::span<const uint8_t> mask) {
    check_block(data.size(), clock.nchans, stride, n);
    begin_push(start, n, mask);
    const int levels = used_levels(clock.capacity);
#pragma omp parallel for schedule(static)
    for (SizeType chan = 0; chan < clock.nchans; ++chan) {
        const float* row = data.data() + (chan * stride);
        if (packed) {
            store_row(*this, chan, codes.get(),
                      [&](uint8_t* to, SizeType from, SizeType count) {
                          const auto base = static_cast<uint64_t>(push_start) +
                                            static_cast<uint64_t>(from);
#pragma omp simd
                          for (SizeType i = 0; i < count; ++i) {
                              to[i] = prepare::codes::quantise_dithered(
                                  row[from + i], chan, base + i);
                          }
                      });
        } else {
            store_row(*this, chan, values.get(),
                      [&](float* to, SizeType from, SizeType count) {
                          std::memcpy(to, row + from, count * sizeof(float));
                      });
        }
        build_pyramid(*this, chan, levels);
    }
}

void SumCount::reset(SizeType rows, SizeType ntime) {
    sum.assign(rows * ntime, 0.0F);
    count.assign(rows * ntime, 0U);
}

SizeType gather_cpu(const HostRing& ring,
                    const Axis& axis,
                    const Band& band,
                    const Gather& gather,
                    SumCount* sub,
                    SumCount* rows,
                    SizeType rows_offset,
                    SizeType rows_ntime) {
    const auto ntime = static_cast<SizeType>(gather.ntime);
    const auto nfreq = band.row_first.size();
    std::vector<float> sum(ntime);
    std::vector<uint32_t> count(ntime);
    if (sub != nullptr) {
        sub->reset(band.nsub(), ntime);
    }
    if (rows != nullptr) {
        rows->reset(nfreq, rows_ntime);
    }
    SizeType clipped = 0;
    SizeType s       = 0; // sub-band and first row of the channel
    SizeType r       = 0;
    for (SizeType c = 0; c < band.nchan; ++c) {
        const auto chan = band.chan_lo + c;
        std::ranges::fill(sum, 0.0F);
        std::ranges::fill(count, 0U);
        const auto block = first_block(gather, axis.inv_f2[chan]);
        gather_channel(ring, chan, block, gather.level, gather.residual,
                       gather.ntime, sum.data(), count.data());
        const auto at = static_cast<int32_t>(c);
        while (band.sub_first[s + 1] <= at) {
            ++s;
        }
        if (sub != nullptr) {
            float* __restrict__ out_sum      = sub->sum.data() + (s * ntime);
            uint64_t* __restrict__ out_count = sub->count.data() + (s * ntime);
#pragma omp simd
            for (SizeType t = 0; t < ntime; ++t) {
                out_sum[t] += sum[t];
                out_count[t] += count[t];
            }
        }
        if (rows == nullptr) {
            continue;
        }
        if (ring.packed) {
            const auto from =
                block +
                static_cast<int64_t>(rows_offset *
                                     static_cast<SizeType>(gather.residual));
            clipped += clipped_samples(
                ring, chan, from,
                from + static_cast<int64_t>(
                           rows_ntime * static_cast<SizeType>(gather.residual)),
                gather.level);
        }
        while (band.row_last[r] <= at) {
            ++r;
        }
        for (SizeType f = r; f < nfreq && band.row_first[f] <= at; ++f) {
            const uint32_t w =
                band.weighted ? row_weight(static_cast<int64_t>(f), at,
                                           static_cast<int64_t>(nfreq),
                                           static_cast<int64_t>(band.nchan))
                              : 1U;
            const auto scale            = static_cast<float>(w);
            const uint64_t w2           = static_cast<uint64_t>(w) * w;
            const float* from_sum       = sum.data() + rows_offset;
            const uint32_t* from_count  = count.data() + rows_offset;
            float* __restrict__ out_sum = rows->sum.data() + (f * rows_ntime);
            uint64_t* __restrict__ out_count =
                rows->count.data() + (f * rows_ntime);
#pragma omp simd
            for (SizeType t = 0; t < rows_ntime; ++t) {
                out_sum[t] += scale * from_sum[t];
                out_count[t] += w2 * from_count[t];
            }
        }
    }
    return clipped;
}

namespace {
template <typename Count>
void significance_row(const float* __restrict__ sum,
                      const Count* __restrict__ count,
                      SizeType n,
                      float* __restrict__ out) {
#pragma omp simd
    for (SizeType i = 0; i < n; ++i) {
        // An empty cell divides by 1 and is then replaced: never 0 / 0.
        const auto num = static_cast<double>(count[i] == 0 ? 1U : count[i]);
        const auto z =
            static_cast<float>(static_cast<double>(sum[i]) / std::sqrt(num));
        out[i] = count[i] == 0 ? kNoData : z;
    }
}
} // namespace

void significance_cpu(const SumCount& in, std::span<float> out) {
    significance_row(in.sum.data(), in.count.data(), out.size(), out.data());
}

void gather_zerodm_cpu(const HostRing& zerodm,
                       const Gather& gather,
                       std::span<float> out) {
    const auto ntime = static_cast<SizeType>(gather.ntime);
    std::vector<float> sum(ntime, 0.0F);
    std::vector<uint32_t> count(ntime, 0U);
    gather_channel(zerodm, 0, first_block(gather.start, gather.level),
                   gather.level, gather.residual, gather.ntime, sum.data(),
                   count.data());
    significance_row(sum.data(), count.data(), ntime, out.data());
}

void dm_time_cpu(const Band& band,
                 const DmRows& rows,
                 const SumCount& sub,
                 SizeType ntime,
                 std::span<float> out) {
    const auto stride = ntime + (2 * static_cast<SizeType>(rows.pad));
    std::vector<float> sum(ntime);
    std::vector<uint64_t> count(ntime);
    for (int row = 0; row < rows.nrows; ++row) {
        std::ranges::fill(sum, 0.0F);
        std::ranges::fill(count, 0U);
        const double offset = row_offset(rows, row);
        for (SizeType s = 0; s < band.nsub(); ++s) {
            const auto from =
                (s * stride) +
                static_cast<SizeType>(rows.pad +
                                      row_shift(rows, offset, band.sub_inv[s]));
            const float* __restrict__ in_sum      = sub.sum.data() + from;
            const uint64_t* __restrict__ in_count = sub.count.data() + from;
            float* __restrict__ to_sum            = sum.data();
            uint64_t* __restrict__ to_count       = count.data();
#pragma omp simd
            for (SizeType t = 0; t < ntime; ++t) {
                to_sum[t] += in_sum[t];
                to_count[t] += in_count[t];
            }
        }
        significance_row(sum.data(), count.data(), ntime,
                         out.data() + (static_cast<SizeType>(row) * ntime));
    }
}

void exact_dm_time_cpu(const HostRing& ring,
                       const Axis& axis,
                       const Band& band,
                       const Gather& gather,
                       const DmRows& rows,
                       std::span<float> out) {
    const auto ntime       = static_cast<SizeType>(gather.ntime);
    const auto bin_samples = static_cast<double>(
        level_factor(gather.level) * static_cast<int64_t>(gather.residual));
    std::vector<float> sum(ntime);
    std::vector<uint32_t> count(ntime);
    for (int row = 0; row < rows.nrows; ++row) {
        std::ranges::fill(sum, 0.0F);
        std::ranges::fill(count, 0U);
        const double per_inv =
            rows.bins_per_dm * bin_samples * row_offset(rows, row);
        for (SizeType c = 0; c < band.nchan; ++c) {
            const auto chan  = band.chan_lo + c;
            const double inv = axis.inv_f2[chan];
            const double at  = gather.start +
                               (gather.slope * (inv - gather.inv_ref)) +
                               (per_inv * (inv - rows.inv_pivot));
            gather_channel(ring, chan, first_block(at, gather.level),
                           gather.level, gather.residual, gather.ntime,
                           sum.data(), count.data());
        }
        significance_row(sum.data(), count.data(), ntime,
                         out.data() + (static_cast<SizeType>(row) * ntime));
    }
}

void normalise_cpu(std::span<const float> plane,
                   SizeType nrows,
                   SizeType ncols,
                   PlaneOrder order,
                   config::CutoutDtype dtype,
                   std::byte* out) {
    SizeType valid = 0;
    for (const float x : plane) {
        valid += x != kNoData ? 1U : 0U;
    }
    double centre = 0.0;
    double scale  = 0.0; // 0 leaves an empty or constant plane at 0
    if (valid > 0) {
        centre = static_cast<double>(select_rank(plane, valid / 2));
        // About the median, so that a constant plane has exactly no spread.
        double sum     = 0.0;
        double squares = 0.0;
#pragma omp simd reduction(+ : sum, squares)
        for (SizeType i = 0; i < plane.size(); ++i) {
            const double d = plane[i] == kNoData
                                 ? 0.0
                                 : static_cast<double>(plane[i]) - centre;
            sum += d;
            squares += d * d;
        }
        const auto n          = static_cast<double>(valid);
        const double mean     = sum / n;
        const double variance = (squares / n) - (mean * mean);
        if (variance > 1.0e-24) {
            scale = 1.0 / std::sqrt(variance);
        }
    }
    const auto value = [&](float x) {
        return x == kNoData ? 0.0F
                            : static_cast<float>(
                                  (static_cast<double>(x) - centre) * scale);
    };
    const auto write = [&](auto store) {
        if (order == PlaneOrder::kRows) {
            for (SizeType i = 0; i < plane.size(); ++i) {
                store(i, value(plane[i]));
            }
            return;
        }
        // (frequency up, time) to (time, frequency down).
        for (SizeType t = 0; t < ncols; ++t) {
            for (SizeType f = 0; f < nrows; ++f) {
                store((t * nrows) + f,
                      value(plane[((nrows - 1 - f) * ncols) + t]));
            }
        }
    };
    if (dtype == config::CutoutDtype::kFloat16) {
        auto* to = reinterpret_cast<uint16_t*>(out);
        write([to](SizeType i, float x) { to[i] = half_from_float(x); });
    } else {
        auto* to = reinterpret_cast<float*>(out);
        write([to](SizeType i, float x) { to[i] = x; });
    }
}

} // namespace frost::output::cutout
