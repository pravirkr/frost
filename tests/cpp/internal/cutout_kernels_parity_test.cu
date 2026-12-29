// The device cutout kernels against lib/cpu/cutout_cpu.cpp.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <frost/common/config.hpp>

#include "lib/cuda/cutout_half.cuh"
#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/rfi_shared.hpp"

#include "device_fixture.cuh"
#include "support/cutouts.hpp"

using frost::SizeType;
using frost::config::CutoutConfig;
using frost::config::CutoutDtype;
using frost::config::DmtSpan;
using frost::test::cutout_candidate;
using frost::test::cutout_waterfall;
using frost::test::CutoutBand;
using namespace frost::output::cutout;

namespace {

__global__ void half_kernel(const float* in, uint16_t* out, int64_t n) {
    const int64_t i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n) {
        out[i] = device_half(in[i]);
    }
}

constexpr CutoutBand kBand{
    .nchans = 416, .fch1 = 4028.0, .foff = -8.0, .tsamp = 1.0e-3};

Axis axis_of(const CutoutBand& band) {
    return {band.nchans, band.fch1, band.foff, band.tsamp};
}

RingCapacity roomy(SizeType nsamps, SizeType gulp) {
    RingCapacity capacity{};
    for (int level = 0; level < kLevels; ++level) {
        capacity[static_cast<std::size_t>(level)] =
            (nsamps / static_cast<SizeType>(level_factor(level))) + 1;
    }
    return round_capacity(capacity, gulp);
}

std::vector<uint8_t> gulp_mask(SizeType nchans, SizeType gulp) {
    std::vector<uint8_t> mask(nchans, 1);
    for (SizeType c = 0; c < nchans; ++c) {
        mask[c] = (c + gulp) % 11 == 0 || (gulp == 1 && c < 40) ? 0 : 1;
    }
    return mask;
}

// Samples [start, start + n) of `data`, in rows of `stride`.
std::vector<float> block_of(const std::vector<float>& data,
                            SizeType nchans,
                            SizeType start,
                            SizeType n,
                            SizeType stride) {
    const auto nsamps = data.size() / nchans;
    std::vector<float> block(nchans * stride, 0.0F);
    for (SizeType c = 0; c < nchans; ++c) {
        std::copy_n(data.data() + (c * nsamps) + start, n,
                    block.data() + (c * stride));
    }
    return block;
}

// A batch in ordinary memory, filled so that a cell nobody writes shows.
struct OwnBatch {
    explicit OwnBatch(const PlaneLayout& layout)
        : bytes(layout.batch_bytes(), std::byte{0x55}) {
        batch.memory = PlaneMemory(bytes.data(), [](std::byte*) {});
        layout.assign(batch);
    }
    std::vector<std::byte> bytes;
    Batch batch;
};

// What CutoutPlan runs on the CPU for one candidate.
void cpu_planes(const HostRing& ring,
                const GeometryPlanner& planner,
                const CutoutConfig& cfg,
                const PlaneLayout& layout,
                const Geometry& g,
                SizeType slot,
                Batch& out) {
    const auto& axis = planner.axis();
    const auto& band = planner.band(g.band);
    SumCount sub;
    SumCount rows;
    std::vector<float> ft(cfg.nfreq * cfg.ntime);
    std::vector<float> dmt(cfg.ndm * cfg.ntime);
    const auto at = [&](std::size_t p) {
        return out.planes[p] +
               (slot * layout.plane_cells[p] * layout.cell_bytes);
    };
    gather_cpu(ring, axis, band, g.freq_time, nullptr, &rows, 0, cfg.ntime);
    significance_cpu(rows, ft);
    normalise_cpu(ft, cfg.nfreq, cfg.ntime, PlaneOrder::kTimeByFreqDown,
                  cfg.dtype, at(0));
    if (g.full_is_ft) {
        normalise_cpu(ft, cfg.nfreq, cfg.ntime, PlaneOrder::kTimeByFreqDown,
                      cfg.dtype, at(2));
    }
    if (g.dm_time_exact) {
        exact_dm_time_cpu(ring, axis, band, g.dm_time, g.rows, dmt);
    } else {
        gather_cpu(ring, axis, band, g.dm_time, &sub, nullptr, 0, 0);
        dm_time_cpu(band, g.rows, sub, cfg.ntime, dmt);
    }
    normalise_cpu(dmt, cfg.ndm, cfg.ntime, PlaneOrder::kRows, cfg.dtype, at(1));
    if (g.full_band >= 0 && !g.full_is_ft) {
        gather_cpu(ring, axis, planner.band(g.full_band), g.full, nullptr,
                   &rows, 0, cfg.ntime);
        significance_cpu(rows, ft);
        normalise_cpu(ft, cfg.nfreq, cfg.ntime, PlaneOrder::kTimeByFreqDown,
                      cfg.dtype, at(2));
    }
}

// Largest difference of a plane's cells. A binary16 cell may also round to
// the neighbouring value, so one unit in its last place is free.
double worst_difference(const Batch& a,
                        const Batch& b,
                        const PlaneLayout& layout,
                        std::size_t plane,
                        SizeType count) {
    double worst = 0.0;
    for (SizeType i = 0; i < count * layout.plane_cells[plane]; ++i) {
        float x     = 0.0F;
        float y     = 0.0F;
        double free = 0.0;
        if (layout.cell_bytes == 2) {
            x = float_from_half(
                reinterpret_cast<const uint16_t*>(a.planes[plane])[i]);
            y = float_from_half(
                reinterpret_cast<const uint16_t*>(b.planes[plane])[i]);
            const double top = std::max(std::abs(x), std::abs(y));
            free = std::ldexp(1.0, std::ilogb(std::max(top, 1.0e-4)) - 10);
        } else {
            x = reinterpret_cast<const float*>(a.planes[plane])[i];
            y = reinterpret_cast<const float*>(b.planes[plane])[i];
        }
        worst = std::max(worst, std::abs(static_cast<double>(x) - y) - free);
    }
    return worst;
}

} // namespace

TEST_CASE("the device rounds to binary16 as the host does",
          "[cutout][gpu][parity]") {
    if (!frost::test::have_device()) {
        SKIP("no GPU");
    }
    // Every half, both neighbours of every rounding boundary, and the rest of
    // the float range in steps.
    std::vector<float> in;
    for (uint32_t h = 0; h < 0x7C00U; ++h) {
        const float a   = float_from_half(static_cast<uint16_t>(h));
        const float b   = h == 0x7BFFU
                              ? 65536.0F
                              : float_from_half(static_cast<uint16_t>(h + 1));
        const float mid = 0.5F * (a + b);
        for (const float x : {a, mid, bits_float(float_bits(mid) - 1U),
                              bits_float(float_bits(mid) + 1U)}) {
            in.push_back(x);
            in.push_back(-x);
        }
    }
    for (uint32_t bits = 0; bits < 0x7F800000U; bits += 9973U) {
        in.push_back(bits_float(bits));
        in.push_back(bits_float(bits | 0x80000000U));
    }
    std::vector<uint16_t> device(in.size());
    const frost::test::Queue queue;
    const frost::gpu::DeviceVector<float> from(in.begin(), in.end());
    frost::gpu::DeviceVector<uint16_t> to(in.size());
    half_kernel<<<static_cast<unsigned>((in.size() + 255) / 256), 256, 0,
                  static_cast<cudaStream_t>(queue)>>>(
        frost::gpu::raw(from), frost::gpu::raw(to),
        static_cast<int64_t>(in.size()));
    FROST_CUDA_CHECK(cudaGetLastError());
    FROST_CUDA_CHECK(cudaMemcpyAsync(
        device.data(), frost::gpu::raw(to), in.size() * sizeof(uint16_t),
        cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(queue)));
    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
    SizeType wrong = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        wrong += device[i] != half_from_float(in[i]) ? 1U : 0U;
    }
    CHECK(wrong == 0);
}

TEST_CASE("device cutouts match the CPU ones", "[cutout][gpu][parity]") {
    if (!frost::test::have_device()) {
        SKIP("no GPU");
    }
    CutoutConfig cfg;
    cfg.dtype     = GENERATE(CutoutDtype::kFloat32, CutoutDtype::kFloat16);
    cfg.dmt_span  = GENERATE(DmtSpan::kZoomed, DmtSpan::kFetch);
    cfg.dmt_exact = GENERATE(false, true);
    const SizeType nsamps = 40000;
    const SizeType gulp   = 15000;
    const auto data       = cutout_waterfall(
        kBand, nsamps,
        {{.centre = 12000.0, .width = 6, .dm = 60.0, .amplitude = 30.0F}});
    const auto capacity = roomy(nsamps, gulp);
    HostRing host(kBand.nchans, capacity, false);
    DeviceEngine engine(frost::gpu::kBackend, 0, cfg, axis_of(kBand), true);
    engine.create_ring(capacity);
    RingClock clock;
    clock.nchans   = kBand.nchans;
    clock.capacity = capacity;
    const frost::test::Queue queue;
    const auto stream = dmt::Stream{static_cast<cudaStream_t>(queue)};
    for (SizeType start = 0; start < nsamps; start += gulp) {
        const auto n     = std::min(gulp, nsamps - start);
        const auto block = block_of(data, kBand.nchans, start, n, gulp);
        const auto mask  = gulp_mask(kBand.nchans, start / gulp);
        host.push(static_cast<int64_t>(start), n, std::span<const float>(block),
                  gulp, mask);
        frost::gpu::DeviceVector<float> device(block.begin(), block.end());
        clock.advance(static_cast<int64_t>(start), n, mask);
        engine.push(
            clock,
            {frost::gpu::raw(device), device.size(), {frost::gpu::kBackend, 0}},
            gulp, static_cast<int64_t>(start), n, stream);
    }

    // A bright burst, wide and narrow ones, sub-bands, few channels, and
    // windows past both ends of the data.
    GeometryPlanner planner(cfg, axis_of(kBand), true, 0.0);
    std::vector<Geometry> geometry;
    for (const auto& b : std::vector<frost::test::CutoutBurst>{
             {.centre = 12000.0, .width = 6, .dm = 60.0},
             {.centre = 20000.0, .width = 1, .dm = 0.0},
             {.centre = 20.0, .width = 9, .dm = 30.0},
             {.centre = 39800.0, .width = 30, .dm = 12.0},
             {.centre  = 15010.0,
              .width   = 100,
              .dm      = 100.0,
              .chan_lo = 0,
              .chan_hi = 104},
             {.centre  = 22000.0,
              .width   = 700,
              .dm      = 41.0,
              .chan_lo = 208,
              .chan_hi = 416},
             // With 0 to twice its DM, a coarser DM-time bin.
             {.centre = 25000.0, .width = 2, .dm = 200.0}}) {
        geometry.push_back(planner.plan(cutout_candidate(kBand, b)));
    }
    REQUIRE((geometry.back().tfactor_dmt > geometry.back().tfactor_ft) ==
            (cfg.dmt_span == DmtSpan::kFetch && !cfg.dmt_exact));
    const PlaneLayout layout(cfg, true);
    OwnBatch cpu(layout);
    OwnBatch gpu(layout);
    const SizeType first = 3; // not the start of the batch
    std::vector<DeviceItem> items;
    for (std::size_t i = 0; i < geometry.size(); ++i) {
        REQUIRE(clock.holds(geometry[i]));
        cpu_planes(host, planner, cfg, layout, geometry[i], first + i,
                   cpu.batch);
        items.push_back({.geometry = &geometry[i], .slot = first + i});
    }
    (void)engine.execute(planner.bands(), clock, items, gpu.batch);
    CHECK(engine.device_bytes() > 0);
    // Planes have unit variance. Coarse blocks are stored as binary16, whose
    // last bit is worth more than the tolerance of full-resolution planes.
    const double coarse = 2.0e-3;
    const double fine   = 1.0e-4;
    for (std::size_t p = 0; p < 3; ++p) {
        INFO("plane " << p);
        CHECK(worst_difference(cpu.batch, gpu.batch, layout, p,
                               first + geometry.size()) < coarse);
    }
    // Full-resolution candidates alone: the tight tolerance.
    for (const std::size_t i : {0U, 1U, 2U}) {
        for (std::size_t p = 0; p < 3; ++p) {
            Batch a = cpu.batch;
            Batch b = gpu.batch;
            const auto skip =
                (first + i) * layout.plane_cells[p] * layout.cell_bytes;
            a.planes[p] += skip;
            b.planes[p] += skip;
            INFO("candidate " << i << ", plane " << p);
            if (geometry[i].tfactor_dmt == geometry[i].tfactor_ft) {
                CHECK(worst_difference(a, b, layout, p, 1) < fine);
            }
        }
    }

    // Stage 1 on the host and the rest on the device: the running search.
    OwnBatch staged(layout);
    const auto buffers = engine.staging(planner.bands(), items);
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& g    = geometry[i];
        const auto& band = planner.band(g.band);
        SumCount sub;
        SumCount rows;
        gather_cpu(host, planner.axis(), band, g.freq_time, nullptr, &rows, 0,
                   cfg.ntime);
        significance_cpu(rows, buffers[i].freq_time);
        if (g.dm_time_exact) {
            exact_dm_time_cpu(host, planner.axis(), band, g.dm_time, g.rows,
                              buffers[i].dm_time);
        } else {
            gather_cpu(host, planner.axis(), band, g.dm_time, &sub, nullptr, 0,
                       0);
            REQUIRE(buffers[i].sum.size() == sub.sum.size());
            std::ranges::copy(sub.sum, buffers[i].sum.begin());
            std::ranges::copy(sub.count, buffers[i].count.begin());
        }
        if (!g.full_is_ft) {
            gather_cpu(host, planner.axis(), planner.band(g.full_band), g.full,
                       nullptr, &rows, 0, cfg.ntime);
            significance_cpu(rows, buffers[i].full);
        }
    }
    (void)engine.execute_staged(planner.bands(), items, staged.batch);
    for (std::size_t p = 0; p < 3; ++p) {
        INFO("staged plane " << p);
        CHECK(worst_difference(cpu.batch, staged.batch, layout, p,
                               first + geometry.size()) < fine);
    }
}

TEST_CASE("a ring shorter than a gulp gives the planes of a long one",
          "[cutout][gpu][parity]") {
    if (!frost::test::have_device()) {
        SKIP("no GPU");
    }
    // `frost cutout` of a few candidates: each coarse level keeps only what
    // the candidate needs, while a push rebuilds a whole gulp.
    const CutoutBand band{
        .nchans = 16, .fch1 = 1484.0, .foff = -32.0, .tsamp = 1.0e-3};
    const auto width = GENERATE(SizeType{16}, SizeType{62}, SizeType{256},
                                SizeType{1024}, SizeType{4096});
    const CutoutConfig cfg;
    const auto factor = static_cast<SizeType>(time_factor(width));
    // Longer than the window, and ending inside blocks of every level.
    const SizeType gulp   = std::max<SizeType>(20000, 600 * factor) + 777;
    const SizeType nsamps = 2 * gulp;
    const auto data       = cutout_waterfall(band, nsamps, {});
    const auto axis       = axis_of(band);
    GeometryPlanner planner(cfg, axis, false, 0.0);
    const auto candidate = [&](double centre) {
        return planner.plan(cutout_candidate(
            band, {.centre = centre, .width = width, .dm = 60.0}));
    };
    const auto mask = [&](SizeType start) {
        return gulp_mask(band.nchans, start / gulp);
    };

    HostRing all(band.nchans, roomy(nsamps, gulp), false);
    for (SizeType start = 0; start < nsamps; start += gulp) {
        all.push(static_cast<int64_t>(start), gulp,
                 std::span<const float>(
                     block_of(data, band.nchans, start, gulp, gulp)),
                 gulp, mask(start));
    }

    const frost::test::Queue queue;
    const auto stream   = dmt::Stream{static_cast<cudaStream_t>(queue)};
    const double middle = 1.4 * static_cast<double>(gulp);
    const auto room     = static_cast<double>(static_cast<int64_t>(nsamps) -
                                              candidate(middle).samples.last);
    REQUIRE(room > 0.0);
    const PlaneLayout layout(cfg, false);
    // From the very end of the gulp backwards.
    for (const double back : {1.0, 0.1 * room, 0.5 * room, room}) {
        INFO("width " << width << ", " << back << " samples before the end");
        const auto g = candidate(std::floor(middle + room - back));
        RingCapacity capacity{};
        for (int level = 0; level < kLevels; ++level) {
            const auto at    = static_cast<std::size_t>(level);
            const auto block = level_factor(level);
            if (!g.need[at].empty()) {
                capacity[at] = static_cast<SizeType>(
                    ((static_cast<int64_t>(nsamps) + block - 1) / block) -
                    (std::max<int64_t>(g.need[at].first, 0) / block));
            }
        }
        capacity = round_capacity(capacity, gulp);
        HostRing host(band.nchans, capacity, false);
        DeviceEngine engine(frost::gpu::kBackend, 0, cfg, axis, false);
        engine.create_ring(capacity);
        for (SizeType start = 0; start < nsamps; start += gulp) {
            const auto block = block_of(data, band.nchans, start, gulp, gulp);
            host.push(static_cast<int64_t>(start), gulp,
                      std::span<const float>(block), gulp, mask(start));
            frost::gpu::DeviceVector<float> device(block.begin(), block.end());
            engine.push(host.clock,
                        {frost::gpu::raw(device),
                         device.size(),
                         {frost::gpu::kBackend, 0}},
                        gulp, static_cast<int64_t>(start), gulp, stream);
        }
        REQUIRE(host.clock.holds(g));
        OwnBatch want(layout);
        OwnBatch cpu(layout);
        OwnBatch gpu(layout);
        cpu_planes(all, planner, cfg, layout, g, 0, want.batch);
        cpu_planes(host, planner, cfg, layout, g, 0, cpu.batch);
        const DeviceItem item{.geometry = &g, .slot = 0};
        (void)engine.execute(planner.bands(), host.clock, {&item, 1},
                             gpu.batch);
        for (std::size_t p = 0; p < 2; ++p) {
            INFO("plane " << p);
            CHECK(worst_difference(want.batch, cpu.batch, layout, p, 1) == 0.0);
            CHECK(worst_difference(want.batch, gpu.batch, layout, p, 1) <
                  2.0e-3);
        }
    }
}

TEST_CASE("a device waterfall arrives in the host ring as its codes",
          "[cutout][gpu][parity]") {
    if (!frost::test::have_device()) {
        SKIP("no GPU");
    }
    const SizeType stride = 200000; // several tiles
    const SizeType n      = 150000;
    const auto data       = cutout_waterfall(kBand, stride, {});
    const auto capacity   = round_capacity({n, n / 4, 0, 0, 0, 0}, n);
    const std::vector<uint8_t> mask(kBand.nchans, 1);
    HostRing direct(kBand.nchans, capacity, true);
    direct.push(0, n, std::span<const float>(data), stride, mask);

    const frost::test::Queue queue;
    const auto stream = dmt::Stream{static_cast<cudaStream_t>(queue)};
    const dmt::Device where{frost::gpu::kBackend, 0};
    CodeDownload download(frost::gpu::kBackend, 0);
    frost::gpu::DeviceVector<float> floats(data.begin(), data.end());
    HostRing from_floats(kBand.nchans, capacity, true);
    from_floats.begin_push(0, n, mask);
    download.execute(dmt::DeviceSpan<const float>(frost::gpu::raw(floats),
                                                  floats.size(), where),
                     stride, from_floats, stream);

    std::vector<uint8_t> codes(data.size());
    std::ranges::transform(data, codes.begin(), [](float x) {
        return frost::prepare::codes::quantise(x);
    });
    HostRing direct_codes(kBand.nchans, capacity, true);
    direct_codes.push(0, n, std::span<const uint8_t>(codes), stride, mask);
    frost::gpu::DeviceVector<uint8_t> bytes(codes.begin(), codes.end());
    HostRing from_codes(kBand.nchans, capacity, true);
    from_codes.begin_push(0, n, mask);
    download.execute(dmt::DeviceSpan<const uint8_t>(frost::gpu::raw(bytes),
                                                    bytes.size(), where),
                     stride, from_codes, stream);
    const std::array<std::pair<const HostRing*, const HostRing*>, 2> pairs{
        {{&from_floats, &direct}, {&from_codes, &direct_codes}}};
    for (const auto& [ring, expected] : pairs) {
        SizeType wrong = 0;
        for (SizeType c = 0; c < kBand.nchans; ++c) {
            wrong +=
                std::memcmp(ring->codes.get() + (c * capacity[0]),
                            expected->codes.get() + (c * capacity[0]), n) == 0
                    ? 0U
                    : 1U;
            wrong += std::memcmp(ring->sums[1].get() + (c * capacity[1]),
                                 expected->sums[1].get() + (c * capacity[1]),
                                 n / 4 * 2) == 0
                         ? 0U
                         : 1U;
        }
        CHECK(wrong == 0);
    }
}
