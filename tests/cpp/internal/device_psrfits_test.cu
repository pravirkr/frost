#include "lib/prepare/device_psrfits.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <psrio/formats/psrfits/reader.hpp>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/prepare/device_rfi.hpp"

using Catch::Matchers::ContainsSubstring;
using frost::DataType;
using frost::SizeType;
using frost::pipeline::device::DevicePsrfitsDecoder;
using frost::pipeline::device::DeviceRfi;
using psrio::formats::psrfits::RawCalibration;
using psrio::formats::psrfits::RawLayout;
using psrio::formats::psrfits::RawSegment;

namespace {

#if defined(FROST_ENABLE_HIP)
constexpr auto kBackend = dmt::Backend::kHIP;
#else
constexpr auto kBackend = dmt::Backend::kCUDA;
#endif

bool have_device() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

RawCalibration make_calibration(const RawLayout& layout,
                                std::span<const SizeType> seg_lengths,
                                uint32_t seed) {
    RawCalibration cal;
    SizeType cursor = 0;
    for (const SizeType len : seg_lengths) {
        cal.segments.push_back(RawSegment{cursor, len});
        cursor += len;
    }
    if (!layout.calibrated) {
        return cal;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> scl_dist(0.25F, 2.5F);
    std::uniform_real_distribution<float> off_dist(-10.0F, 10.0F);
    const std::size_t nseg = cal.segments.size();
    const std::size_t per_row =
        static_cast<std::size_t>(layout.npol * layout.nchan);
    const std::size_t nchan = static_cast<std::size_t>(layout.nchan);
    cal.scales.resize(nseg * per_row);
    cal.offsets.resize(nseg * per_row);
    cal.weights.resize(nseg * nchan);
    for (float& v : cal.scales) {
        v = scl_dist(rng);
    }
    for (float& v : cal.offsets) {
        v = off_dist(rng);
    }
    for (std::size_t i = 0; i < cal.weights.size(); ++i) {
        cal.weights[i] = (i % 17 == 0) ? 0.0F : ((i % 5 == 0) ? 0.5F : 1.0F);
    }
    return cal;
}

std::vector<std::byte>
make_raw_bytes(const RawLayout& layout, SizeType nsamps, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> byte_dist(0, 255);
    std::vector<std::byte> out(nsamps *
                               static_cast<SizeType>(layout.sample_bytes));
    for (std::byte& b : out) {
        b = static_cast<std::byte>(byte_dist(rng));
    }
    return out;
}

} // namespace

TEST_CASE("GPU PSRFITS raw decode matches psrio::decode_raw across layouts",
          "[gpu][parity][psrfits]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    struct LayoutCase {
        const char* name;
        int nbits;
        std::uint64_t npol;
        std::uint64_t pol0;
        bool sum;
        bool signint;
        bool little_endian;
        bool calibrated;
        float zero;
    };
    const LayoutCase cases[] = {
        {"u8 AABBCRCI calibrated", 8, 4, 0, true, false, false, true, 128.0F},
        {"u8 AABB calibrated", 8, 2, 0, true, false, false, true, 64.0F},
        {"u8 INTEN calibrated", 8, 1, 0, false, false, false, true, 0.0F},
        {"u8 AABBCRCI uncalibrated", 8, 4, 0, true, false, false, false, 0.0F},
        {"i8 AABBCRCI calibrated", 8, 4, 0, true, true, false, true, 12.5F},
        {"i8 INTEN uncalibrated", 8, 1, 0, false, true, false, false, 0.0F},
        {"i16 BE AABB calibrated", 16, 2, 0, true, false, false, true, 0.0F},
        {"i16 LE AABBCRCI calibrated", 16, 4, 0, true, false, true, true, 0.0F},
        {"i16 BE INTEN uncalibrated", 16, 1, 0, false, false, false, false,
         0.0F},
        {"i16 LE single pol1 calibrated", 16, 4, 1, false, false, true, true,
         0.0F},
    };
    constexpr SizeType kNchan = 193; // non-multiple of warp/block size
    const bool fswap          = GENERATE(false, true);

    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));

    for (const auto& lc : cases) {
        INFO(lc.name << " fswap=" << fswap);
        RawLayout layout;
        layout.nchan = kNchan;
        layout.npol  = lc.npol;
        layout.nbits = lc.nbits;
        layout.sample_bytes =
            lc.npol * kNchan * static_cast<std::uint64_t>(lc.nbits / 8);
        layout.pol0          = lc.pol0;
        layout.sum           = lc.sum;
        layout.signint       = lc.signint;
        layout.little_endian = lc.little_endian;
        layout.calibrated    = lc.calibrated;
        layout.zero          = lc.zero;

        // Decode in two chunks with uneven multi-row segments and a short tail.
        const std::vector<SizeType> segs_a{13, 29, 7}; // 49 samples
        const std::vector<SizeType> segs_b{19, 5};     // 24 samples
        const SizeType ns_a  = 49;
        const SizeType ns_b  = 24;
        const SizeType total = ns_a + ns_b;

        const auto cal_a = make_calibration(layout, segs_a, 101);
        const auto cal_b = make_calibration(layout, segs_b, 202);
        const auto raw_a = make_raw_bytes(layout, ns_a, 303);
        const auto raw_b = make_raw_bytes(layout, ns_b, 404);

        std::vector<float> ref(total * kNchan, 0.0F);
        psrio::formats::psrfits::decode_raw(
            layout, raw_a, cal_a, std::span<float>(ref.data(), ns_a * kNchan));
        psrio::formats::psrfits::decode_raw(
            layout, raw_b, cal_b,
            std::span<float>(ref.data() + (ns_a * kNchan), ns_b * kNchan));
        if (fswap) {
            for (SizeType s = 0; s < total; ++s) {
                std::reverse(ref.begin() +
                                 static_cast<std::ptrdiff_t>(s * kNchan),
                             ref.begin() +
                                 static_cast<std::ptrdiff_t>((s + 1) * kNchan));
            }
        }

        frost::gpu::DeviceVector<float> d_out(total * kNchan, 0.0F);
        dmt::DeviceSpan<float> out_span(thrust::raw_pointer_cast(d_out.data()),
                                        d_out.size(), {kBackend, 0});
        DevicePsrfitsDecoder decoder(kBackend, 0, layout, fswap, ns_a, true);
        std::memcpy(decoder.pinned_host(0).data(), raw_a.data(), raw_a.size());
        decoder.decode_chunk(0, ns_a, cal_a, out_span, 0, dmt::Stream(queue));
        std::memcpy(decoder.pinned_host(1).data(), raw_b.data(), raw_b.size());
        decoder.decode_chunk(1, ns_b, cal_b, out_span, ns_a,
                             dmt::Stream(queue));

        std::vector<float> got(total * kNchan, 0.0F);
        FROST_CUDA_CHECK(cudaMemcpyAsync(got.data(), out_span.data(),
                                         got.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, queue));
        FROST_CUDA_CHECK(cudaStreamSynchronize(queue));

        // Tolerance accounts for single-precision FMA vs non-FMA rounding
        // before cancellation of the two polarisations (D-2): ~1-2 ULPs of
        // the input-scaled product magnitude.
        const float mag_bound = (lc.nbits == 16 ? 32768.0F : 256.0F) *
                                (lc.calibrated ? 2.5F : 1.0F);
        const float tol       = 1.0e-5F * mag_bound;
        for (SizeType i = 0; i < got.size(); ++i) {
            const float diff = std::abs(got[i] - ref[i]);
            if (diff > tol) {
                FAIL_CHECK("mismatch at " << i << ": got " << got[i] << " ref "
                                          << ref[i] << " (tol " << tol << ")");
                break;
            }
        }
    }

    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
}

TEST_CASE("DeviceRfi::execute_device matches execute and rejects NaN",
          "[gpu][parity][psrfits]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    constexpr SizeType kNchans = 64;
    constexpr SizeType kBlock  = 256;
    constexpr SizeType kValid  = 200;
    frost::prepare::rfi::BlockLayout layout;
    layout.nchans     = kNchans;
    layout.max_nsamps = kBlock;
    layout.dtype      = DataType::kFloat32;
    layout.tsamp      = 1.0e-3;
    layout.f0         = 1500.0;
    layout.df         = -1.0;

    frost::prepare::rfi::RfiConfig cfg;
    cfg.moments.enabled = true;
    cfg.iqrm.enabled    = true;
    cfg.zero_dm         = frost::prepare::rfi::ZeroDMMode::kPoly;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(100.0F, 8.0F);
    std::vector<float> floats(kValid * kNchans);
    for (float& v : floats) {
        v = dist(rng);
    }
    std::vector<uint8_t> bytes(floats.size() * sizeof(float));
    std::memcpy(bytes.data(), floats.data(), bytes.size());

    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));

    DeviceRfi host_upload(kBackend, 0, cfg, layout, 0.1F);
    const auto r_host = host_upload.execute(bytes, kNchans * sizeof(float),
                                            kValid, kBlock, dmt::Stream(queue));
    const auto v_host = host_upload.normalize_to_fdmt(kNchans, kBlock, kValid,
                                                      true, dmt::Stream(queue));
    std::vector<float> out_host(v_host.size());
    FROST_CUDA_CHECK(cudaMemcpyAsync(out_host.data(), v_host.data(),
                                     v_host.size_bytes(),
                                     cudaMemcpyDeviceToHost, queue));
    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));

    DeviceRfi dev_resident(kBackend, 0, cfg, layout, 0.1F);
    auto dev_in = dev_resident.input_float_buffer(kBlock);
    FROST_CUDA_CHECK(cudaMemcpyAsync(dev_in.data(), floats.data(),
                                     floats.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, queue));
    const auto r_dev =
        dev_resident.execute_device(kValid, kBlock, dmt::Stream(queue));
    const auto v_dev = dev_resident.normalize_to_fdmt(kNchans, kBlock, kValid,
                                                      true, dmt::Stream(queue));
    std::vector<float> out_dev(v_dev.size());
    FROST_CUDA_CHECK(cudaMemcpyAsync(out_dev.data(), v_dev.data(),
                                     v_dev.size_bytes(), cudaMemcpyDeviceToHost,
                                     queue));
    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));

    REQUIRE(r_dev.channel_mask == r_host.channel_mask);
    CHECK(r_dev.report.chans_masked == r_host.report.chans_masked);
    CHECK(r_dev.report.samps_flagged == r_host.report.samps_flagged);
    CHECK(r_dev.report.cells_narrow == r_host.report.cells_narrow);
    CHECK(out_dev == out_host);

    // Non-finite decoded float32 sample must be rejected before statistics.
    floats[5 * kNchans + 3] = std::numeric_limits<float>::quiet_NaN();
    FROST_CUDA_CHECK(cudaMemcpyAsync(dev_in.data(), floats.data(),
                                     floats.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, queue));
    CHECK_THROWS_WITH(
        dev_resident.execute_device(kValid, kBlock, dmt::Stream(queue)),
        ContainsSubstring("non-finite"));

    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
}
