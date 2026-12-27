#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <frost/common/numeric.hpp>
#include <frost/prepare/rfi.hpp>

#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/device.hpp"
#include "lib/internal/rfi_shared.hpp"

using frost::DataType;
using frost::SizeType;
using frost::pipeline::device::DeviceRfi;
using frost::pipeline::device::kFloatFillAbsTol;
using frost::prepare::rfi::BlockLayout;
using frost::prepare::rfi::ChannelRange;
using frost::prepare::rfi::FillMode;
using frost::prepare::rfi::RFICleaner;
using frost::prepare::rfi::RfiConfig;
using frost::prepare::rfi::ZeroDMMode;

namespace {

// fill=noise, zero-DM, zdot and equalise are tolerance-only. This is the
// absolute margin a device comparison of those passes must use on the
// unpacked sample. The default integer neighbour path below is bit-exact.
constexpr float kNamedFloatFillTol = 1.0e-3F;

BlockLayout layout_for(SizeType nchans, SizeType nsamps, DataType dtype) {
    BlockLayout layout;
    layout.nchans     = nchans;
    layout.max_nsamps = nsamps;
    layout.dtype      = dtype;
    layout.tsamp      = 1.0e-3F;
    layout.f0         = 1500.0;
    layout.df         = -1.0;
    return layout;
}

// A missing device is a skip; any other CUDA/HIP failure must fail the test.
bool have_device() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint8_t noise_byte(SizeType t, SizeType c) {
    uint32_t x = static_cast<uint32_t>((t * 131U) + (c * 17U) + 3U);
    x          = (x * 1664525U) + 1013904223U;
    return static_cast<uint8_t>(40U + (x % 50U));
}

#if defined(FROST_ENABLE_HIP)
constexpr auto kBackend = dmt::Backend::kHIP;
#else
constexpr auto kBackend = dmt::Backend::kCUDA;
#endif

// One device clean of `nsamps` rows into a `block`-sample waterfall,
// copied back for comparison with RFICleaner::execute_normalized.
std::vector<float>
device_normalized(DeviceRfi& device,
                  const std::vector<uint8_t>& rows,
                  SizeType nchans,
                  SizeType row_bytes,
                  SizeType nsamps,
                  SizeType block,
                  bool flip,
                  cudaStream_t queue,
                  frost::pipeline::device::RfiDeviceOutput* out = nullptr) {
    auto result =
        device.execute(rows, row_bytes, nsamps, block, dmt::Stream(queue));
    const auto view = device.normalize_to_fdmt(nchans, block, nsamps, flip,
                                               dmt::Stream(queue));
    std::vector<float> got(view.size());
    FROST_CUDA_CHECK(cudaMemcpyAsync(got.data(), view.data(), view.size_bytes(),
                                     cudaMemcpyDeviceToHost, queue));
    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
    if (out != nullptr) {
        *out = std::move(result);
    }
    return got;
}

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    float worst = 0.0F;
    for (SizeType i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    return worst;
}

} // namespace

TEST_CASE("device RFI rejects what RFICleaner rejects", "[gpu][parity]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    auto layout = layout_for(16, 256, DataType::kUInt8);
    layout.df   = 0.0;
    RfiConfig cfg;
    cfg.kadane_spectrum.enabled = true;
    CHECK_THROWS_AS(RFICleaner(cfg, layout, 0.05F), std::invalid_argument);
    CHECK_THROWS_AS(DeviceRfi(kBackend, 0, cfg, layout, 0.05F),
                    std::invalid_argument);
}

TEST_CASE("float RFI fills name an absolute tolerance", "[gpu][parity]") {
    REQUIRE(kFloatFillAbsTol == kNamedFloatFillTol);
}

TEST_CASE("device integer neighbour RFI matches RFICleaner", "[gpu][parity]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    constexpr SizeType kNchans = 64;
    constexpr SizeType kNsamps = 200;
    constexpr float kBaseline  = 0.05F;
    const auto layout          = layout_for(kNchans, kNsamps, DataType::kUInt8);
    RfiConfig cfg;
    cfg.zap_chans.push_back(ChannelRange{0, 0});
    // Either detector may be off, and the broad-band one may search wider
    // boxcars; every combination stays on the device path.
    cfg.narrow.enabled   = GENERATE(true, false);
    cfg.broad.enabled    = GENERATE(true, false);
    cfg.broad.boxcar_max = GENERATE(SizeType{1}, SizeType{8});
    INFO("narrow " << cfg.narrow.enabled << " broad " << cfg.broad.enabled
                   << " boxcar " << cfg.broad.boxcar_max);

    std::vector<uint8_t> gulp(kNsamps * kNchans, 0);
    for (SizeType t = 0; t < kNsamps; ++t) {
        for (SizeType c = 0; c < kNchans; ++c) {
            gulp[(t * kNchans) + c] = noise_byte(t, c);
        }
    }
    for (SizeType t = 0; t < kNsamps; ++t) {
        gulp[(t * kNchans) + 4] = 255;
    }
    for (SizeType c = 0; c < kNchans; ++c) {
        gulp[(80 * kNchans) + c] = 255;
    }
    gulp[(20 * kNchans) + 9]   = 255;
    gulp[(21 * kNchans) + 9]   = 0;
    gulp[(120 * kNchans) + 15] = 255;

    std::vector<uint8_t> tiny(3 * kNchans, 80);
    const bool flip = layout.df < 0.0;
    std::vector<float> tiny_got;
    std::vector<float> got;
    frost::pipeline::device::RfiDeviceOutput tiny_out;
    frost::pipeline::device::RfiDeviceOutput full_out;
    {
        cudaStream_t queue = nullptr;
        FROST_CUDA_CHECK(
            cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
        DeviceRfi device(kBackend, 0, cfg, layout, kBaseline);
        tiny_got = device_normalized(device, tiny, kNchans, kNchans, 3, 3, flip,
                                     queue, &tiny_out);
        got      = device_normalized(device, gulp, kNchans, kNchans, kNsamps,
                                     kNsamps, flip, queue, &full_out);
        FROST_CUDA_CHECK(cudaStreamDestroy(queue));
    }

    RFICleaner host(cfg, layout, kBaseline);
    auto tiny_host       = tiny;
    auto gulp_host       = gulp;
    const auto tiny_view = host.execute_normalized(tiny_host);
    const std::vector<float> tiny_want(tiny_view.begin(), tiny_view.end());
    const auto view      = host.execute_normalized(gulp_host);
    const auto host_mask = host.channel_mask();
    const auto& hr       = host.report();

    CHECK(max_abs_diff(tiny_got, tiny_want) <= kFloatFillAbsTol);
    REQUIRE(tiny_out.channel_mask.size() == kNchans);
    REQUIRE(std::equal(full_out.channel_mask.begin(),
                       full_out.channel_mask.end(), host_mask.begin(),
                       host_mask.end()));
    REQUIRE(full_out.report.chans_masked == hr.chans_masked);
    REQUIRE(full_out.report.samps_flagged == hr.samps_flagged);
    REQUIRE(full_out.report.cells_narrow == hr.cells_narrow);
    REQUIRE(full_out.report.fill_fallbacks == hr.fill_fallbacks);
    CHECK(max_abs_diff(got, view) <= kFloatFillAbsTol);
}

// Per-row rescaled input (CryoPAF/Boreas 2-bit PSRFITS after 8-bit
// requantisation): a channel railed at one code with rare excursions, and
// every channel's level and gain jumping at a calibration window boundary
// right before a broad-band burst. Device and host must agree, and refills
// must arrive in noise units.
TEST_CASE("device RFI matches RFICleaner on railed and rescaled channels",
          "[gpu][parity]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    constexpr SizeType kNchans = 64;
    constexpr SizeType kNsamps = 4096;
    constexpr float kBaseline  = 1.0F; // windows of 1000 samples
    const auto layout          = layout_for(kNchans, kNsamps, DataType::kUInt8);
    RfiConfig cfg;
    cfg.broad.enabled  = true;
    cfg.narrow.enabled = GENERATE(true, false);
    INFO("narrow " << cfg.narrow.enabled);
    std::vector<uint8_t> gulp(kNsamps * kNchans, 0);
    for (SizeType t = 0; t < kNsamps; ++t) {
        for (SizeType c = 0; c < kNchans; ++c) {
            const auto x = noise_byte(t, c);
            // Window 0: a tenth of the gain at a fifth of the level.
            gulp[(t * kNchans) + c] =
                t < 1000 ? static_cast<uint8_t>(8U + ((x - 40U) / 10U)) : x;
        }
        // Railed channel: code 0 but for rare 5s and 20s.
        gulp[(t * kNchans) + 7] = t % 31 == 0 ? 5 : (t % 337 == 0 ? 20 : 0);
    }
    for (SizeType t = 1002; t < 1006; ++t) {
        for (SizeType c = 0; c < kNchans; ++c) {
            gulp[(t * kNchans) + c] = 255;
        }
    }
    const bool flip = layout.df < 0.0;
    std::vector<float> got;
    frost::pipeline::device::RfiDeviceOutput out;
    {
        cudaStream_t queue = nullptr;
        FROST_CUDA_CHECK(
            cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
        DeviceRfi device(kBackend, 0, cfg, layout, kBaseline);
        got = device_normalized(device, gulp, kNchans, kNchans, kNsamps,
                                kNsamps, flip, queue, &out);
        FROST_CUDA_CHECK(cudaStreamDestroy(queue));
    }
    RFICleaner host(cfg, layout, kBaseline);
    auto gulp_host  = gulp;
    const auto view = host.execute_normalized(gulp_host);
    const auto mask = host.channel_mask();
    REQUIRE(std::equal(out.channel_mask.begin(), out.channel_mask.end(),
                       mask.begin(), mask.end()));
    REQUIRE(out.report.samps_flagged == host.report().samps_flagged);
    REQUIRE(host.report().samps_broad >= 4);
    CHECK(max_abs_diff(got, view) <= kFloatFillAbsTol);
    float worst = 0.0F;
    for (const float v : view) {
        worst = std::max(worst, std::abs(v));
    }
    // Railed codes and refills stay within a few tens of sigma (the
    // railed channel's 20s are ~20 of its excursion rms); never 1e2+.
    CHECK(worst < 50.0F);
}

// Spectral moments, IQRM and mask growth accumulate per-window channel
// sums on device and finish with the host decision RFICleaner uses: the
// masks, counts and cleaned bytes must be identical.
TEST_CASE("device moments and IQRM masks match RFICleaner", "[gpu][parity]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    constexpr SizeType kNchans = 128;
    constexpr SizeType kNsamps = 2000;
    constexpr float kBaseline  = 0.5F; // four windows
    const auto layout          = layout_for(kNchans, kNsamps, DataType::kUInt8);
    RfiConfig cfg;
    cfg.zap_chans.push_back(ChannelRange{0, 1});
    const int mode      = GENERATE(0, 1, 2); // moments, IQRM, both
    cfg.mask_grow       = GENERATE(SizeType{0}, SizeType{2});
    cfg.narrow.enabled  = GENERATE(true, false);
    cfg.moments.enabled = mode != 1;
    cfg.iqrm.enabled    = mode != 0;
    INFO("moments " << cfg.moments.enabled << " iqrm " << cfg.iqrm.enabled
                    << " grow " << cfg.mask_grow << " narrow "
                    << cfg.narrow.enabled);

    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    std::uniform_real_distribution<float> uni(0.0F, 1.0F);
    std::vector<uint8_t> gulp(kNsamps * kNchans, 0);
    for (SizeType t = 0; t < kNsamps; ++t) {
        for (SizeType c = 0; c < kNchans; ++c) {
            float sigma = 8.0F;
            if (c == 30 || c == 31) {
                sigma = 20.0F; // loud: std and IQRM outliers
            }
            float v = 100.0F + (sigma * noise(rng));
            if (c == 70 && uni(rng) < 0.02F) {
                v += 80.0F; // impulsive: skewness and kurtosis outlier
            }
            if (c == 100) {
                v = 100.0F + (8.0F * noise(rng)) +
                    (25.0F * std::sin(static_cast<float>(t) * 0.05F));
            }
            gulp[(t * kNchans) + c] = static_cast<uint8_t>(
                std::clamp(std::nearbyint(v), 0.0F, 255.0F));
        }
    }
    auto gulp_host = gulp;
    frost::pipeline::device::RfiDeviceOutput out;
    std::vector<float> got;
    {
        cudaStream_t queue = nullptr;
        FROST_CUDA_CHECK(
            cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
        DeviceRfi device(kBackend, 0, cfg, layout, kBaseline);
        got = device_normalized(device, gulp, kNchans, kNchans, kNsamps,
                                kNsamps, layout.df < 0.0, queue, &out);
        FROST_CUDA_CHECK(cudaStreamDestroy(queue));
    }

    RFICleaner host(cfg, layout, kBaseline);
    const auto view      = host.execute_normalized(gulp_host);
    const auto host_mask = host.channel_mask();
    const auto& hr       = host.report();

    // The fixture must exercise the strategy under test.
    if (cfg.moments.enabled) {
        REQUIRE(hr.chans_moments > 0);
    }
    if (cfg.iqrm.enabled) {
        REQUIRE(hr.chans_iqrm + hr.chans_moments > 0);
    }
    REQUIRE(std::equal(out.channel_mask.begin(), out.channel_mask.end(),
                       host_mask.begin(), host_mask.end()));
    CHECK(out.report.chans_moments == hr.chans_moments);
    CHECK(out.report.chans_iqrm == hr.chans_iqrm);
    CHECK(out.report.chans_grown == hr.chans_grown);
    CHECK(out.report.chans_masked == hr.chans_masked);
    CHECK(out.report.samps_flagged == hr.samps_flagged);
    CHECK(out.report.cells_narrow == hr.cells_narrow);
    CHECK(max_abs_diff(got, view) <= kFloatFillAbsTol);
}

// sample_rows must compute `i * len` without 32-bit overflow: with one window
// longer than ~687k samples a 32-bit product would wrap and read out of
// bounds. A baseline longer than the gulp makes the single
// bandpass window span all 2^20 samples, so `i * len` reaches 3124 * 2^20
// > 2^31; the short baseline covers many windows in one large gulp. The
// overflowed index reads outside the buffer without faulting and, on this
// fixture, without changing the cleaned output, so only compute-sanitizer
// (memcheck) detects a regression in the long-window case.
TEST_CASE("device RFI handles gulps beyond 2^20 samples", "[gpu][parity]") {
    if (!have_device()) {
        SKIP("no CUDA or HIP device is visible");
    }
    constexpr SizeType kNchans = 16;
    constexpr SizeType kNsamps = 1U << 20U;
    const float kBaseline      = GENERATE(0.05F, 2000.0F);
    const auto layout          = layout_for(kNchans, kNsamps, DataType::kUInt8);
    RfiConfig cfg;

    std::vector<uint8_t> gulp(kNsamps * kNchans, 0);
    for (SizeType t = 0; t < kNsamps; ++t) {
        for (SizeType c = 0; c < kNchans; ++c) {
            gulp[(t * kNchans) + c] = noise_byte(t, c);
        }
    }
    gulp[(700000 * kNchans) + 3] = 255;
    auto host_gulp               = gulp;
    std::vector<float> got;
    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    {
        DeviceRfi device(kBackend, 0, cfg, layout, kBaseline);
        got = device_normalized(device, gulp, kNchans, kNchans, kNsamps,
                                kNsamps, layout.df < 0.0, queue);
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));

    RFICleaner host(cfg, layout, kBaseline);
    const auto view = host.execute_normalized(host_gulp);
    CHECK(max_abs_diff(got, view) <= kFloatFillAbsTol);
}

TEST_CASE("device normalization matches host calibration and zeros padding",
          "[gpu][parity]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    constexpr SizeType kChans = 8, kBlock = 256;
    const SizeType valid  = GENERATE(SizeType{2}, SizeType{200});
    const bool flip       = GENERATE(false, true);
    const bool all_masked = GENERATE(false, true);
    const bool warm       = GENERATE(false, true);
    auto layout           = layout_for(kChans, kBlock, DataType::kUInt8);
    layout.df             = flip ? -1.0 : 1.0;
    RfiConfig cfg;
    cfg.narrow.enabled = cfg.broad.enabled = false;
    cfg.zap_chans                          = {{0, all_masked ? kChans - 1 : 0}};
    std::vector<uint8_t> input(kChans * kBlock, 255);
    for (SizeType t = 0; t < valid; ++t) {
        for (SizeType c = 0; c < kChans; ++c)
            input[t * kChans + c] = noise_byte(t, c);
    }
    RFICleaner host(cfg, layout, 0.5F);
    auto preceding = input;
    for (SizeType t = 0; t < kBlock; ++t) {
        for (SizeType c = 0; c < kChans; ++c)
            preceding[t * kChans + c] = noise_byte(t, c);
    }
    if (warm)
        host.execute_normalized(preceding);
    const auto expected = host.execute_normalized(input, valid);
#if defined(FROST_ENABLE_HIP)
    const auto backend = dmt::Backend::kHIP;
#else
    const auto backend = dmt::Backend::kCUDA;
#endif
    cudaStream_t queue{};
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    std::vector<float> actual(expected.size());
    {
        DeviceRfi device(backend, 0, cfg, layout, 0.5F);
        if (warm)
            device.execute(preceding, kChans, kBlock, kBlock,
                           dmt::Stream(queue));
        device.execute(input, kChans, valid, kBlock, dmt::Stream(queue));
        const auto normalized = device.normalize_to_fdmt(
            kChans, kBlock, valid, flip, dmt::Stream(queue));
        FROST_CUDA_CHECK(cudaMemcpyAsync(actual.data(), normalized.data(),
                                         normalized.size_bytes(),
                                         cudaMemcpyDeviceToHost, queue));
        FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
    REQUIRE(actual.size() == expected.size());
    for (SizeType i = 0; i < actual.size(); ++i) {
        CHECK(actual[i] == Catch::Approx(expected[i]).margin(2.0e-4F));
    }
}

// Polynomial zero-DM on the device output: same basis as the host, fitted
// and subtracted in the same order, so the normalized waterfall agrees
// within kFloatFillAbsTol, with the default narrow- and broad-band
// cleaning on. A broadband fluctuation of changing spectral shape makes the fit
// remove something.
TEST_CASE("device poly zero-DM matches RFICleaner", "[gpu][parity]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    constexpr SizeType kChans = 96, kBlock = 1024;
    const SizeType valid = GENERATE(SizeType{40}, SizeType{1000});
    const bool flip      = GENERATE(false, true);
    const bool warm      = GENERATE(false, true);
    INFO("valid " << valid << " flip " << flip << " warm " << warm);
    auto layout = layout_for(kChans, kBlock, DataType::kUInt8);
    layout.df   = flip ? -1.0 : 1.0;
    RfiConfig cfg;
    cfg.zap_chans      = {{3, 5}, {60, 60}};
    cfg.zero_dm        = ZeroDMMode::kPoly;
    cfg.zero_dm_degree = 4;

    std::mt19937 rng(3);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    const auto make = [&](SizeType rows) {
        std::vector<uint8_t> out(kChans * kBlock, 0);
        float g1 = 0.0F, g2 = 0.0F;
        for (SizeType t = 0; t < rows; ++t) {
            g1 = (0.95F * g1) + (0.6F * noise(rng));
            g2 = (0.95F * g2) + (0.6F * noise(rng));
            for (SizeType c = 0; c < kChans; ++c) {
                const float x = (2.0F * (static_cast<float>(c) + 0.5F) /
                                 static_cast<float>(kChans)) -
                                1.0F;
                const float v = 100.0F + (6.0F * noise(rng)) + (6.0F * g1) +
                                (6.0F * g2 * x);
                out[(t * kChans) + c] = static_cast<uint8_t>(
                    std::clamp(std::nearbyint(v), 0.0F, 255.0F));
            }
        }
        return out;
    };
    const auto preceding = make(kBlock);
    const auto input     = make(valid);

    RFICleaner host(cfg, layout, 0.5F);
    auto host_pre = preceding;
    auto host_in  = input;
    if (warm)
        host.execute_normalized(host_pre);
    const auto view = host.execute_normalized(host_in, valid);
    const std::vector<float> expected(view.begin(), view.end());

    auto off_cfg    = cfg;
    off_cfg.zero_dm = ZeroDMMode::kOff;
    RFICleaner off(off_cfg, layout, 0.5F);
    auto off_pre = preceding;
    auto off_in  = input;
    if (warm)
        off.execute_normalized(off_pre);
    const auto off_view = off.execute_normalized(off_in, valid);

#if defined(FROST_ENABLE_HIP)
    const auto backend = dmt::Backend::kHIP;
#else
    const auto backend = dmt::Backend::kCUDA;
#endif
    cudaStream_t queue{};
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    std::vector<float> actual(expected.size());
    {
        DeviceRfi device(backend, 0, cfg, layout, 0.5F);
        if (warm)
            device.execute(preceding, kChans, kBlock, kBlock,
                           dmt::Stream(queue));
        device.execute(input, kChans, valid, kBlock, dmt::Stream(queue));
        const auto normalized = device.normalize_to_fdmt(
            kChans, kBlock, valid, flip, dmt::Stream(queue));
        FROST_CUDA_CHECK(cudaMemcpyAsync(actual.data(), normalized.data(),
                                         normalized.size_bytes(),
                                         cudaMemcpyDeviceToHost, queue));
        FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
    REQUIRE(actual.size() == expected.size());
    double removed = 0.0;
    float worst    = 0.0F;
    for (SizeType i = 0; i < actual.size(); ++i) {
        worst = std::max(worst, std::abs(actual[i] - expected[i]));
        removed += std::abs(off_view[i] - expected[i]);
    }
    CHECK(worst <= kFloatFillAbsTol);
    // The fit changed the output well beyond the tolerance.
    CHECK(removed / static_cast<double>(kChans * valid) > 0.1);
}

namespace {

struct StrategyCase {
    const char* name;
    void (*set)(RfiConfig&);
    DataType dtype;
};

// Gaussian noise with a slow broadband drift, a few narrow outliers, a
// broadband burst, a dropout, a partial-band spectral event and a sustained
// channel excess, so every strategy has something to act on.
std::vector<uint8_t> strategy_fixture(SizeType nchans,
                                      SizeType nsamps,
                                      DataType dtype,
                                      uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    std::uniform_real_distribution<float> uni(0.0F, 1.0F);
    const bool is_float = dtype == DataType::kFloat32;
    std::vector<uint8_t> out(nsamps * nchans * (is_float ? 4 : 1));
    float drift = 0.0F;
    for (SizeType t = 0; t < nsamps; ++t) {
        drift = (0.98F * drift) + (0.5F * noise(rng));
        for (SizeType c = 0; c < nchans; ++c) {
            const float x = (2.0F * (static_cast<float>(c) + 0.5F) /
                             static_cast<float>(nchans)) -
                            1.0F;
            float v       = 100.0F + (8.0F * noise(rng)) +
                            (1.0F * drift * (1.0F + (0.5F * x)));
            if (uni(rng) < 0.002F) {
                v += 70.0F;
            }
            if (t >= 600 && t < 604) {
                v += 40.0F; // broadband burst
            }
            if (t >= 1500 && t < 1503) {
                v = 100.0F; // dropout: no spread across channels
            }
            if (t >= 2600 && t < 2604 && c >= 40 && c < 54) {
                // Partial-band event under the narrow and broad-band cuts.
                v += 26.0F;
            }
            if (c == 20 && t >= 3000 && t < 3400) {
                v += 14.0F; // sustained channel excess
            }
            const SizeType i = (t * nchans) + c;
            if (is_float) {
                std::memcpy(out.data() + (i * 4), &v, sizeof(v));
            } else {
                out[i] = static_cast<uint8_t>(
                    std::clamp(std::nearbyint(v), 0.0F, 255.0F));
            }
        }
    }
    return out;
}

} // namespace

// Every RFI strategy, and float32 input, runs on the device and matches
// RFICleaner::execute_normalized: identical masks, flags and counts, and the
// normalized waterfall within kFloatFillAbsTol, for a full block and a warm
// short tail after it.
TEST_CASE("device RFI matches RFICleaner for every strategy", "[gpu][parity]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    using ZM                   = ZeroDMMode;
    const StrategyCase cases[] = {
        {"subtract", [](RfiConfig& c) { c.zero_dm = ZM::kSubtract; },
         DataType::kUInt8},
        {"zdot", [](RfiConfig& c) { c.zero_dm = ZM::kZdot; }, DataType::kUInt8},
        {"equalize", [](RfiConfig& c) { c.equalize = true; }, DataType::kUInt8},
        {"zdot+equalize",
         [](RfiConfig& c) {
             c.zero_dm  = ZM::kZdot;
             c.equalize = true;
         },
         DataType::kUInt8},
        {"fill noise", [](RfiConfig& c) { c.fill = FillMode::kNoise; },
         DataType::kUInt8},
        {"fill mean", [](RfiConfig& c) { c.fill = FillMode::kMean; },
         DataType::kUInt8},
        {"subtract+fill noise",
         [](RfiConfig& c) {
             c.zero_dm = ZM::kSubtract;
             c.fill    = FillMode::kNoise;
         },
         DataType::kUInt8},
        {"dropout", [](RfiConfig& c) { c.dropout.enabled = true; },
         DataType::kUInt8},
        {"kadane spectrum",
         [](RfiConfig& c) { c.kadane_spectrum.enabled = true; },
         DataType::kUInt8},
        {"kadane channel",
         [](RfiConfig& c) { c.kadane_channel.enabled = true; },
         DataType::kUInt8},
        {"float32 defaults", [](RfiConfig&) {}, DataType::kFloat32},
        {"float32 everything",
         [](RfiConfig& c) {
             c.zero_dm                 = ZM::kZdot;
             c.moments.enabled         = true;
             c.iqrm.enabled            = true;
             c.dropout.enabled         = true;
             c.kadane_spectrum.enabled = true;
             c.kadane_channel.enabled  = true;
         },
         DataType::kFloat32},
        {"float32 poly", [](RfiConfig& c) { c.zero_dm = ZM::kPoly; },
         DataType::kFloat32},
    };
    constexpr SizeType kChans = 128, kBlock = 4096, kTail = 40;
    constexpr float kBaseline = 0.5F; // eight windows
    for (const auto& sc : cases) {
        INFO("strategy " << sc.name);
        const auto layout = layout_for(kChans, kBlock, sc.dtype);
        const bool flip   = layout.df < 0.0;
        const SizeType row =
            kChans * static_cast<SizeType>(frost::bits_of(sc.dtype)) / 8;
        RfiConfig cfg;
        cfg.zap_chans = {{0, 1}};
        sc.set(cfg);
        auto full = strategy_fixture(kChans, kBlock, sc.dtype, 5);
        auto tail = strategy_fixture(kChans, kBlock, sc.dtype, 9);

        RFICleaner host(cfg, layout, kBaseline);
        auto host_full  = full;
        const auto view = host.execute_normalized(host_full);
        const std::vector<float> want(view.begin(), view.end());
        const auto hr        = host.report();
        const auto host_mask = host.channel_mask();
        auto host_tail       = tail;
        const auto tail_view = host.execute_normalized(host_tail, kTail);
        const std::vector<float> want_tail(tail_view.begin(), tail_view.end());

        frost::pipeline::device::RfiDeviceOutput out;
        std::vector<float> got, got_tail;
        {
            cudaStream_t queue = nullptr;
            FROST_CUDA_CHECK(
                cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
            DeviceRfi device(kBackend, 0, cfg, layout, kBaseline);
            got = device_normalized(device, full, kChans, row, kBlock, kBlock,
                                    flip, queue, &out);
            got_tail = device_normalized(device, tail, kChans, row, kTail,
                                         kBlock, flip, queue);
            FROST_CUDA_CHECK(cudaStreamDestroy(queue));
        }

        // The fixture exercises the strategy under test.
        if (cfg.dropout.enabled) {
            CHECK(hr.samps_dropout > 0);
        }
        if (cfg.kadane_spectrum.enabled) {
            CHECK(hr.cells_kadane_spectrum > 0);
        }
        if (cfg.kadane_channel.enabled) {
            CHECK(hr.cells_kadane_channel > 0);
        }
        CHECK(hr.samps_flagged > 0);
        CHECK(hr.cells_narrow > 0);

        REQUIRE(std::equal(out.channel_mask.begin(), out.channel_mask.end(),
                           host_mask.begin(), host_mask.end()));
        CHECK(out.report.chans_masked == hr.chans_masked);
        CHECK(out.report.chans_dead == hr.chans_dead);
        CHECK(out.report.chans_moments == hr.chans_moments);
        CHECK(out.report.chans_iqrm == hr.chans_iqrm);
        CHECK(out.report.samps_broad == hr.samps_broad);
        CHECK(out.report.samps_dropout == hr.samps_dropout);
        CHECK(out.report.samps_kadane == hr.samps_kadane);
        CHECK(out.report.samps_flagged == hr.samps_flagged);
        CHECK(out.report.cells_narrow == hr.cells_narrow);
        CHECK(out.report.cells_kadane_spectrum == hr.cells_kadane_spectrum);
        CHECK(out.report.cells_kadane_channel == hr.cells_kadane_channel);
        CHECK(out.report.fill_fallbacks == hr.fill_fallbacks);
        CHECK(max_abs_diff(got, want) <= kFloatFillAbsTol);
        CHECK(max_abs_diff(got_tail, want_tail) <= kFloatFillAbsTol);
    }
}

// With --waterfall-nbits 8 the device cleans the block chunk by chunk
// straight into codes, without the whole float waterfall: the codes must be
// those of the float path, cell for cell, with the same counters, including
// flagged rows that straddle chunk boundaries and a short tail block.
TEST_CASE("chunked device codes equal the quantised float waterfall",
          "[gpu][parity]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    using ZM                   = ZeroDMMode;
    const StrategyCase cases[] = {
        {"defaults", [](RfiConfig&) {}, DataType::kUInt8},
        {"poly", [](RfiConfig& c) { c.zero_dm = ZM::kPoly; }, DataType::kUInt8},
        {"fill noise", [](RfiConfig& c) { c.fill = FillMode::kNoise; },
         DataType::kUInt8},
        {"fill mean", [](RfiConfig& c) { c.fill = FillMode::kMean; },
         DataType::kUInt8},
        {"kadane and dropout",
         [](RfiConfig& c) {
             c.dropout.enabled         = true;
             c.kadane_spectrum.enabled = true;
             c.kadane_channel.enabled  = true;
         },
         DataType::kUInt8},
        {"subtract (whole block)",
         [](RfiConfig& c) { c.zero_dm = ZM::kSubtract; }, DataType::kUInt8},
        {"float32 poly", [](RfiConfig& c) { c.zero_dm = ZM::kPoly; },
         DataType::kFloat32},
    };
    constexpr SizeType kChans = 64, kBlock = 40000, kTail = 40;
    constexpr float kBaseline = 0.5F; // 500-sample windows
    for (const auto& sc : cases) {
        for (const double df : {-1.0, 1.0}) {
            INFO("strategy " << sc.name << ", df " << df);
            auto layout     = layout_for(kChans, kBlock, sc.dtype);
            layout.df       = df;
            const bool flip = layout.df < 0.0;
            const SizeType row =
                kChans * static_cast<SizeType>(frost::bits_of(sc.dtype)) / 8;
            RfiConfig cfg;
            cfg.zap_chans = {{0, 1}};
            sc.set(cfg);
            const auto chunk = frost::pipeline::device::codes_chunk(
                cfg, kBaseline, layout.tsamp);
            const bool whole = cfg.zero_dm == ZM::kSubtract;
            CHECK((chunk.chunk == 0) == whole);
            if (!whole) {
                REQUIRE(chunk.chunk < kBlock / 2); // three chunks at least
            }
            auto full = strategy_fixture(kChans, kBlock, sc.dtype, 5);
            auto tail = strategy_fixture(kChans, kBlock, sc.dtype, 9);
            // Broad-band bursts across the first two chunk boundaries, whose
            // fills read unflagged rows of the neighbouring chunk.
            for (const SizeType edge : {chunk.chunk, 2 * chunk.chunk}) {
                for (SizeType t = edge - 5; t < edge + 6 && edge > 5; ++t) {
                    for (SizeType c = 0; c < kChans; ++c) {
                        if (sc.dtype == DataType::kFloat32) {
                            float v = 0.0F;
                            std::memcpy(&v, &full[((t * kChans) + c) * 4], 4);
                            v += 60.0F;
                            std::memcpy(&full[((t * kChans) + c) * 4], &v, 4);
                        } else {
                            auto& b = full[(t * kChans) + c];
                            b = static_cast<uint8_t>(std::min(255, b + 60));
                        }
                    }
                }
            }

            // A last gulp of a file: several chunks, but short of the block.
            constexpr SizeType kPartial = kBlock - 7001;
            auto part = strategy_fixture(kChans, kBlock, sc.dtype, 13);
            frost::pipeline::device::RfiDeviceOutput fout;
            std::vector<float> floats, floats_tail, floats_part;
            std::vector<uint8_t> codes(kChans * kBlock),
                codes_tail(kChans * kBlock), codes_part(kChans * kBlock);
            frost::prepare::rfi::RfiReport creport;
            SizeType float_bytes = 0, codes_bytes = 0;
            {
                cudaStream_t queue = nullptr;
                FROST_CUDA_CHECK(
                    cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
                DeviceRfi fdev(kBackend, 0, cfg, layout, kBaseline);
                floats      = device_normalized(fdev, full, kChans, row, kBlock,
                                                kBlock, flip, queue, &fout);
                floats_part = device_normalized(fdev, part, kChans, row,
                                                kPartial, kBlock, flip, queue);
                floats_tail = device_normalized(fdev, tail, kChans, row, kTail,
                                                kBlock, flip, queue);
                float_bytes = fdev.memory_usage();

                DeviceRfi cdev(kBackend, 0, cfg, layout, kBaseline, true);
                const auto run = [&](const std::vector<uint8_t>& rows,
                                     SizeType nsamps, std::vector<uint8_t>& dst,
                                     frost::prepare::rfi::RfiReport* report) {
                    auto r = cdev.execute(rows, row, nsamps, kBlock,
                                          dmt::Stream(queue));
                    const auto view =
                        cdev.codes_to_fdmt(kChans, kBlock, nsamps, flip,
                                           dmt::Stream(queue), r.report);
                    REQUIRE(view.size() == dst.size());
                    FROST_CUDA_CHECK(cudaMemcpyAsync(
                        dst.data(), view.data(), view.size_bytes(),
                        cudaMemcpyDeviceToHost, queue));
                    FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
                    if (report != nullptr) {
                        *report = r.report;
                    }
                };
                run(full, kBlock, codes, &creport);
                run(part, kPartial, codes_part, nullptr);
                run(tail, kTail, codes_tail, nullptr);
                codes_bytes = cdev.memory_usage();
                FROST_CUDA_CHECK(cudaStreamDestroy(queue));
            }
            CHECK(fout.report.samps_flagged > 0);
            CHECK(creport.samps_flagged == fout.report.samps_flagged);
            CHECK(creport.cells_narrow == fout.report.cells_narrow);
            CHECK(creport.cells_kadane_spectrum ==
                  fout.report.cells_kadane_spectrum);
            CHECK(creport.cells_kadane_channel ==
                  fout.report.cells_kadane_channel);
            CHECK(creport.fill_fallbacks == fout.report.fill_fallbacks);
            const auto mismatches = [](const std::vector<float>& f,
                                       const std::vector<uint8_t>& c) {
                SizeType bad = 0;
                for (SizeType i = 0; i < f.size(); ++i) {
                    bad +=
                        frost::prepare::codes::quantise(f[i]) != c[i] ? 1 : 0;
                }
                return bad;
            };
            CHECK(mismatches(floats, codes) == 0);
            CHECK(mismatches(floats_part, codes_part) == 0);
            CHECK(mismatches(floats_tail, codes_tail) == 0);
            if (!whole) {
                // The float waterfall gives way to the codes and one chunk's
                // float scratch (the planner's device accounting).
                const SizeType scratch =
                    kChans * (chunk.chunk + (2 * chunk.halo)) * sizeof(float);
                CHECK(codes_bytes + (kChans * kBlock * sizeof(float)) <=
                      float_bytes + (kChans * kBlock) + scratch);
            }
        }
    }
}

TEST_CASE("device RFI rejects non-finite float32 input", "[gpu][parity]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    constexpr SizeType kChans = 16, kBlock = 256;
    const auto layout = layout_for(kChans, kBlock, DataType::kFloat32);
    std::vector<float> samples(kChans * kBlock, 1.0F);
    for (SizeType i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<float>(noise_byte(i / kChans, i % kChans));
    }
    samples[(70 * kChans) + 3] = std::numeric_limits<float>::infinity();
    std::vector<uint8_t> bytes(samples.size() * sizeof(float));
    std::memcpy(bytes.data(), samples.data(), bytes.size());
    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    {
        DeviceRfi device(kBackend, 0, RfiConfig{}, layout, 0.05F);
        CHECK_THROWS_WITH(device.execute(bytes, kChans * 4, kBlock, kBlock,
                                         dmt::Stream(queue)),
                          Catch::Matchers::ContainsSubstring(
                              "non-finite float32 input at sample 70, "
                              "channel 3"));
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
}

TEST_CASE("a scale with no normal inverse leaves the channel uncalibrated",
          "[gpu][parity][robust]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    constexpr SizeType kChans = 4, kBlock = 3125; // every row is sampled
    const auto layout = layout_for(kChans, kBlock, DataType::kFloat32);
    RfiConfig cfg;
    cfg.narrow.enabled = cfg.broad.enabled = false;
    std::vector<float> samples(kChans * kBlock);
    for (SizeType t = 0; t < kBlock; ++t) {
        samples[(t * kChans) + 0] = noise_byte(t, 0);
        samples[(t * kChans) + 1] = t == 1000 ? 2.0e-38F : 0.0F;
        samples[(t * kChans) + 2] = noise_byte(t, 2);
        samples[(t * kChans) + 3] = (t % 2 == 0 ? 1.0F : -1.0F) * 2.0e38F;
    }
    std::vector<uint8_t> bytes(samples.size() * sizeof(float));
    std::memcpy(bytes.data(), samples.data(), bytes.size());
    RFICleaner host(cfg, layout, 10.0F);
    const auto want    = host.execute_normalized(bytes);
    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    std::vector<float> got;
    {
        DeviceRfi device(kBackend, 0, cfg, layout, 10.0F);
        got = device_normalized(device, bytes, kChans, kChans * 4, kBlock,
                                kBlock, true, queue);
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
    REQUIRE(got.size() == want.size());
    SizeType bad = 0;
    for (SizeType i = 0; i < got.size(); ++i) {
        bad += frost::is_finite(got[i]) && frost::is_finite(want[i]) &&
                       std::abs(got[i] - want[i]) <= kFloatFillAbsTol
                   ? 0
                   : 1;
    }
    CHECK(bad == 0);
}

TEST_CASE("device RFI takes a baseline longer than any int of samples",
          "[gpu][parity][robust]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    constexpr SizeType kChans = 64, kBlock = 4096;
    constexpr float kBaseline = 1.0e8F; // 1e11 samples
    const auto layout         = layout_for(kChans, kBlock, DataType::kUInt8);
    const auto rows = strategy_fixture(kChans, kBlock, DataType::kUInt8, 5);
    const RfiConfig cfg;
    RFICleaner host(cfg, layout, kBaseline);
    auto host_rows  = rows;
    const auto want = host.execute_normalized(host_rows);
    CHECK(host.report().samps_flagged > 0);
    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    {
        DeviceRfi device(kBackend, 0, cfg, layout, kBaseline);
        const auto got = device_normalized(device, rows, kChans, kChans, kBlock,
                                           kBlock, true, queue);
        CHECK(max_abs_diff(got, want) <= kFloatFillAbsTol);

        DeviceRfi coded(kBackend, 0, cfg, layout, kBaseline, true);
        auto r =
            coded.execute(rows, kChans, kBlock, kBlock, dmt::Stream(queue));
        const auto view = coded.codes_to_fdmt(kChans, kBlock, kBlock, true,
                                              dmt::Stream(queue), r.report);
        std::vector<uint8_t> codes(view.size());
        FROST_CUDA_CHECK(cudaMemcpyAsync(codes.data(), view.data(),
                                         view.size_bytes(),
                                         cudaMemcpyDeviceToHost, queue));
        FROST_CUDA_CHECK(cudaStreamSynchronize(queue));
        REQUIRE(codes.size() == got.size());
        SizeType bad = 0;
        for (SizeType i = 0; i < codes.size(); ++i) {
            bad += frost::prepare::codes::quantise(got[i]) != codes[i] ? 1 : 0;
        }
        CHECK(bad == 0);
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
}

TEST_CASE("a short block after an unread transformed one is calibrated",
          "[gpu][parity][robust]") {
    if (!have_device())
        SKIP("no CUDA or HIP device is visible");
    constexpr SizeType kChans = 64, kBlock = 4096;
    const SizeType valid = GENERATE(SizeType{40}, SizeType{0});
    const auto layout    = layout_for(kChans, kBlock, DataType::kUInt8);
    const auto full = strategy_fixture(kChans, kBlock, DataType::kUInt8, 5);
    const auto tail = strategy_fixture(kChans, kBlock, DataType::kUInt8, 9);
    RfiConfig cfg;
    cfg.zero_dm = ZeroDMMode::kSubtract;
    RFICleaner host(cfg, layout, 0.5F);
    auto host_full = full;
    auto host_tail = tail;
    host.execute_normalized(host_full);
    // No samples: a waterfall of padding (to the host, 0 is a whole block).
    std::vector<float> want(kChans * kBlock, 0.0F);
    if (valid > 0) {
        const auto view = host.execute_normalized(host_tail, valid);
        want.assign(view.begin(), view.end());
    }
    cudaStream_t queue = nullptr;
    FROST_CUDA_CHECK(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
    {
        DeviceRfi device(kBackend, 0, cfg, layout, 0.5F);
        // The first block's waterfall is never asked for.
        device.execute(full, kChans, kBlock, kBlock, dmt::Stream(queue));
        const auto got = device_normalized(device, tail, kChans, kChans, valid,
                                           kBlock, true, queue);
        CHECK(max_abs_diff(got, want) <= kFloatFillAbsTol);
    }
    FROST_CUDA_CHECK(cudaStreamDestroy(queue));
}
