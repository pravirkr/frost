#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <frost/prepare/rfi.hpp>

#include "lib/internal/device.hpp"

TEST_CASE("broadband flags use whole-series noise and retain existing flags",
          "[device][rfi][mad]") {
    constexpr frost::SizeType kCount = 8192;
    std::vector<float> series(kCount);
    for (frost::SizeType t = 0; t < kCount; ++t) {
        const float amplitude = t < 3125 ? 1.0F : 8.0F;
        series[t]             = t % 2 ? -amplitude : amplitude;
    }
    series[6000] = 80;
    series[7000] = -80;
    std::vector<uint8_t> flags(kCount, 0);
    flags[10] = 1;
    // One baseline knot leaves the already zero-centered series unchanged.
    const auto count = frost::pipeline::device::broadband_time_flags(
        series, kCount, 5, 1, flags);
    CHECK(count == 2);
    for (frost::SizeType t = 0; t < kCount; ++t) {
        CHECK(flags[t] == (t == 10 || t == 6000 || t == 7000 ? 1 : 0));
    }
}

TEST_CASE("broadband boxcars use each width's own noise on red series",
          "[device][rfi][mad]") {
    // White noise plus a slower random walk-like component: boxcar sums
    // grow faster than sqrt(width). A 64-sample burst must still be found,
    // and red noise alone must not be flagged wholesale.
    constexpr frost::SizeType kCount = 65536;
    std::mt19937 rng(7);
    std::normal_distribution<float> white(0.0F, 1.0F);
    std::vector<float> series(kCount);
    float red = 0.0F;
    for (auto& v : series) {
        red = 0.98F * red + 0.4F * white(rng);
        v   = white(rng) + red;
    }
    for (frost::SizeType t = 40000; t < 40064; ++t)
        series[t] += 15.0F; // about 6 sigma of the width-64 sums
    std::vector<uint8_t> flags(kCount, 0);
    const auto count = frost::pipeline::device::broadband_time_flags(
        series, kCount, 5, 64, flags);
    // Scaling the width-1 noise by sqrt(width) flagged most of this series.
    CHECK(count < kCount / 100);
    CHECK(flags[40032] == 1);
}

TEST_CASE("broadband baseline tracks a slow drift right up to both edges",
          "[device][rfi][baseline]") {
    // 31457 / (2 * 1953) gives 16 knots over 5^4 * 16 = 10000 resampled
    // points: exact power-of-five geometry under -ffast-math.
    constexpr frost::SizeType kCount  = 31457;
    constexpr frost::SizeType kRadius = 1953;
    constexpr float kOffset           = 25000.0F;
    constexpr float kSigma            = 68.0F;

    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0F, kSigma);
    std::vector<float> series(kCount);
    const float slope = 20.0F * kSigma / static_cast<float>(kCount);
    for (frost::SizeType i = 0; i < kCount; ++i) {
        series[i] = kOffset + (slope * static_cast<float>(i)) + noise(rng);
    }
    series[100] += 12.0F * kSigma;
    series[kCount - 100] += 12.0F * kSigma;

    std::vector<uint8_t> flags(kCount, 0);
    const auto count = frost::pipeline::device::broadband_time_flags(
        series, kRadius, 6.0F, 1, flags);
    CHECK(flags[100] == 1);
    CHECK(flags[kCount - 100] == 1);
    CHECK(count < 20);
}

TEST_CASE("broadband baseline handles tiny series and rejects zero radius",
          "[device][rfi][baseline]") {
    for (const frost::SizeType n : {4U, 5U, 6U, 9U}) {
        std::vector<float> series(n, 100.0F);
        std::vector<uint8_t> flags(n, 0);
        const frost::SizeType radius = std::max<frost::SizeType>(n / 2, 1);
        CHECK(frost::pipeline::device::broadband_time_flags(
                  series, radius, 5.0F, 1, flags) == 0);
    }
    std::vector<float> series(8, 1.0F);
    std::vector<uint8_t> flags(8, 0);
    CHECK_THROWS_AS(frost::pipeline::device::broadband_time_flags(
                        series, 0, 5.0F, 1, flags),
                    std::invalid_argument);
}
