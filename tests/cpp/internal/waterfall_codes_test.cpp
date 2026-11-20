// The 8-bit waterfall codes (lib/prepare/waterfall_codes.hpp).
#include "lib/prepare/waterfall_codes.hpp"

#include <cmath>
#include <cstdint>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace codes = frost::prepare::codes;

TEST_CASE("waterfall codes are 128 + 8 z, rounded and clipped", "[codes]") {
    CHECK(codes::kMean == 128.0F);
    CHECK(codes::quantise(0.0F) == 128);
    CHECK(codes::quantise(1.0F) == 136);
    CHECK(codes::quantise(-1.0F) == 120);
    // Nearest code; halves round up.
    CHECK(codes::quantise(0.06F) == 128);
    CHECK(codes::quantise(0.0625F) == 129);
    CHECK(codes::quantise(-0.0625F) == 128);
    CHECK(codes::quantise(-0.07F) == 127);
    // Clipped at the ends of the byte: -16 and +15.9375 sigma.
    CHECK(codes::quantise(-16.0F) == 0);
    CHECK(codes::quantise(-1.0e6F) == 0);
    CHECK(codes::quantise(15.9375F) == 255);
    CHECK(codes::quantise(1.0e6F) == 255);
    // Every code in range is hit by its own value.
    for (int c = 0; c < 256; ++c) {
        const float z = (static_cast<float>(c) - 128.0F) / 8.0F;
        CHECK(codes::quantise(z) == c);
    }
}

TEST_CASE("the codes' noise sigma adds the rounding in quadrature", "[codes]") {
    CHECK(codes::noise_sigma() ==
          Catch::Approx(std::sqrt(64.0 + (1.0 / 12.0))).epsilon(1e-7));
    CHECK(codes::noise_sigma(16.0F) ==
          Catch::Approx(std::sqrt(256.0 + (1.0 / 12.0))).epsilon(1e-7));
    static_assert(codes::noise_sigma() > 8.0F && codes::noise_sigma() < 8.01F);
}
