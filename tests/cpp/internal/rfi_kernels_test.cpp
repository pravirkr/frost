#include "lib/internal/rfi_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <psrio/packed.hpp>

#include <frost/common/policies.hpp>

#include "lib/internal/rfi_cpu_detail.hpp"
#include "lib/internal/rfi_shared.hpp"

#include "support/test_helpers.hpp"

using frost::DataType;
using frost::IndexType;
using frost::SizeType;
using frost::prepare::rfi::ChannelRange;
using frost::prepare::rfi::detail::apply_manual_killmask;
using frost::prepare::rfi::detail::measure_bandpass;
namespace kernels = frost::prepare::rfi::kernels;

TEST_CASE("KadaneState finds the maximum-sum run, sequentially or in "
          "combined chunks",
          "[rfi][kadane]") {
    std::mt19937 rng(9);
    std::normal_distribution<double> noise(-0.1, 1.0);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<double> u(200);
        for (auto& v : u) {
            v = noise(rng);
        }
        // Brute force (empty run allowed).
        double best      = 0.0;
        IndexType bstart = 0;
        IndexType bend   = -1;
        for (IndexType i = 0; i < 200; ++i) {
            double s = 0.0;
            for (IndexType j = i; j < 200; ++j) {
                s += u[static_cast<SizeType>(j)];
                if (s > best) {
                    best   = s;
                    bstart = i;
                    bend   = j;
                }
            }
        }
        kernels::KadaneState seq;
        for (IndexType i = 0; i < 200; ++i) {
            seq.append(i, u[static_cast<SizeType>(i)]);
        }
        CHECK(seq.best.sum == Catch::Approx(best));
        CHECK(seq.best.start == bstart);
        CHECK(seq.best.end == bend);

        std::uniform_int_distribution<IndexType> cut(1, 60);
        kernels::KadaneState combined;
        for (IndexType i0 = 0; i0 < 200;) {
            const IndexType i1 = std::min<IndexType>(i0 + cut(rng), 200);
            kernels::KadaneState chunk;
            for (IndexType i = i0; i < i1; ++i) {
                chunk.append(i, u[static_cast<SizeType>(i)]);
            }
            combined = kernels::KadaneState::combine(combined, chunk);
            i0       = i1;
        }
        CHECK(combined.best.sum == Catch::Approx(best));
        CHECK(combined.best.start == bstart);
        CHECK(combined.best.end == bend);
        CHECK(combined.total == Catch::Approx(seq.total));
    }

    SECTION("positions may skip indices") {
        kernels::KadaneState s;
        s.append(0, -1.0);
        s.append(3, 2.0);
        s.append(4, 1.0);
        s.append(9, -5.0);
        s.append(12, 0.5);
        CHECK(s.best.sum == 3.0);
        CHECK(s.best.start == 3);
        CHECK(s.best.end == 4);
    }
}

TEST_CASE("Codec reads the sigproc packing of every dtype", "[rfi]") {
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> data(256);
    for (auto& b : data) {
        b = static_cast<uint8_t>(byte(rng));
    }
    for (const auto dtype :
         {DataType::kUInt1, DataType::kUInt2, DataType::kUInt4,
          DataType::kUInt8, DataType::kUInt16, DataType::kUInt32}) {
        const SizeType nchans =
            (data.size() * 8) / static_cast<SizeType>(frost::bits_of(dtype));
        const auto bytes = std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(data.data()), data.size());
        const psrio::DataExtractor ref(bytes, 1, nchans,
                                       frost::test::sample_type(dtype));
        kernels::dispatch(dtype, [&](auto codec) {
            using C = decltype(codec);
            for (SizeType c = 0; c < nchans; ++c) {
                REQUIRE(C::read(data.data(), c) == ref.extract_sample(0, c));
            }
        });
    }
}

TEST_CASE("bandpass refinement keeps a real scale for a railed channel",
          "[rfi][bandpass]") {
    // A channel stuck at one code but for rare excursions (CryoPAF 2-bit
    // GPS channels after 8-bit requantisation): the MAD is 0 and the
    // second clip keeps only the stuck code. Its centred sum of squares
    // is rounding residue; the scale must not collapse to it.
    std::vector<float> v;
    v.insert(v.end(), 4231, 0.0F);
    v.insert(v.end(), 145, 5.0F);
    v.insert(v.end(), 13, 20.0F);
    std::shuffle(v.begin(), v.end(), std::mt19937(3));
    v.resize(3125); // the rows the bandpass samples
    const auto zeros = std::ranges::count(v, 0.0F);
    const auto fives = std::ranges::count(v, 5.0F);
    float loc        = 0.0F; // remedian median
    float scale      = 0.0F; // remedian MAD
    REQUIRE(frost::prepare::rfi::detail::refine_bandpass(v.data(), v.size(), 1,
                                                         loc, scale));
    // The first clip (4.5 sigma of the full rms) keeps the zeros and fives:
    // their mean and rms; the second keeps only zeros and stops there.
    const double n    = static_cast<double>(zeros + fives);
    const double mean = 5.0 * static_cast<double>(fives) / n;
    const double rms =
        std::sqrt((static_cast<double>(zeros) * mean * mean +
                   static_cast<double>(fives) * (5.0 - mean) * (5.0 - mean)) /
                  n);
    CHECK(loc == Catch::Approx(mean).epsilon(1e-6));
    CHECK(scale == Catch::Approx(rms).epsilon(1e-6));
}

TEST_CASE("bandpass sample counts use bounded integer powers of five",
          "[spectra][contracts]") {
    using frost::SizeType;
    using frost::prepare::detail::largest_power_of_five_leq;
    static_assert(largest_power_of_five_leq(8192) == 3125);
    const std::array<SizeType, 10> counts{0,  1,   4,   5,    24,
                                          25, 124, 125, 3124, 3125};
    const std::array<SizeType, 10> expected{0,  1,  1,   5,   5,
                                            25, 25, 125, 625, 3125};
    for (SizeType i = 0; i < counts.size(); ++i) {
        CHECK(largest_power_of_five_leq(counts[i]) == expected[i]);
    }
    const auto limit   = std::numeric_limits<SizeType>::max();
    const auto largest = largest_power_of_five_leq(limit);
    CHECK(largest <= limit);
    CHECK(largest > limit / 5);
    for (SizeType power = 1; power <= largest / 5; power *= 5) {
        CHECK(largest_power_of_five_leq(power) == power);
        CHECK(largest_power_of_five_leq(power * 5 - 1) == power);
    }
}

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

TEST_CASE("apply_manual_killmask zeros channels within given ranges", "[rfi]") {
    std::vector<uint8_t> killmask(16, 1U);
    const std::vector<ChannelRange> zaps = {{2, 4}, {10, 10}};
    apply_manual_killmask(killmask, zaps);
    const std::vector<uint8_t> expected = {1, 1, 0, 0, 0, 1, 1, 1,
                                           1, 1, 0, 1, 1, 1, 1, 1};
    CHECK(killmask == expected);
}

TEST_CASE("apply_manual_killmask clamps an out-of-range end index", "[rfi]") {
    std::vector<uint8_t> killmask(4, 1U);
    const std::vector<ChannelRange> zaps = {{2, 100}, {50, 60}};
    apply_manual_killmask(killmask, zaps);
    CHECK(killmask == std::vector<uint8_t>{1, 1, 0, 0});
}

TEST_CASE("measure_bandpass recovers a per-channel constant offset with "
          "zero RMS",
          "[spectra]") {
    constexpr SizeType kNChans = 8;
    constexpr SizeType kNSamps = 3125; // 5^5: exactly the internal sample count

    const std::vector<float> offsets = {10.0F, 20.0F, 30.0F, 40.0F,
                                        50.0F, 60.0F, 70.0F, 80.0F};
    std::vector<float> data(kNSamps * kNChans);
    for (SizeType t = 0; t < kNSamps; ++t) {
        for (SizeType c = 0; c < kNChans; ++c) {
            data[(t * kNChans) + c] = offsets[c];
        }
    }

    std::vector<float> bandpass(kNChans);
    std::vector<float> rms(kNChans);
    measure_bandpass(data, bandpass, rms, kNSamps, kNChans);

    for (SizeType c = 0; c < kNChans; ++c) {
        CHECK(bandpass[c] == offsets[c]);
        CHECK(rms[c] == 0.0F);
    }
}

TEST_CASE("measure_bandpass rejects malformed spans", "[spectra]") {
    constexpr SizeType kNChans = 4;
    constexpr SizeType kNSamps = 3125;
    std::vector<float> data(kNSamps * kNChans, 0.0F);
    std::vector<float> bandpass(kNChans);
    std::vector<float> rms(kNChans);

    CHECK_THROWS_AS(measure_bandpass(data, bandpass, rms, kNSamps + 1, kNChans),
                    std::invalid_argument);

    std::vector<float> wrong_size_bandpass(kNChans + 1);
    CHECK_THROWS_AS(
        measure_bandpass(data, wrong_size_bandpass, rms, kNSamps, kNChans),
        std::invalid_argument);

    std::vector<float> too_few_samples(4 * kNChans, 0.0F);
    CHECK_THROWS_AS(
        measure_bandpass(too_few_samples, bandpass, rms, 4, kNChans),
        std::invalid_argument);

    // Geometry that overflows is refused before any output is written.
    std::array<float, 2> two{99, 99}, two_rms{99, 99};
    CHECK_THROWS_AS(measure_bandpass({}, two, two_rms,
                                     std::numeric_limits<SizeType>::max(), 2),
                    std::invalid_argument);
    CHECK_THROWS_AS(measure_bandpass({}, {}, {}, 5, 0), std::invalid_argument);
    CHECK((two == std::array<float, 2>{99, 99}));
    CHECK((two_rms == std::array<float, 2>{99, 99}));
}
