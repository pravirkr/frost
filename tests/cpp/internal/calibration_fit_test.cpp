#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lib/internal/rfi_cpu_detail.hpp"
#include "lib/internal/rfi_shared.hpp"

#include "support/calibration.hpp"

using namespace frost::test::calibration;

TEST_CASE("the cleaner applies the bandpass fit of each window and no padding",
          "[calibration][rfi]") {
    constexpr SizeType kWindow = 2000; // 2 s at kTsamp
    constexpr SizeType kTotal  = (4 * kGulp) + 37;
    RFICleaner cleaner(scenarios().front().config, layout(), 2);
    NoiseStream noise(kSeed, NoiseModel::kWhite, kTotal);
    for (SizeType begin = 0; begin < kTotal; begin += kGulp) {
        const auto valid = std::min(kGulp, kTotal - begin);
        // Padding far from the data would show in any window that read it.
        std::vector<float> raw(kGulp * kChannels, 1e6F);
        const auto white = noise.next(begin, valid);
        for (SizeType t = 0; t < valid; ++t) {
            // The gain doubles over the stream.
            const float ramp = 1.0F + (static_cast<float>(begin + t) /
                                       static_cast<float>(kTotal - 1));
            for (SizeType c = 0; c < kChannels; ++c) {
                raw[(t * kChannels) + c] =
                    offset(c) +
                    (ramp * (white[(t * kChannels) + c] - offset(c)));
            }
        }
        const auto actual = cleaner.execute_normalized(bytes(raw), valid);
        for (SizeType c = 0; c < kChannels; ++c) {
            for (SizeType t = valid; t < kGulp; ++t) {
                REQUIRE(actual[(c * kGulp) + t] == 0);
            }
        }
        if (valid < frost::prepare::rfi::detail::kMinBlockSamps) {
            continue;
        }
        const auto windows = std::max<SizeType>(valid / kWindow, 1);
        double error       = 0;
        for (SizeType w = 0; w < windows; ++w) {
            const auto first = w * kWindow;
            const auto count = w + 1 == windows ? valid - first : kWindow;
            const auto sampled =
                frost::prepare::detail::largest_power_of_five_leq(count);
            std::vector<float> rows(sampled * kChannels);
            for (SizeType i = 0; i < sampled; ++i) {
                std::copy_n(raw.data() +
                                ((first + (i * count / sampled)) * kChannels),
                            kChannels, rows.data() + (i * kChannels));
            }
            std::array<float, kChannels> location{};
            std::array<float, kChannels> scale{};
            frost::prepare::rfi::detail::measure_bandpass(rows, location, scale,
                                                          sampled, kChannels);
            for (SizeType c = 0; c < kChannels; ++c) {
                REQUIRE(frost::prepare::rfi::detail::refine_bandpass(
                    rows.data() + c, sampled, kChannels, location[c],
                    scale[c]));
                for (SizeType t = first; t < first + count; ++t) {
                    const float expected =
                        (raw[(t * kChannels) + c] - location[c]) *
                        (1 / scale[c]);
                    error = std::max<double>(
                        error, std::abs(actual[(c * kGulp) + t] - expected));
                }
            }
        }
        CHECK(error < 0.00001);
    }
}
