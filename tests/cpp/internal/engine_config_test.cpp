// How frost's overflow policy reaches dmt (lib/pipeline/engine_config.hpp).
#include "lib/pipeline/engine_config.hpp"

#include <catch2/catch_test_macros.hpp>

using dmt::OverflowPolicy;
using frost::pipeline::engine::boxcar_config;
using frost::pipeline::engine::dmt_overflow_policy;

TEST_CASE("keep_brightest maps to dmt's width-split policy",
          "[config][overflow]") {
    CHECK(dmt_overflow_policy(OverflowPolicy::kKeepBrightest) ==
          OverflowPolicy::kKeepBrightestByWidth);
    CHECK(dmt_overflow_policy(OverflowPolicy::kDropNew) ==
          OverflowPolicy::kDropNew);

    frost::config::SearchConfig search;
    search.overflow_policy = OverflowPolicy::kKeepBrightest;
    CHECK(boxcar_config(search).overflow_policy ==
          OverflowPolicy::kKeepBrightestByWidth);
    search.overflow_policy = OverflowPolicy::kDropNew;
    CHECK(boxcar_config(search).overflow_policy == OverflowPolicy::kDropNew);
}
