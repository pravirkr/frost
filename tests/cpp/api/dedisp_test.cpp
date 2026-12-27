#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/algorithms/fdmt_boxcar.hpp>

#include <frost/pipeline/dedisp.hpp>

using frost::pipeline::DedispPlanConfig;

namespace {

DedispPlanConfig make_config() {
    DedispPlanConfig cfg;
    cfg.nchans          = 16;
    cfg.dt              = 1.0e-3F; // 1 ms
    cfg.f0              = 1400.0F; // MHz
    cfg.df              = -1.0F;   // MHz, decreasing with channel index
    cfg.dm_min          = 0.0F;
    cfg.dm_max          = 50.0F;
    cfg.dm_pulse_width  = 1000.0F; // microseconds
    cfg.dm_max_snr_loss = 0.10F;
    return cfg;
}

} // namespace

TEST_CASE("FDMT search depth includes staggered bands in the plan",
          "[dedisp][subband]") {
    auto cfg         = make_config();
    cfg.nchans       = 64; // six tree levels: depths up to 5
    cfg.block_nsamps = 1024;
    for (const auto depth : {0U, 1U, 2U, 3U, 4U}) {
        cfg.subband_depth = depth;
        auto plan         = frost::pipeline::make_dmt_fdmt_plan(cfg);
        CHECK(plan.get_subband_depth() == depth);
        dmt::BoxcarConfig search;
        search.max_boxcar = 16;
        const dmt::algorithms::FDMTBoxcar engine(std::move(plan), search);
        const auto& planes = engine.get_search_plans();
        // Depth k adds 2^k tree bands and 2^k - 1 staggered ones.
        std::size_t expected  = 0;
        std::size_t staggered = 0;
        for (unsigned k = 0; k <= depth; ++k) {
            expected += (std::size_t{2} << k) - 1;
            staggered += (std::size_t{1} << k) - 1;
        }
        CHECK(planes.size() == expected);
        std::size_t overlapping = 0;
        for (const auto& plane : planes) {
            if (plane.staggered) {
                ++overlapping;
                CHECK(plane.chan_begin > 0);
                CHECK(plane.chan_end < cfg.nchans);
            }
        }
        CHECK(overlapping == staggered);
    }
    // Sub-bands stop one level short of single channels.
    cfg.subband_depth = 6;
    CHECK_THROWS_WITH(frost::pipeline::make_dmt_fdmt_plan(cfg),
                      Catch::Matchers::ContainsSubstring(
                          "too deep for 64 channels: at most 5"));
}

TEST_CASE("FDMT plan uses ascending channel edges for either axis",
          "[dedisp]") {
    auto cfg              = make_config();
    cfg.block_nsamps      = 1024;
    const auto descending = frost::pipeline::make_dmt_fdmt_plan(cfg);
    CHECK(descending.get_f_min() == 1384.5F);
    CHECK(descending.get_f_max() == 1400.5F);
    cfg.f0               = 1385.0F;
    cfg.df               = 1.0F;
    const auto ascending = frost::pipeline::make_dmt_fdmt_plan(cfg);
    CHECK(ascending.get_f_min() == descending.get_f_min());
    CHECK(ascending.get_f_max() == descending.get_f_max());
    CHECK(ascending.get_dm_grid_final() == descending.get_dm_grid_final());
    cfg.df = 0.0F;
    CHECK_THROWS_AS(frost::pipeline::make_dmt_fdmt_plan(cfg),
                    std::invalid_argument);
    cfg.df     = 1.0F;
    cfg.nchans = 1;
    CHECK_THROWS_AS(frost::pipeline::make_dmt_fdmt_plan(cfg),
                    std::invalid_argument);
    cfg.nchans = 16;
    cfg.f0     = 0.1F;
    CHECK_THROWS_AS(frost::pipeline::make_dmt_fdmt_plan(cfg),
                    std::invalid_argument);
}
