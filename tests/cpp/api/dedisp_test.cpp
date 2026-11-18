#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/algorithms/fdmt_boxcar.hpp>
#include <dmt/common/dm_grids.hpp>

#include <frost/dedisp/dedisp.hpp>

using frost::dedisp::DedispPlanConfig;
using frost::dedisp::generate_dm_list;

namespace {

DedispPlanConfig make_config() {
    DedispPlanConfig cfg;
    cfg.nchans         = 16;
    cfg.dt             = 1.0e-3F; // 1 ms
    cfg.f0             = 1400.0F; // MHz
    cfg.df             = -1.0F;   // MHz, decreasing with channel index
    cfg.dm_min         = 0.0F;
    cfg.dm_max         = 50.0F;
    cfg.dm_pulse_width = 1000.0F; // microseconds
    cfg.dm_tol         = 1.25F;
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
        auto plan         = frost::dedisp::make_dmt_fdmt_plan(cfg);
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
    CHECK_THROWS_WITH(frost::dedisp::make_dmt_fdmt_plan(cfg),
                      Catch::Matchers::ContainsSubstring(
                          "too deep for 64 channels: at most 5"));
}

TEST_CASE("generate_dm_list spans [dm_min, dm_max] with increasing trials",
          "[dedisp]") {
    const auto cfg = make_config();
    const auto dms = generate_dm_list(cfg);

    REQUIRE(dms.size() >= 2);
    CHECK(dms.front() == cfg.dm_min);
    CHECK(dms.back() >= cfg.dm_max);
    for (std::size_t i = 1; i < dms.size(); ++i) {
        CHECK(dms[i] > dms[i - 1]);
    }
}

TEST_CASE("FDMT plan uses ascending channel edges for either axis",
          "[dedisp]") {
    auto cfg              = make_config();
    cfg.block_nsamps      = 1024;
    const auto descending = frost::dedisp::make_dmt_fdmt_plan(cfg);
    CHECK(descending.get_f_min() == 1384.5F);
    CHECK(descending.get_f_max() == 1400.5F);
    cfg.f0               = 1385.0F;
    cfg.df               = 1.0F;
    const auto ascending = frost::dedisp::make_dmt_fdmt_plan(cfg);
    CHECK(ascending.get_f_min() == descending.get_f_min());
    CHECK(ascending.get_f_max() == descending.get_f_max());
    CHECK(ascending.get_dm_grid_final() == descending.get_dm_grid_final());
    cfg.df = 0.0F;
    CHECK_THROWS_AS(frost::dedisp::make_dmt_fdmt_plan(cfg),
                    std::invalid_argument);
    cfg.df     = 1.0F;
    cfg.nchans = 1;
    CHECK_THROWS_AS(frost::dedisp::make_dmt_fdmt_plan(cfg),
                    std::invalid_argument);
    cfg.nchans = 16;
    cfg.f0     = 0.1F;
    CHECK_THROWS_AS(frost::dedisp::make_dmt_fdmt_plan(cfg),
                    std::invalid_argument);
}

TEST_CASE("dm_max_snr_loss uses dmt's S/N-loss grid and chan_dm",
          "[dedisp][grid]") {
    auto cfg = make_config();
    // The default rule is frost's Levin list, which chan_dm does not change.
    const auto levin = generate_dm_list(cfg);
    cfg.chan_dm      = 20.0;
    CHECK(generate_dm_list(cfg) == levin);

    cfg.dm_max_snr_loss = 0.05F;
    for (const double chan_dm : {0.0, 20.0}) {
        cfg.chan_dm     = chan_dm;
        const auto grid = generate_dm_list(cfg);
        dmt::plans::DMGridConfig model;
        model.f_min        = 1384.5;
        model.f_max        = 1400.5;
        model.nchans       = cfg.nchans;
        model.tsamp        = cfg.dt;
        model.pulse_width  = 1.0e-3;
        model.chan_dm      = chan_dm;
        model.max_snr_loss = 0.05;
        const auto expected =
            dmt::plans::generate_dm_grid(model, cfg.dm_min, cfg.dm_max);
        REQUIRE(grid.size() == expected.size());
        CHECK(grid.front() == static_cast<float>(expected.front()));
        CHECK(grid.back() == static_cast<float>(expected.back()));
        const std::vector<double> trials(grid.begin(), grid.end());
        std::vector<double> test;
        for (int i = 0; i <= 500; ++i)
            test.push_back(cfg.dm_max * i / 500.0);
        for (const double loss :
             dmt::plans::calculate_snr_loss(model, trials, test))
            CHECK(loss <= 0.051);
    }
    // Coherently dedispersed channels lose their intra-channel smearing
    // near chan_dm, so a fast-sampled low-frequency band needs more trials.
    cfg.nchans         = 64;
    cfg.dt             = 64.0e-6F;
    cfg.f0             = 400.0F;
    cfg.dm_pulse_width = 0.0F;
    cfg.chan_dm        = 0.0;
    const auto plain   = generate_dm_list(cfg).size();
    cfg.chan_dm        = 25.0;
    CHECK(generate_dm_list(cfg).size() > plain);

    cfg.block_nsamps = 1024;
    const auto plan  = frost::dedisp::make_dmt_fdmt_plan(cfg);
    CHECK(plan.get_chan_dm() == 25.0);
}

TEST_CASE("dmt's grid refuses a DM range under one sample of delay",
          "[dedisp][grid]") {
    auto cfg            = make_config(); // 16 x 1 MHz at 1400 MHz, 1 ms
    cfg.dm_max          = 10.0F;         // about half a sample
    cfg.dm_max_snr_loss = 0.1F;
    CHECK_THROWS_AS(generate_dm_list(cfg), std::invalid_argument);
    cfg.dm_max_snr_loss = 0.0F; // Levin overshoots dm_max
    CHECK_NOTHROW(generate_dm_list(cfg));
}
