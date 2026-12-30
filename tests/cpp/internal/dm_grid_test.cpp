// The trial DMs, before the FDMT plan quantises them.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/common/dm_grids.hpp>

#include <frost/common/numeric.hpp>
#include <frost/pipeline/dedisp.hpp>

#include "lib/internal/engine_config.hpp"

using frost::pipeline::DedispPlanConfig;
using frost::pipeline::engine::generate_dm_list;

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

TEST_CASE("dm_max_snr_loss uses dmt's S/N-loss grid and chan_dm",
          "[dedisp][grid]") {
    auto cfg            = make_config();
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
    const auto plan  = frost::pipeline::make_dmt_fdmt_plan(cfg);
    CHECK(plan.get_chan_dm() == 25.0);
}

TEST_CASE("generate_dm_list forwards static kill_mask to dmt",
          "[dedisp][grid]") {
    auto cfg            = make_config();
    cfg.nchans          = 64;
    cfg.f0              = 1200.0F;
    cfg.df              = -4.0F; // 944..1200 MHz
    cfg.dt              = 1.0e-4F;
    cfg.dm_max          = 500.0F;
    cfg.dm_pulse_width  = 0.0F;
    cfg.dm_max_snr_loss = 0.05F;
    const auto full     = generate_dm_list(cfg);

    // Mask the lowest 32 channels (ascending order: indices 0..31), raising
    // the active bottom edge and coarsening the DM grid.
    cfg.kill_mask.assign(cfg.nchans, 1U);
    for (std::size_t c = 0; c < 32; ++c) {
        cfg.kill_mask[c] = 0U;
    }
    const auto masked = generate_dm_list(cfg);
    CHECK(masked.size() < full.size());

    dmt::plans::DMGridConfig model;
    model.f_min        = 946.0;
    model.f_max        = 1202.0;
    model.nchans       = cfg.nchans;
    model.tsamp        = cfg.dt;
    model.pulse_width  = 0.0;
    model.max_snr_loss = 0.05;
    model.kill_mask    = cfg.kill_mask;
    const auto expected =
        dmt::plans::generate_dm_grid(model, cfg.dm_min, cfg.dm_max);
    REQUIRE(masked.size() == expected.size());
    CHECK(masked.front() == static_cast<float>(expected.front()));
    CHECK(masked.back() == static_cast<float>(expected.back()));

    // Wrong kill_mask length is rejected; an all-masked setup falls back to
    // the unmasked grid cleanly.
    cfg.kill_mask.assign(cfg.nchans, 0U);
    CHECK(generate_dm_list(cfg).size() == full.size());
    cfg.kill_mask.resize(cfg.nchans - 1);
    CHECK_THROWS_AS(generate_dm_list(cfg), std::invalid_argument);
}

TEST_CASE("dmt's grid refuses a DM range under one sample of delay",
          "[dedisp][grid]") {
    auto cfg            = make_config(); // 16 x 1 MHz at 1400 MHz, 1 ms
    cfg.dm_max          = 10.0F;         // about half a sample
    cfg.dm_max_snr_loss = 0.1F;
    CHECK_THROWS_AS(generate_dm_list(cfg), std::invalid_argument);
}

TEST_CASE(
    "generate_dm_list rejects an invalid dm_max_snr_loss or non-finite input",
    "[dedisp][robust]") {
    auto dd = make_config();
    CHECK_NOTHROW(generate_dm_list(dd));

    dd.dm_max_snr_loss = 0.0F;
    CHECK_THROWS_AS(generate_dm_list(dd), std::invalid_argument);
    dd.dm_max_snr_loss = 1.0F;
    CHECK_THROWS_AS(generate_dm_list(dd), std::invalid_argument);
    // NaN as bits, so fast-math cannot fold it, and dm_max 0 so that no later
    // check rejects the plan instead.
    const std::uint32_t nan_bits = 0x7FC00000U;
    std::memcpy(&dd.dm_max_snr_loss, &nan_bits, sizeof(dd.dm_max_snr_loss));
    dd.dm_max = 0.0F;
    CHECK_THROWS_WITH(generate_dm_list(dd),
                      Catch::Matchers::ContainsSubstring("generate_dm_list"));

    dd = make_config();
    // Inject the external representation without first loading infinity
    // through a floating-point value under finite-only assumptions.
    const std::uint32_t infinity_bits = 0x7F800000U;
    std::memcpy(&dd.dm_max, &infinity_bits, sizeof(dd.dm_max));
    REQUIRE_FALSE(frost::is_finite(dd.dm_max));
    CHECK_THROWS_AS(generate_dm_list(dd), std::invalid_argument);
}
