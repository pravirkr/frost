#include <algorithm>
#include <filesystem>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/cand_reader.hpp"
#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"

using frost::SizeType;
using frost::test::read_cand;

namespace {

// (detections dropped by the engine, brightest S/N written).
std::pair<SizeType, double> run(frost::config::PipelineConfig cfg) {
    SizeType dropped = 0;
    {
        auto source = frost::pipeline::open_input(cfg.input);
        frost::pipeline::Pipeline pipeline(cfg, source);
        while (pipeline.execute() != 0) {
        }
        dropped = pipeline.profile().dropped_global +
                  pipeline.profile().dropped_per_dm;
    }
    const auto rows = read_cand(std::filesystem::path(cfg.output.output_dir) /
                                "candidates.cand");
    return {dropped, frost::test::brightest_row(rows).snr};
}

} // namespace

TEST_CASE("the pulse is kept when noise fills the candidate capacity",
          "[pipeline][overflow]") {
    const auto dir = frost::test::unique_temp_dir("overflow_policy");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 32;
    spec.nsamps      = 8192;
    spec.fch1        = 1500.0;
    spec.foff        = -4.0;
    spec.noise_sigma = 6.0F;
    frost::config::PipelineConfig cfg;
    cfg.input.files = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec,
        {{.start = 6000, .width = 4, .amplitude = 25.0F, .dm = 40.0F}})};
    // Keep RFI excision from flagging the noise the test relies on.
    cfg.rfi.broad.enabled     = false;
    cfg.rfi.narrow.enabled    = false;
    cfg.dedisp.dm_max         = 80.0F;
    cfg.dedisp.dm_pulse_width = 1000.0F;
    cfg.search.boxcar_max     = 32;
    // A low threshold: noise crosses it all over the gulp.
    cfg.search.detect_thresh = 3.0F;
    cfg.nsamps_gulp          = 4096;
    cfg.baseline_length      = 1.0F;

    // Ample capacities first: nothing is dropped.
    cfg.search.max_cands_per_dm = 1024;
    auto ample                  = cfg;
    ample.output.output_dir     = (dir / "ample").string();
    std::filesystem::create_directories(ample.output.output_dir);
    const auto [none_dropped, pulse] = run(ample);
    REQUIRE(none_dropped == 0);
    REQUIRE(pulse > 10.0);

    cfg.search.max_candidates   = 32;
    cfg.search.max_cands_per_dm = 4;
    cfg.output.output_dir       = (dir / "capped").string();
    std::filesystem::create_directories(cfg.output.output_dir);
    const auto [dropped, kept] = run(cfg);
    CHECK(dropped > 0);
    CHECK(kept == pulse);
}

TEST_CASE("a narrow pulse is kept alongside brighter wide red noise",
          "[pipeline][overflow]") {
    const auto dir = frost::test::unique_temp_dir("overflow_width_split");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 32;
    spec.nsamps      = 16384;
    spec.fch1        = 1500.0;
    spec.foff        = -4.0;
    spec.noise_sigma = 6.0F;

    // One narrow pulse (w = 4, ~18 sigma at w = 4) plus 20 brighter wide
    // red-noise bumps (w = 128, ~21 sigma at w = 128 but only ~7.5 sigma at
    // w <= 16) at the same DM in one gulp with max_cands_per_dm = 8 and
    // boxcar_max = 256. The width split protects the narrow band
    // (w <= 16) from eviction by the brighter wide bumps.
    std::vector<frost::testing::InjectedPulse> pulses;
    pulses.push_back(
        {.start = 1000, .width = 4, .amplitude = 10.0F, .dm = 40.0F});
    for (SizeType i = 0; i < 20; ++i) {
        pulses.push_back({.start     = 1600 + (i * 650),
                          .width     = 128,
                          .amplitude = 2.0F,
                          .dm        = 40.0F});
    }

    frost::config::PipelineConfig cfg;
    cfg.input.files             = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, pulses)};
    cfg.rfi.broad.enabled       = false;
    cfg.rfi.narrow.enabled      = false;
    cfg.rfi.zero_dm             = frost::prepare::rfi::ZeroDMMode::kOff;
    cfg.dedisp.dm_min           = 35.0F;
    cfg.dedisp.dm_max           = 45.0F;
    cfg.dedisp.dm_pulse_width   = 1000.0F;
    cfg.search.boxcar_max       = 256;
    cfg.search.detect_thresh    = 6.0F;
    cfg.search.max_cands_per_dm = 8;
    cfg.search.max_candidates   = 4096;
    cfg.nsamps_gulp             = 16384;
    cfg.baseline_length         = 1.0F;
    cfg.output.output_dir       = (dir / "out").string();
    std::filesystem::create_directories(cfg.output.output_dir);

    {
        auto source = frost::pipeline::open_input(cfg.input);
        frost::pipeline::Pipeline pipeline(cfg, source);
        while (pipeline.execute() != 0) {
        }
        CHECK(pipeline.profile().dropped_per_dm > 0);
    }

    // start=1000 at f_high=1500 MHz arrives at f_low=1372 MHz near
    // sample ~1225 for DM=40 (all 20 wide excursions start >= 1600).
    CHECK(std::ranges::any_of(
        read_cand(std::filesystem::path(cfg.output.output_dir) /
                  "candidates.cand"),
        [](const auto& row) {
            return row.samp_idx >= 1000 && row.samp_idx <= 1400 &&
                   row.filter_idx <= 4 && row.snr > 8.0;
        }));
}
