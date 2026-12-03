#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include <frost/config/config.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"

using frost::SizeType;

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
    std::ifstream in(std::filesystem::path(cfg.output.output_dir) /
                     "candidates.cand");
    std::string row;
    double best = 0.0;
    while (std::getline(in, row)) {
        std::istringstream cols(row);
        double snr = 0.0;
        cols >> snr;
        best = std::max(best, snr);
    }
    return {dropped, best};
}

} // namespace

TEST_CASE("keep_brightest keeps the pulse when noise fills the capacity",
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

    // Ample capacities first: nothing is dropped under either policy.
    cfg.search.max_cands_per_dm = 4096;
    cfg.search.overflow_policy  = dmt::OverflowPolicy::kDropNew;
    auto ample                  = cfg;
    ample.output.output_dir     = (dir / "ample").string();
    std::filesystem::create_directories(ample.output.output_dir);
    const auto [none_dropped, pulse] = run(ample);
    REQUIRE(none_dropped == 0);
    REQUIRE(pulse > 10.0);

    cfg.search.max_candidates   = 32;
    cfg.search.max_cands_per_dm = 4;

    // Control: at the same capacities, drop_new keeps whatever came first.
    auto first              = cfg;
    first.output.output_dir = (dir / "first").string();
    std::filesystem::create_directories(first.output.output_dir);
    const auto [first_dropped, first_kept] = run(first);
    REQUIRE(first_dropped > 0);
    CHECK(first_kept < pulse);

    cfg.search.overflow_policy = dmt::OverflowPolicy::kKeepBrightest;
    cfg.output.output_dir      = (dir / "capped").string();
    std::filesystem::create_directories(cfg.output.output_dir);
    const auto [dropped, kept] = run(cfg);
    CHECK(dropped > 0);
    CHECK(kept == pulse);
    std::filesystem::remove_all(dir);
}
