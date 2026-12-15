#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"

using frost::SizeType;

namespace {

// The brightest row: (S/N, sample, DM).
struct Row {
    double snr    = 0.0;
    SizeType samp = 0;
    double dm     = 0.0;
};

Row brightest(const frost::config::PipelineConfig& cfg) {
    {
        auto source = frost::pipeline::open_input(cfg.input);
        frost::pipeline::Pipeline pipeline(cfg, source);
        while (pipeline.execute() != 0) {
        }
    }
    std::ifstream in(std::filesystem::path(cfg.output.output_dir) /
                     "candidates.cand");
    std::string row;
    Row best;
    while (std::getline(in, row)) {
        std::istringstream cols(row);
        Row r;
        double time    = 0.0;
        SizeType width = 0, dm_idx = 0;
        cols >> r.snr >> r.samp >> time >> width >> dm_idx >> r.dm;
        if (r.snr > best.snr)
            best = r;
    }
    return best;
}

} // namespace

TEST_CASE("a coherent DM keeps an unsmeared pulse narrow at the same time",
          "[pipeline][coherent]") {
    const auto dir = frost::test::unique_temp_dir("coherent_dm");
    // A low-frequency band sampled finely: at DM 40 a 1 MHz channel at
    // 370 MHz smears a pulse over about 50 samples, but the injected pulse
    // is unsmeared inside each channel, as coherently dedispersed data is.
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 32;
    spec.nsamps      = 16384;
    spec.tsamp       = 1.0e-4;
    spec.fch1        = 400.0;
    spec.foff        = -1.0;
    spec.noise_sigma = 6.0F;
    frost::config::PipelineConfig cfg;
    cfg.input.files            = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec,
        {{.start = 6000, .width = 4, .amplitude = 30.0F, .dm = 40.0F}})};
    cfg.rfi.broad.enabled      = false;
    cfg.rfi.narrow.enabled     = false;
    cfg.dedisp.dm_min          = 20.0F;
    cfg.dedisp.dm_max          = 60.0F;
    cfg.dedisp.dm_pulse_width  = 100.0F;
    cfg.dedisp.dm_max_snr_loss = 0.05F;
    cfg.search.boxcar_max      = 128;
    cfg.nsamps_gulp            = 8192;
    cfg.baseline_length        = 1.0F;

    auto incoherent              = cfg;
    incoherent.output.output_dir = (dir / "incoherent").string();
    std::filesystem::create_directories(incoherent.output.output_dir);
    auto coherent               = cfg;
    coherent.dedisp.coherent_dm = 40.0F;
    coherent.output.output_dir  = (dir / "coherent").string();
    std::filesystem::create_directories(coherent.output.output_dir);
    {
        auto source     = frost::pipeline::open_input(coherent.input);
        const auto plan = frost::pipeline::make_dmt_fdmt_plan(
            frost::pipeline::make_dedisp_plan_config(coherent, source));
        // Large enough (33 samples here) that leaving it in the times shows.
        REQUIRE(plan.get_level0_causal_delay() > 10);
    }

    const auto plain = brightest(incoherent);
    const auto kept  = brightest(coherent);
    INFO("incoherent " << plain.snr << " at " << plain.samp << " DM "
                       << plain.dm << "; coherent " << kept.snr << " at "
                       << kept.samp << " DM " << kept.dm);
    REQUIRE(plain.snr > 8.0);
    // Modelling the coherent dedispersion recovers the narrow pulse.
    CHECK(kept.snr > 1.3 * plain.snr);
    CHECK(std::abs(kept.dm - 40.0) < 1.0);
    // The time is the trailing end of the pulse as it arrives at the
    // bottom edge of the band (368.5 MHz), with the plan's causal delay
    // taken out. The pulse starts at sample 6000 in the top channel
    // (400 MHz).
    constexpr double kDM = 4.148808e3;
    const double delay   = kDM * 40.0 *
                           ((1.0 / (368.5 * 368.5)) - (1.0 / (400.0 * 400.0))) /
                           spec.tsamp;
    const auto expected =
        6000.0 + std::round(delay) + 3.0; // last of 4 pulse samples
    CHECK(std::abs(static_cast<double>(kept.samp) - expected) <= 2.0);
    std::filesystem::remove_all(dir);
}
