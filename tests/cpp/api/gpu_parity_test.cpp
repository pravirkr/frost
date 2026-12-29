#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <dmt/common/backend.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/cand_reader.hpp"
#include "support/fake_filterbank.hpp"
#include "support/fake_psrfits.hpp"
#include "support/temp_dir.hpp"
#include "support/test_helpers.hpp"

using frost::SizeType;
using frost::test::CandRow;
using frost::test::read_cand;

namespace {

void check_cand_parity(const std::vector<CandRow>& cpu,
                       const std::vector<CandRow>& gpu) {
    REQUIRE(cpu.size() == gpu.size());
    for (SizeType r = 0; r < cpu.size(); ++r) {
        const auto& a = cpu[r];
        const auto& b = gpu[r];
        INFO("row " << r);
        for (const auto field : {&CandRow::snr, &CandRow::best_snr}) {
            CHECK(std::abs(a.*field - b.*field) <= 1.0e-3 * std::abs(a.*field));
        }
        for (const auto field :
             {&CandRow::time, &CandRow::dm, &CandRow::f_low, &CandRow::f_high,
              &CandRow::best_time, &CandRow::best_dm, &CandRow::best_f_low,
              &CandRow::best_f_high}) {
            CHECK(a.*field == Catch::Approx(b.*field).epsilon(1e-4));
        }
        for (const auto field :
             {&CandRow::samp_idx, &CandRow::filter_idx, &CandRow::dm_idx,
              &CandRow::members, &CandRow::begin, &CandRow::end,
              &CandRow::chan_begin, &CandRow::chan_end,
              &CandRow::best_chan_begin, &CandRow::best_chan_end,
              &CandRow::n_extents, &CandRow::best_samp_idx,
              &CandRow::best_width}) {
            CHECK(a.*field == b.*field);
        }
    }
}

std::vector<CandRow> run_cand_file(const std::string& fil,
                                   dmt::Backend which,
                                   const std::filesystem::path& out_dir,
                                   SizeType levels,
                                   bool cluster,
                                   bool rfi) {
    frost::config::PipelineConfig cfg;
    cfg.rfi.broad.enabled     = rfi;
    cfg.rfi.narrow.enabled    = rfi;
    cfg.input.files           = {fil};
    cfg.dedisp.device         = which;
    cfg.dedisp.device_id      = 0;
    cfg.dedisp.dm_min         = 0.0F;
    cfg.dedisp.dm_max         = 80.0F;
    cfg.dedisp.dm_pulse_width = 1000.0F;
    cfg.search.boxcar_max     = 32;
    cfg.search.detect_thresh  = 5.0F;
    cfg.search.cand_sep_dm    = 5;
    cfg.search.cluster_mode   = cluster ? frost::search::ClusterMode::kChain
                                        : frost::search::ClusterMode::kOff;
    cfg.search.subband_levels = levels;
    cfg.nsamps_gulp           = 8192;
    cfg.baseline_length       = 0.5F;
    cfg.output.output_dir     = out_dir.string();
    cfg.output.per_gulp_files = false;
    std::filesystem::create_directories(out_dir);
    frost::config::InputConfig input;
    input.files = {fil};
    auto source = frost::pipeline::open_input(input);
    {
        frost::pipeline::Pipeline pipeline(cfg, source);
        while (pipeline.execute() != 0) {
        }
    }
    return read_cand(out_dir / "candidates.cand");
}

} // namespace

// Every sub-band level must run on the device path (finalization must follow
// plane collection). Candidate files must agree row for row.
TEST_CASE("device pipeline matches the CPU at every sub-band level",
          "[gpu][parity]") {
    const auto backend = frost::test::require_gpu_backend();
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans                                             = 64;
    spec.nsamps                                             = 16384;
    spec.baseline                                           = 100;
    spec.noise_sigma                                        = 3.0F;
    const std::vector<frost::testing::InjectedPulse> pulses = {
        {3000, 6, 40.0F, 40.0F},
        {9000, 6, 60.0F, 30.0F, 0, 15},
        {12000, 10, 30.0F, 55.0F},
    };
    const auto root = frost::test::unique_temp_dir("gpu_parity_levels");
    const auto fil  = frost::testing::write_fake_filterbank(
        (root / "levels.fil").string(), spec, pulses);

    for (const SizeType levels : {SizeType{0}, SizeType{1}, SizeType{2}}) {
        for (const bool rfi : {false, true}) {
            for (const bool cluster : {true, false}) {
                CAPTURE(levels, cluster, rfi);
                const auto tag = std::to_string(levels) +
                                 (cluster ? "c" : "n") + (rfi ? "r" : "x");
                const auto cpu =
                    run_cand_file(fil, dmt::Backend::kCPU, root / ("cpu" + tag),
                                  levels, cluster, rfi);
                const auto gpu = run_cand_file(
                    fil, backend, root / ("gpu" + tag), levels, cluster, rfi);
                if (!rfi) { // default RFI excision may legitimately zap these
                            // pulses
                    REQUIRE_FALSE(cpu.empty());
                }
                check_cand_parity(cpu, gpu);
            }
        }
    }
}

TEST_CASE("device search survives more giants than the per-DM cap",
          "[gpu][robust]") {
    const auto backend = frost::test::require_gpu_backend();
    // A threshold far below the noise floor makes nearly every sample a
    // detection, well beyond the cap per DM trial. The run must complete,
    // count what it drops, and still write candidates.
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 32;
    spec.nsamps      = 16384;
    spec.noise_sigma = 10.0F;
    const auto root  = frost::test::unique_temp_dir("gpu_giant_cap");
    const auto fil   = frost::testing::write_fake_filterbank(
        (root / "noise.fil").string(), spec, {});

    frost::config::PipelineConfig cfg;
    cfg.input.files             = {fil};
    cfg.dedisp.device           = backend;
    cfg.dedisp.dm_min           = 0.0F;
    cfg.dedisp.dm_max           = 10.0F;
    cfg.dedisp.dm_pulse_width   = 1000.0F;
    cfg.rfi.broad.enabled       = false;
    cfg.rfi.narrow.enabled      = false;
    cfg.search.boxcar_max       = 32;
    cfg.search.detect_thresh    = 0.5F;
    cfg.search.peak_mode        = dmt::PeakFindingMode::kAllAboveThreshold;
    cfg.search.cand_sep_time    = 1;
    cfg.search.cluster_mode     = frost::search::ClusterMode::kOff;
    cfg.search.max_cands_per_dm = 1024;
    cfg.nsamps_gulp             = spec.nsamps;
    cfg.baseline_length         = 0.5F;
    cfg.output.output_dir       = (root / "out").string();
    cfg.output.per_gulp_files   = false;
    frost::config::InputConfig input;
    input.files = {fil};
    auto source = frost::pipeline::open_input(input);
    frost::pipeline::Pipeline pipeline(cfg, source);
    // The cap must actually have fired (and been counted), or this test
    // proves nothing about truncation.
    while (pipeline.execute() != 0) {
    }
    CHECK(pipeline.profile().dropped_per_dm > 0);
    // Two DM trials, each filled to the cap.
    CHECK(read_cand(root / "out" / "candidates.cand").size() ==
          2 * cfg.search.max_cands_per_dm);
}

TEST_CASE("device pipeline matches CPU with 8-bit waterfall, kill masks and "
          "short tail",
          "[gpu][parity]") {
    const auto backend = frost::test::require_gpu_backend();
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 64;
    // Two full gulps of 8192 plus a 32-sample warm short tail (< 64 samples).
    spec.nsamps      = 16416;
    spec.baseline    = 100;
    spec.noise_sigma = 3.0F;
    // Pulses below the 5-sigma per-channel narrow-band threshold so default RFI
    // keeps them while dedispersion lifts them well above detect_thresh.
    const std::vector<frost::testing::InjectedPulse> pulses = {
        {3000, 6, 6.0F, 40.0F},
        {10000, 6, 8.0F, 30.0F, 0, 15},
    };
    auto samples = frost::testing::fake_samples(spec, pulses, 99U);
    // Make channel 12 dead so per-gulp kill masks differ from static zaps.
    for (SizeType t = 0; t < spec.nsamps; ++t) {
        samples[(t * spec.nchans) + 12] = 100;
    }
    const auto root = frost::test::unique_temp_dir("gpu_parity_codes_mask");
    const auto fil  = frost::testing::write_sigproc((root / "obs.fil").string(),
                                                    spec, samples);

    auto run_case = [&](dmt::Backend which, SizeType nbits,
                        const std::filesystem::path& out_dir) {
        frost::config::PipelineConfig cfg;
        cfg.input.files           = {fil};
        cfg.dedisp.device         = which;
        cfg.dedisp.nthreads       = which == dmt::Backend::kCPU ? 1 : 4;
        cfg.dedisp.device_id      = 0;
        cfg.dedisp.dm_min         = 0.0F;
        cfg.dedisp.dm_max         = 80.0F;
        cfg.dedisp.dm_pulse_width = 1000.0F;
        cfg.rfi.zap_chans.push_back({4, 7});
        cfg.rfi.moments.enabled    = true;
        cfg.search.boxcar_max      = 32;
        cfg.search.detect_thresh   = 6.0F;
        cfg.search.cand_sep_dm     = 5;
        cfg.search.subband_levels  = 1;
        cfg.search.waterfall_nbits = nbits;
        cfg.nsamps_gulp            = 8192;
        cfg.baseline_length        = 0.5F;
        cfg.output.output_dir      = out_dir.string();
        cfg.output.per_gulp_files  = false;
        std::filesystem::create_directories(out_dir);
        frost::config::InputConfig input;
        input.files = {fil};
        auto source = frost::pipeline::open_input(input);
        {
            const frost::test::LogCapture capture;
            frost::pipeline::Pipeline pipeline(cfg, source);
            CHECK(pipeline.profile().threads == 1);
            if (which != dmt::Backend::kCPU) {
                CHECK(capture.text().find(
                          "ignores nthreads (4); using 1 host thread") !=
                      std::string::npos);
            }
            while (pipeline.execute() != 0) {
            }
        }
        return read_cand(out_dir / "candidates.cand");
    };

    for (const SizeType nbits : {SizeType{32}, SizeType{8}}) {
        CAPTURE(nbits);
        const auto tag = std::to_string(nbits);
        const auto cpu =
            run_case(dmt::Backend::kCPU, nbits, root / ("c" + tag));
        const auto gpu = run_case(backend, nbits, root / ("g" + tag));
        REQUIRE_FALSE(cpu.empty());
        check_cand_parity(cpu, gpu);
    }
}

TEST_CASE("GPU raw PSRFITS decode matches CPU float32 search end to end",
          "[gpu][parity][psrfits]") {
    const auto backend = frost::test::require_gpu_backend();
    const auto root    = frost::test::unique_temp_dir("gpu_psrfits_parity");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans                                             = 64;
    spec.nsamps                                             = 4096;
    spec.tsamp                                              = 0.001;
    spec.fch1                                               = 1500.0;
    spec.foff                                               = -4.0;
    spec.noise_sigma                                        = 6.0F;
    const std::vector<frost::testing::InjectedPulse> pulses = {
        {.start = 1800, .width = 4, .amplitude = 25.0F, .dm = 80.0F},
    };
    const auto samples        = frost::testing::fake_samples(spec, pulses);
    constexpr SizeType kSplit = 2048;
    auto second               = spec;
    second.tstart =
        spec.tstart + (static_cast<double>(kSplit) * spec.tsamp / 86400.0);
    const std::span<const uint8_t> all(samples);
    const auto sf_a = frost::testing::write_fake_psrfits(
        (root / "part_a.sf").string(), spec, all.first(kSplit * spec.nchans),
        256, 0.0);
    const auto sf_b = frost::testing::write_fake_psrfits(
        (root / "part_b.sf").string(), second,
        all.subspan(kSplit * spec.nchans), 256, 0.0);

    const auto run_psrfits = [&](dmt::Backend which, bool async_io,
                                 SizeType waterfall_nbits,
                                 const std::filesystem::path& out_dir) {
        frost::config::PipelineConfig cfg;
        cfg.input.files            = {sf_a, sf_b};
        cfg.dedisp.device          = which;
        cfg.dedisp.device_id       = 0;
        cfg.dedisp.dm_min          = 0.0F;
        cfg.dedisp.dm_max          = 120.0F;
        cfg.search.boxcar_max      = 32;
        cfg.search.detect_thresh   = 6.0F;
        cfg.search.waterfall_nbits = waterfall_nbits;
        cfg.rfi.moments.enabled    = true;
        cfg.rfi.iqrm.enabled       = true;
        cfg.rfi.zero_dm            = frost::prepare::rfi::ZeroDMMode::kPoly;
        cfg.nsamps_gulp            = 1536; // non-NSBLK multiple across files
        cfg.baseline_length        = 0.5F;
        cfg.async_io               = async_io;
        cfg.output.output_dir      = out_dir.string();
        std::filesystem::create_directories(out_dir);
        auto source = frost::pipeline::open_input(cfg.input);
        {
            frost::pipeline::Pipeline pipeline(cfg, source);
            while (pipeline.execute() != 0) {
            }
        }
        return read_cand(out_dir / "candidates.cand");
    };

    for (const bool async_io : {true, false}) {
        for (const SizeType wn : {SizeType{32}, SizeType{8}}) {
            CAPTURE(async_io, wn);
            const std::string tag =
                std::string(async_io ? "a" : "s") + std::to_string(wn);
            const auto cpu = run_psrfits(dmt::Backend::kCPU, async_io, wn,
                                         root / ("c_" + tag));
            const auto gpu =
                run_psrfits(backend, async_io, wn, root / ("g_" + tag));
            REQUIRE_FALSE(cpu.empty());
            check_cand_parity(cpu, gpu);
        }
    }
}

TEST_CASE("GPU packed 1/2/4-bit PSRFITS decode matches CPU float32 search end "
          "to end",
          "[gpu][parity][psrfits]") {
    const auto backend = frost::test::require_gpu_backend();
    const auto root    = frost::test::unique_temp_dir("gpu_psrfits_packed");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 64;
    spec.nsamps      = 4096;
    spec.tsamp       = 0.001;
    spec.fch1        = 1500.0;
    spec.foff        = -4.0;
    spec.noise_sigma = 10.0F;
    const auto raw8  = frost::testing::fake_samples(
        spec, {{.start = 1800, .width = 4, .amplitude = 40.0F, .dm = 80.0F}},
        77);

    for (const int nbits : {1, 2, 4}) {
        CAPTURE(nbits);
        const int levels = 1 << nbits;
        std::vector<uint8_t> digits(raw8.size());
        for (std::size_t i = 0; i < raw8.size(); ++i) {
            const float z =
                (static_cast<float>(raw8[i]) - 128.0F) / spec.noise_sigma;
            int q = 0;
            if (nbits == 1) {
                q = z >= 0.0F ? 1 : 0;
            } else {
                const float scaled =
                    ((z + 2.0F) / 4.0F) * static_cast<float>(levels - 1);
                q = std::clamp(static_cast<int>(std::lround(scaled)), 0,
                               levels - 1);
            }
            digits[i] = static_cast<uint8_t>(q);
        }
        const auto sf = frost::testing::write_fake_psrfits(
            (root / ("packed_" + std::to_string(nbits) + ".sf")).string(), spec,
            digits, 256, 0.0, 0, nbits);

        const auto run_one = [&](dmt::Backend which,
                                 const std::filesystem::path& out_dir) {
            frost::config::PipelineConfig cfg;
            cfg.input.files          = {sf};
            cfg.dedisp.device        = which;
            cfg.dedisp.device_id     = 0;
            cfg.dedisp.dm_min        = 0.0F;
            cfg.dedisp.dm_max        = 120.0F;
            cfg.search.boxcar_max    = 32;
            cfg.search.detect_thresh = 6.0F;
            cfg.rfi.narrow.enabled   = false;
            cfg.rfi.broad.enabled    = false;
            cfg.nsamps_gulp          = 1536; // non-NSBLK multiple
            cfg.baseline_length      = 0.5F;
            cfg.output.output_dir    = out_dir.string();
            std::filesystem::create_directories(out_dir);
            auto source = frost::pipeline::open_input(cfg.input);
            {
                frost::pipeline::Pipeline pipeline(cfg, source);
                while (pipeline.execute() != 0) {
                }
            }
            return read_cand(out_dir / "candidates.cand");
        };

        const auto cpu = run_one(dmt::Backend::kCPU,
                                 root / ("cpu_" + std::to_string(nbits)));
        const auto gpu =
            run_one(backend, root / ("gpu_" + std::to_string(nbits)));
        REQUIRE_FALSE(cpu.empty());
        check_cand_parity(cpu, gpu);
    }
}
