// Several beams in one process: each beam's candidates must be exactly those
// of a single-beam run of the same configuration on its own input.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/common/backend.hpp>
#include <omp.h>
#include <psrio/block_source.hpp>
#include <psrio/formats/memory.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/multibeam.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"
#include "support/test_helpers.hpp"

using frost::SizeType;

namespace {

constexpr SizeType kNChans = 32;

frost::testing::FakeFilterbankSpec spec(SizeType nsamps) {
    frost::testing::FakeFilterbankSpec s;
    s.nchans      = kNChans;
    s.nsamps      = nsamps;
    s.tsamp       = 0.001;
    s.fch1        = 1500.0;
    s.foff        = -4.0;
    s.noise_sigma = 6.0F;
    return s;
}

// A different pulse and noise realisation per beam, so a mix-up of beams
// shows in the output.
std::string
write_beam(const std::filesystem::path& dir, SizeType beam, SizeType nsamps) {
    const float dm     = 30.0F + (15.0F * static_cast<float>(beam));
    const auto start   = 5000 + (500 * beam);
    const auto samples = frost::testing::fake_samples(
        spec(nsamps),
        {{.start = start, .width = 4, .amplitude = 25.0F, .dm = dm}},
        1234U + static_cast<unsigned>(beam));
    return frost::testing::write_sigproc(
        (dir / ("b" + std::to_string(beam) + ".fil")).string(), spec(nsamps),
        samples);
}

// Several gulps on this fixture.
frost::config::PipelineConfig search_config(const std::filesystem::path& out,
                                            dmt::Backend backend) {
    frost::config::PipelineConfig cfg;
    cfg.dedisp.dm_min         = 0.0F;
    cfg.dedisp.dm_max         = 80.0F;
    cfg.dedisp.dm_pulse_width = 1000.0F;
    cfg.dedisp.device         = backend;
    cfg.search.boxcar_max     = 32;
    cfg.search.detect_thresh  = 6.0F;
    cfg.nsamps_gulp           = 4096;
    cfg.baseline_length       = 1.0F;
    cfg.memory_limit_mib      = 3072;
    cfg.output.output_dir     = out.string();
    return cfg;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), {}};
}

std::string single_run(frost::config::PipelineConfig cfg,
                       const std::string& file,
                       const std::filesystem::path& out) {
    cfg.input.files       = {file};
    cfg.output.output_dir = out.string();
    std::filesystem::create_directories(out);
    {
        auto source = frost::pipeline::open_input(cfg.input);
        frost::pipeline::Pipeline pipeline(cfg, source);
        while (pipeline.execute() != 0) {
        }
    }
    return read_file(out / "candidates.cand");
}

// Runs `files` as one multi-beam search and checks every beam against its
// single-beam run.
void check_beams_match(const std::vector<std::string>& files,
                       const std::filesystem::path& dir,
                       dmt::Backend backend,
                       int nthreads = 1) {
    auto base            = search_config(dir / "multi", backend);
    base.dedisp.nthreads = nthreads;
    std::vector<psrio::BlockSource> sources;
    sources.reserve(files.size());
    for (const auto& file : files) {
        frost::config::InputConfig in;
        in.files = {file};
        sources.push_back(frost::pipeline::open_input(in));
    }
    std::vector<psrio::BlockSource*> ptrs;
    for (auto& source : sources)
        ptrs.push_back(&source);
    auto plan = frost::pipeline::plan_multibeam(base, ptrs, false);
    REQUIRE(plan.configs.size() == files.size());
    const int expected_plan_threads =
        backend == dmt::Backend::kCPU ? nthreads : 1;
    for (SizeType k = 0; k < files.size(); ++k) {
        plan.configs[k].input.files = {files[k]};
        CHECK(plan.configs[k].dedisp.nthreads == expected_plan_threads);
        CHECK(plan.configs[k].memory_limit_mib ==
              base.memory_limit_mib / files.size());
        CHECK(plan.configs[k].nsamps_gulp == base.nsamps_gulp);
        CHECK(plan.configs[k].output.output_dir ==
              (dir / "multi" / ("beam" + std::to_string(k + 1))).string());
    }
    {
        frost::pipeline::MultiBeamPipeline pipeline(plan.configs, ptrs);
        CHECK(pipeline.nbeams() == files.size());
        if (backend != dmt::Backend::kCPU) {
            for (SizeType k = 0; k < files.size(); ++k) {
                CHECK(pipeline.beam(k).profile().threads == 1);
            }
        }
        SizeType cycles = 0;
        while (pipeline.execute() != 0)
            ++cycles;
        CHECK(pipeline.cycle_seconds().size() == cycles);
    }
    for (SizeType k = 0; k < files.size(); ++k) {
        const auto multi =
            read_file(std::filesystem::path(plan.configs[k].output.output_dir) /
                      "candidates.cand");
        const auto single =
            single_run(plan.configs[k], files[k],
                       dir / ("single" + std::to_string(k + 1)));
        INFO("beam " << (k + 1));
        CHECK_FALSE(single.empty());
        CHECK(multi == single);
    }
}

} // namespace

TEST_CASE("each beam of a multi-beam search matches its single-beam run",
          "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam");
    const std::vector<std::string> files = {write_beam(dir, 0, 12288),
                                            write_beam(dir, 1, 12288),
                                            write_beam(dir, 2, 12288)};
    SECTION("one beam") {
        check_beams_match({files[0]}, dir / "n1", dmt::Backend::kCPU);
    }
    SECTION("two beams") {
        check_beams_match({files[0], files[1]}, dir / "n2", dmt::Backend::kCPU);
    }
    SECTION("three beams") {
        check_beams_match(files, dir / "n3", dmt::Backend::kCPU);
    }
    SECTION("three beams parallel on CPU") {
        check_beams_match(files, dir / "n3_t2", dmt::Backend::kCPU, 2);
    }
    SECTION("two beams of two threads each on CPU") {
        const int levels = omp_get_max_active_levels();
        omp_set_max_active_levels(1);
        check_beams_match({files[0], files[1]}, dir / "n2_t4",
                          dmt::Backend::kCPU, 4);
        CHECK(omp_get_max_active_levels() == 1);
        omp_set_max_active_levels(levels);
    }
    SECTION("beams of different lengths each run to their end") {
        std::filesystem::create_directories(dir / "short");
        const auto short_beam = write_beam(dir / "short", 1, 6144);
        check_beams_match({files[0], short_beam, files[2]}, dir / "n3short",
                          dmt::Backend::kCPU);
    }
}

TEST_CASE("a multi-beam search refuses beams of different setups",
          "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam_setup");
    const auto a   = write_beam(dir, 0, 8192);
    auto other     = spec(8192);
    other.foff     = -2.0;
    const auto b   = frost::testing::write_sigproc(
        (dir / "other.fil").string(), other,
        frost::testing::fake_samples(other, {}, 7U));
    std::vector<psrio::BlockSource> sources;
    for (const auto& file : {a, b}) {
        frost::config::InputConfig in;
        in.files = {file};
        sources.push_back(frost::pipeline::open_input(in));
    }
    std::vector<psrio::BlockSource*> ptrs = {&sources[0], &sources[1]};
    CHECK_THROWS_AS(
        frost::pipeline::plan_multibeam(
            search_config(dir / "out", dmt::Backend::kCPU), ptrs, false),
        std::invalid_argument);
}

TEST_CASE("a multi-beam plan needs beams and memory for each", "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam_plan");
    frost::config::InputConfig in;
    in.files                              = {write_beam(dir, 0, 8192)};
    auto first                            = frost::pipeline::open_input(in);
    in.files                              = {write_beam(dir, 1, 8192)};
    auto second                           = frost::pipeline::open_input(in);
    std::vector<psrio::BlockSource*> ptrs = {&first, &second};
    auto cfg = search_config(dir / "out", dmt::Backend::kCPU);
    CHECK_THROWS_AS(frost::pipeline::plan_multibeam(cfg, {}, false),
                    std::invalid_argument);
    cfg.memory_limit_mib = 1;
    CHECK_THROWS_AS(frost::pipeline::plan_multibeam(cfg, ptrs, false),
                    std::runtime_error);
    // A tight pool shortens the default gulp, alike for every beam.
    cfg.memory_limit_mib      = 256;
    cfg.nsamps_gulp           = frost::config::PipelineConfig{}.nsamps_gulp;
    cfg.search.max_candidates = 2000;
    const auto plan = frost::pipeline::plan_multibeam(cfg, ptrs, true);
    REQUIRE(plan.configs.size() == 2);
    CHECK(plan.configs[0].nsamps_gulp < cfg.nsamps_gulp);
    CHECK(plan.configs[0].nsamps_gulp == plan.configs[1].nsamps_gulp);
    CHECK_THROWS(frost::pipeline::plan_multibeam(cfg, ptrs, false));

    // A 32-bit beam needs a shorter gulp than an 8-bit one. Both get it, and
    // both plans say that the default was shortened.
    auto wide        = spec(8192);
    wide.nbits       = 32;
    in.files         = {frost::testing::write_sigproc(
        (dir / "float.fil").string(), wide,
        std::vector<std::byte>(8192 * kNChans * sizeof(float)))};
    auto floats      = frost::pipeline::open_input(in);
    ptrs             = {&first, &floats};
    const auto mixed = frost::pipeline::plan_multibeam(cfg, ptrs, true);
    CHECK(mixed.configs[0].nsamps_gulp < plan.configs[0].nsamps_gulp);
    for (const auto& check : mixed.checks) {
        CHECK(check.lowered);
        CHECK(check.gulp_requested == cfg.nsamps_gulp);
        CHECK(check.gulp_used == mixed.configs[0].nsamps_gulp);
    }
}

TEST_CASE("a multi-beam pipeline refuses configurations that differ",
          "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam_configs");
    frost::config::InputConfig in;
    in.files                              = {write_beam(dir, 0, 8192)};
    auto first                            = frost::pipeline::open_input(in);
    auto second                           = frost::pipeline::open_input(in);
    std::vector<psrio::BlockSource*> ptrs = {&first, &second};
    const auto cfg     = search_config(dir / "out", dmt::Backend::kCPU);
    const auto refused = [&](auto change) {
        std::vector<frost::config::PipelineConfig> configs{cfg, cfg};
        change(configs);
        CHECK_THROWS_AS(frost::pipeline::MultiBeamPipeline(configs, ptrs),
                        std::invalid_argument);
    };
    refused([](auto& c) { c.pop_back(); });
    refused([](auto& c) { c[1].nsamps_gulp *= 2; });
    refused([](auto& c) { c[1].dedisp.device = dmt::Backend::kCUDA; });
    refused([](auto& c) { c[1].dedisp.nthreads = 0; });
}

TEST_CASE("an error in one parallel beam is rethrown", "[multibeam]") {
    constexpr SizeType kNSamps = 4096;
    const auto dir  = frost::test::unique_temp_dir("multibeam_error");
    const auto beam = [&](bool bad) {
        psrio::MemoryInfo info;
        info.nchans = kNChans;
        info.nbits  = 32;
        info.tsamp  = 0.001;
        info.fch1   = 1500.0;
        info.foff   = -4.0;
        std::vector<float> samples(kNChans * kNSamps);
        for (SizeType i = 0; i < samples.size(); ++i)
            samples[i] = static_cast<float>((i * 7919U) % 101U);
        // Bits, not a constant: the build uses fast-math.
        const std::uint32_t nan = 0x7FC00000U;
        if (bad)
            std::memcpy(&samples[5000], &nan, sizeof(nan));
        std::vector<std::byte> bytes(samples.size() * sizeof(float));
        std::memcpy(bytes.data(), samples.data(), bytes.size());
        return psrio::BlockSource(psrio::MemoryBlock(info, std::move(bytes)));
    };
    auto good                             = beam(false);
    auto bad                              = beam(true);
    std::vector<psrio::BlockSource*> ptrs = {&good, &bad};
    auto cfg            = search_config(dir / "out", dmt::Backend::kCPU);
    cfg.dedisp.nthreads = 2;
    const auto plan     = frost::pipeline::plan_multibeam(cfg, ptrs, false);
    frost::pipeline::MultiBeamPipeline pipeline(plan.configs, ptrs);
    CHECK_THROWS_WITH(pipeline.execute(),
                      Catch::Matchers::ContainsSubstring("finite"));
}

TEST_CASE("a multi-beam plan sizes the sub-band candidate store it runs with",
          "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam_capacity");
    frost::config::InputConfig in;
    in.files                  = {write_beam(dir, 0, 8192)};
    auto first                = frost::pipeline::open_input(in);
    in.files                  = {write_beam(dir, 1, 8192)};
    auto second               = frost::pipeline::open_input(in);
    auto cfg                  = search_config(dir / "out", dmt::Backend::kCPU);
    cfg.search.subband_levels = 1;
    cfg.search.max_candidates = 64;
    auto want                 = cfg;
    const auto capacity = frost::pipeline::resolve_search_capacity(want, first);
    std::vector<psrio::BlockSource*> ptrs = {&first, &second};
    const auto plan = frost::pipeline::plan_multibeam(cfg, ptrs, false);
    REQUIRE(capacity > cfg.search.max_candidates);
    for (const auto& beam : plan.configs) {
        CHECK(beam.search.max_candidates == capacity);
    }
}

TEST_CASE("a device multi-beam plan warns that it ignores nthreads",
          "[gpu][multibeam]") {
    const auto backend = frost::test::require_gpu_backend();
    const auto dir     = frost::test::unique_temp_dir("multibeam_threads");
    frost::config::InputConfig in;
    in.files                              = {write_beam(dir, 0, 8192)};
    auto source                           = frost::pipeline::open_input(in);
    auto cfg                              = search_config(dir / "out", backend);
    cfg.dedisp.nthreads                   = 4;
    std::vector<psrio::BlockSource*> ptrs = {&source};
    const frost::test::LogCapture capture;
    const auto plan = frost::pipeline::plan_multibeam(cfg, ptrs, false);
    CHECK(plan.configs[0].dedisp.nthreads == 1);
    CHECK(capture.text().find("ignores nthreads (4)") != std::string::npos);
}

TEST_CASE("each beam of a device multi-beam search matches its single-beam "
          "run",
          "[gpu][multibeam]") {
    const auto backend = frost::test::require_gpu_backend();
    const frost::test::RestoreThreads restore;
    omp_set_num_threads(4);
    const auto dir = frost::test::unique_temp_dir("multibeam_gpu");
    const std::vector<std::string> files = {write_beam(dir, 0, 12288),
                                            write_beam(dir, 1, 12288),
                                            write_beam(dir, 2, 12288)};
    check_beams_match(files, dir / "n3", backend, 4);
    CHECK(omp_get_max_threads() == 4);
}
