// Several beams in one process: each beam's candidates must be exactly those
// of a single-beam run of the same configuration on its own input.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/common/backend.hpp>
#include <omp.h>
#include <psrio/block_source.hpp>
#include <psrio/formats/memory.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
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
        CHECK(plan.configs[k].memory_limit_mib == base.memory_limit_mib);
        CHECK(plan.configs[k].nsamps_gulp == base.nsamps_gulp);
        CHECK(plan.configs[k].output.output_dir ==
              (dir / "multi" / ("beam" + std::to_string(k + 1))).string());
    }
    if (files.size() > 1) {
        CHECK(plan.engine_budget_bytes > 0);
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

TEST_CASE("shared multi-beam engine matches single-beam with subbands and "
          "8-bit waterfalls",
          "[gpu][multibeam]") {
    const auto backend = frost::test::require_gpu_backend();
    const auto dir     = frost::test::unique_temp_dir("multibeam_gpu_sb8");
    const std::vector<std::string> files = {write_beam(dir, 0, 12288),
                                            write_beam(dir, 1, 8192),
                                            write_beam(dir, 2, 12288)};
    auto base                   = search_config(dir / "multi", backend);
    base.search.subband_levels  = 1;
    base.search.waterfall_nbits = 8;
    base.rfi.moments.enabled    = true;
    base.rfi.iqrm.enabled       = true;
    std::vector<psrio::BlockSource> sources;
    sources.reserve(files.size());
    for (const auto& file : files) {
        frost::config::InputConfig in;
        in.files = {file};
        sources.push_back(frost::pipeline::open_input(in));
    }
    std::vector<psrio::BlockSource*> ptrs;
    for (auto& s : sources) {
        ptrs.push_back(&s);
    }
    auto plan = frost::pipeline::plan_multibeam(base, ptrs, false);
    REQUIRE(plan.engine_budget_bytes > 0);
    {
        frost::pipeline::MultiBeamPipeline pipeline(plan.configs, ptrs);
        // Beams 2..N hold only their BeamState, not another full engine.
        CHECK(pipeline.beam(1).profile().engine_reported_bytes <
              pipeline.beam(0).profile().engine_reported_bytes);
        CHECK(pipeline.beam(2).profile().engine_reported_bytes ==
              pipeline.beam(1).profile().engine_reported_bytes);
        while (pipeline.execute() != 0) {
        }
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

namespace {

// Two beams whose dead channels differ, so that each needs its own mask.
std::vector<std::string> write_masked_beams(const std::filesystem::path& dir) {
    const auto make_masked_beam = [&](SizeType beam_idx, SizeType bad_lo,
                                      SizeType bad_hi) {
        const auto s = spec(8192);
        auto samples = frost::testing::fake_samples(
            s,
            {{.start     = 3000 + (beam_idx * 400),
              .width     = 4,
              .amplitude = 26.0F,
              .dm        = 40.0F + (20.0F * static_cast<float>(beam_idx))}},
            200U + static_cast<unsigned>(beam_idx));
        // Pin distinct channels to a constant value per beam so each beam
        // produces a different dead-channel kill mask inside dmt::BeamState.
        for (SizeType t = 0; t < s.nsamps; ++t) {
            for (SizeType c = bad_lo; c < bad_hi; ++c) {
                samples[(t * s.nchans) + c] = 128;
            }
        }
        return frost::testing::write_sigproc(
            (dir / ("beam" + std::to_string(beam_idx) + ".fil")).string(), s,
            std::as_bytes(std::span(samples)));
    };
    return {make_masked_beam(0, 4, 10), make_masked_beam(1, 20, 26)};
}

} // namespace

TEST_CASE("shared multi-beam engine isolates different dynamic RFI masks per "
          "beam",
          "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam_diff_masks");
    check_beams_match(write_masked_beams(dir), dir / "cpu", dmt::Backend::kCPU);
}

TEST_CASE("shared device engine isolates different dynamic RFI masks per beam",
          "[gpu][multibeam]") {
    const auto backend = frost::test::require_gpu_backend();
    const auto dir     = frost::test::unique_temp_dir("multibeam_gpu_masks");
    check_beams_match(write_masked_beams(dir), dir / "gpu", backend);
}

TEST_CASE("multi-beam pipeline falls back to separate engines for "
          "heterogeneous configs and splits memory",
          "[multibeam]") {
    const auto dir = frost::test::unique_temp_dir("multibeam_hetero");
    const std::vector<std::string> files = {write_beam(dir, 0, 8192),
                                            write_beam(dir, 1, 8192)};
    std::vector<psrio::BlockSource> sources;
    sources.reserve(files.size());
    for (const auto& f : files) {
        frost::config::InputConfig in;
        in.files = {f};
        sources.push_back(frost::pipeline::open_input(in));
    }
    std::vector<psrio::BlockSource*> ptrs = {&sources[0], &sources[1]};

    auto c0 = search_config(dir / "multi" / "beam1", dmt::Backend::kCPU);
    auto c1 = search_config(dir / "multi" / "beam2", dmt::Backend::kCPU);
    c0.dedisp.dm_max    = 100.0F;
    c1.dedisp.dm_max    = 160.0F; // different DM grid -> separate engines
    c0.memory_limit_mib = 1024;
    c1.memory_limit_mib = 1024;
    const std::vector<frost::config::PipelineConfig> cfgs{c0, c1};
    {
        frost::pipeline::MultiBeamPipeline pipeline(cfgs, ptrs);
        // Independent engines: beam 1 does NOT hold a smaller BeamState-only
        // footprint, and its DM trial count reflects its larger dm_max.
        CHECK(pipeline.beam(1).profile().dm_trials >
              pipeline.beam(0).profile().dm_trials);
        while (pipeline.execute() != 0) {
        }
    }
    for (SizeType k = 0; k < files.size(); ++k) {
        const auto multi =
            read_file(std::filesystem::path(cfgs[k].output.output_dir) /
                      "candidates.cand");
        auto ref_cfg             = cfgs[k];
        ref_cfg.memory_limit_mib = cfgs[k].memory_limit_mib / 2;
        const auto single        = single_run(
            ref_cfg, files[k], dir / ("single" + std::to_string(k + 1)));
        CHECK_FALSE(single.empty());
        CHECK(multi == single);
    }

    // Splitting a too-small limit across beams fails cleanly rather than
    // letting each independent engine claim the full limit.
    auto tiny0             = c0;
    auto tiny1             = c1;
    tiny0.memory_limit_mib = 1;
    tiny1.memory_limit_mib = 1;
    CHECK_THROWS_AS(
        frost::pipeline::MultiBeamPipeline(
            std::vector<frost::config::PipelineConfig>{tiny0, tiny1}, ptrs),
        std::runtime_error);

    // A limit that fits either beam alone, but not both.
    const SizeType one_beam =
        std::max(frost::pipeline::minimum_memory(c0, sources[0]).memory_mib,
                 frost::pipeline::minimum_memory(c1, sources[1]).memory_mib);
    auto single0             = c0;
    auto single1             = c1;
    single0.memory_limit_mib = one_beam + (one_beam / 4);
    single1.memory_limit_mib = single0.memory_limit_mib;
    CHECK_NOTHROW(frost::pipeline::Pipeline(single0, sources[0]));
    CHECK_NOTHROW(frost::pipeline::Pipeline(single1, sources[1]));
    CHECK_THROWS_AS(
        frost::pipeline::MultiBeamPipeline(
            std::vector<frost::config::PipelineConfig>{single0, single1}, ptrs),
        std::runtime_error);

    // With a shared engine the budget is settled before the cutout buffers and
    // files are made: a refused run leaves none.
    single0.cutout.enabled    = true;
    single0.cutout.output_dir = (dir / "cutouts").string();
    CHECK_THROWS_AS(
        frost::pipeline::MultiBeamPipeline(
            std::vector<frost::config::PipelineConfig>{single0, single0}, ptrs),
        std::runtime_error);
    CHECK_FALSE(std::filesystem::exists(dir / "cutouts"));
}

TEST_CASE("a tight multi-beam plan falls back to the smallest engine",
          "[multibeam][memory]") {
    constexpr SizeType kBeams = 6;
    const auto dir = frost::test::unique_temp_dir("multibeam_minimum");
    auto band      = spec(16384);
    band.nchans    = 128;
    band.foff      = -300.0 / 128.0;
    std::vector<std::string> files;
    std::vector<psrio::BlockSource> sources;
    sources.reserve(kBeams);
    std::vector<psrio::BlockSource*> ptrs;
    for (SizeType k = 0; k < kBeams; ++k) {
        const auto pulses = std::vector<frost::testing::InjectedPulse>{
            {.start     = 5000 + (500 * k),
             .width     = 4,
             .amplitude = 8.0F,
             .dm        = 30.0F + (10.0F * static_cast<float>(k))}};
        files.push_back(frost::testing::write_sigproc(
            (dir / ("b" + std::to_string(k) + ".fil")).string(), band,
            frost::testing::fake_samples(band, pulses,
                                         1234U + static_cast<unsigned>(k))));
        frost::config::InputConfig in;
        in.files = {files.back()};
        sources.push_back(frost::pipeline::open_input(in));
        ptrs.push_back(&sources.back());
    }
    auto cfg              = search_config(dir / "multi", dmt::Backend::kCPU);
    cfg.nsamps_gulp       = 8192;
    cfg.dedisp.dm_max     = 100.0F;
    cfg.search.boxcar_max = 64;
    cfg.search.subband_levels   = 1;
    cfg.search.max_candidates   = 2000;
    cfg.search.max_cands_per_dm = 16;
    auto one                    = cfg;
    (void)frost::pipeline::resolve_search_capacity(one, sources[0]);
    const auto smallest = frost::pipeline::minimum_memory(one, sources[0]);

    // The engine takes a faster path with more state per beam where it can. At
    // some limits that path does not fit six beams, and what their state
    // leaves is too little for any path: only the smallest engine, with its
    // smaller state, fits.
    const auto plan_at = [&](SizeType limit_mib) {
        cfg.memory_limit_mib = limit_mib;
        return frost::pipeline::plan_multibeam(cfg, ptrs, false);
    };
    SizeType refused = 1;
    SizeType fits    = 4096;
    while (fits - refused > 1) {
        const SizeType middle = refused + ((fits - refused) / 2);
        try {
            (void)plan_at(middle);
            fits = middle;
        } catch (const std::runtime_error&) {
            refused = middle;
        }
    }
    std::optional<frost::pipeline::MultiBeamPlan> plan;
    for (SizeType limit = fits; !plan && limit < fits + 16; ++limit) {
        INFO("limit " << limit << " MiB");
        // More memory never turns a plan into a refusal.
        auto trial = plan_at(limit);
        if (trial.engine_budget_bytes == smallest.engine_bytes) {
            plan = std::move(trial);
        }
    }
    REQUIRE(plan);
    {
        frost::pipeline::MultiBeamPipeline pipeline(plan->configs, ptrs);
        while (pipeline.execute() != 0) {
        }
    }
    for (SizeType k = 0; k < kBeams; ++k) {
        const auto multi = read_file(
            std::filesystem::path(plan->configs[k].output.output_dir) /
            "candidates.cand");
        const auto single =
            single_run(plan->configs[k], files[k],
                       dir / ("single" + std::to_string(k + 1)));
        INFO("beam " << (k + 1));
        CHECK_FALSE(single.empty());
        CHECK(multi == single);
    }
}
