// Cutouts of a running search, and the wait of a sub-band search that sizes
// their ring.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <highfive/highfive.hpp>
#include <toml++/toml.h>

#include <frost/common/config.hpp>
#include <frost/output/cutout.hpp>
#include <frost/output/provenance.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/cand_reader.hpp"
#include "support/cutout_reader.hpp"
#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"
#include "support/test_helpers.hpp"

using frost::SizeType;
using frost::config::PipelineConfig;
using frost::test::read_column;
using frost::test::read_plane;

namespace {

// A band wide enough for sub-bands with very different delays: 768 to 1792
// MHz, with a wide burst close to the end of a gulp, a narrow one and one in
// the lowest quarter of the band. `spec` gives the rest of the header.
std::string write_observation(const std::filesystem::path& dir,
                              unsigned seed                           = 1234,
                              frost::testing::FakeFilterbankSpec spec = {}) {
    spec.nchans = 128;
    spec.nsamps = 100000;
    spec.fch1   = 1788.0;
    spec.foff   = -8.0;
    // Not a whole number of 1/8 sigma codes per count: with 8 counts per sigma
    // the input's steps and the codes' coincide, and every sample of a channel
    // is rounded by the same amount.
    spec.noise_sigma = 11.3F;
    return frost::testing::write_fake_filterbank(
        (dir / ("obs" + std::to_string(seed) + ".fil")).string(), spec,
        {{.start = 32000, .width = 512, .amplitude = 5.6F, .dm = 60.0F},
         {.start = 50000, .width = 8, .amplitude = 22.0F, .dm = 40.0F},
         {.start      = 70000,
          .width      = 16,
          .amplitude  = 34.0F,
          .dm         = 80.0F,
          .chan_start = 96,
          .chan_end   = 127}},
        seed);
}

PipelineConfig config_for(const std::filesystem::path& dir,
                          const std::string& path,
                          const std::string& name) {
    PipelineConfig cfg;
    cfg.input.files           = {path};
    cfg.output.output_dir     = (dir / name).string();
    cfg.nsamps_gulp           = 16384;
    cfg.baseline_length       = 4.0F;
    cfg.dedisp.dm_max         = 100.0F;
    cfg.dedisp.dm_pulse_width = 1000.0F;
    cfg.search.boxcar_max     = 512;
    cfg.search.subband_levels = 2;
    cfg.search.detect_thresh  = 10.0F;
    cfg.cutout.enabled        = true;
    cfg.cutout.width_max      = 0.0;
    return cfg;
}

frost::pipeline::RunProfile run(const PipelineConfig& cfg) {
    auto source = frost::pipeline::open_input(cfg.input);
    frost::pipeline::Pipeline pipeline(cfg, source);
    while (pipeline.execute() != 0) {
    }
    return pipeline.profile();
}

HighFive::File shard(const std::string& dir) {
    return HighFive::File(dir + "/candidates_cutouts_0000.h5",
                          HighFive::File::ReadOnly);
}

// S/N of the pulse in the summed profile, in units of the profile's noise.
double profile_snr(const frost::test::CutoutPlane& plane, SizeType i) {
    std::vector<double> sums(256, 0.0);
    for (SizeType t = 0; t < 256; ++t) {
        for (SizeType f = 0; f < 256; ++f) {
            sums[t] += plane.at(i, t, f);
        }
    }
    double mean = 0.0;
    double var  = 0.0;
    for (SizeType t = 0; t < 100; ++t) {
        mean += sums[t] / 100.0;
    }
    for (SizeType t = 0; t < 100; ++t) {
        var += (sums[t] - mean) * (sums[t] - mean) / 100.0;
    }
    return (sums[127] + sums[128] + sums[129] - (3.0 * mean)) /
           std::sqrt(3.0 * var);
}

} // namespace

TEST_CASE("a running search cuts out what frost cutout does afterwards",
          "[cutout][online]") {
    const auto dir             = frost::test::unique_temp_dir("cutout_online");
    const auto path            = write_observation(dir);
    auto cfg                   = config_for(dir, path, "search");
    cfg.search.waterfall_nbits = GENERATE(32, 8);
    const auto profile         = run(cfg);
    const auto cand =
        (std::filesystem::path(cfg.output.output_dir) / "candidates.cand")
            .string();
    const auto rows = frost::test::read_cand(cand);
    REQUIRE(rows.size() >= 3);
    // Every row is there, the wide burst with its late tail included.
    CHECK(profile.cutouts.written == rows.size());
    CHECK(profile.cutouts.dropped_evicted == 0);
    CHECK(profile.cutouts.files == 1);
    CHECK(profile.cutout_s > 0.0);
    CHECK(std::ranges::any_of(
        rows, [](const auto& r) { return r.best_width >= 256; }));

    auto later              = cfg;
    later.cutout.enabled    = false;
    later.cutout.output_dir = (dir / "later").string();
    auto source             = frost::pipeline::open_input(cfg.input);
    const std::vector<std::string> list{cand};
    const auto stats = frost::output::run_offline_cutouts(
        later, source, frost::output::read_candidates(list));
    CHECK(stats.written == rows.size());

    const auto online  = shard(cfg.output.output_dir);
    const auto offline = shard(later.cutout.output_dir);
    std::map<uint64_t, SizeType> place;
    const auto after = read_column<uint64_t>(offline, "source_row_idx");
    for (SizeType i = 0; i < after.size(); ++i) {
        place[after[i]] = i;
    }
    const auto order = read_column<uint64_t>(online, "source_row_idx");
    for (const char* name :
         {"data_freq_time", "data_dm_time", "data_freq_time_full"}) {
        const auto a = read_plane(online, name);
        const auto b = read_plane(offline, name);
        for (SizeType i = 0; i < order.size(); ++i) {
            INFO(name << ", row " << order[i]);
            REQUIRE(place.contains(order[i]));
            const auto j = place[order[i]];
            double sum   = 0.0;
            for (SizeType k = 0; k < SizeType{256} * 256; ++k) {
                const double d = a.row(i)[k] - b.row(j)[k];
                sum += d * d;
            }
            // 8-bit codes against floats.
            CHECK(std::sqrt(sum / 65536.0) < 0.06);
            if (std::string(name) == "data_freq_time" &&
                rows[order[i]].best_snr > 20.0) {
                CHECK(std::abs((profile_snr(a, i) / profile_snr(b, j)) - 1.0) <
                      0.01);
                // The window is complete: no blank row.
                CHECK(profile_snr(a, i) > 10.0);
                CHECK(a.at(i, 255, 100) != 0.0F);
            }
        }
    }
}

TEST_CASE("a sub-band search with a narrow top band keeps a bounded ring",
          "[cutout][online][ring]") {
    // UWL at depth 4: across the top sub-band, a wide boxcar's DM tolerance
    // is thousands of units, and without the search's own limit candidates
    // would be held, and data kept, for minutes.
    const auto dir = frost::test::unique_temp_dir("cutout_memory");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans     = 3328;
    spec.nsamps     = 16;
    spec.fch1       = 4031.5;
    spec.foff       = -1.0;
    spec.tsamp      = 128.0e-6;
    const auto path = frost::testing::write_fake_filterbank(
        (dir / "uwl.fil").string(), spec, {});
    auto cfg                  = config_for(dir, path, "none");
    cfg.dedisp.dm_max         = 1100.0F;
    cfg.search.boxcar_max     = 128;
    cfg.search.subband_levels = 4;
    cfg.nsamps_gulp           = 140288;
    const auto source         = frost::pipeline::open_input(cfg.input);
    const auto needed = frost::output::estimate_cutout_memory(cfg, source);
    // Two sweeps of the band and a gulp, as 8-bit samples, plus batches.
    const double sweep =
        dmt::dispersion_delay(1100.0, 704.0, 4032.0) / spec.tsamp;
    CHECK(static_cast<double>(needed) <
          (3328.0 * 1.5 * ((3.0 * sweep) + 140288.0)) + 1.0e9);
    cfg.cutout.ring_mib = 512;
    CHECK(frost::output::estimate_cutout_memory(cfg, source) < needed);
    cfg.cutout.enabled = false;
    CHECK(frost::output::estimate_cutout_memory(cfg, source) == 0);
}

TEST_CASE("default cutout width_max filters wide pulses and bounds ring memory",
          "[cutout][online]") {
    const auto dir       = frost::test::unique_temp_dir("cutout_width_max");
    const auto path      = write_observation(dir);
    auto cfg             = config_for(dir, path, "search");
    cfg.cutout.width_max = frost::config::CutoutConfig{}.width_max;
    CHECK(cfg.cutout.width_max == 30.0);

    // Bounding cutout width shrinks the online ring compared to unlimited
    // width.
    const auto source          = frost::pipeline::open_input(cfg.input);
    auto unlimited             = cfg;
    unlimited.cutout.width_max = 0.0;
    CHECK(frost::output::estimate_cutout_memory(cfg, source) <
          frost::output::estimate_cutout_memory(unlimited, source));

    const auto profile = run(cfg);
    const auto cand =
        (std::filesystem::path(cfg.output.output_dir) / "candidates.cand")
            .string();
    const auto rows = frost::test::read_cand(cand);
    REQUIRE(rows.size() >= 3);
    CHECK(profile.cutouts.skipped_filter >= 1);
    CHECK(profile.cutouts.written + profile.cutouts.skipped_filter ==
          rows.size());
    const auto widths =
        read_column<uint32_t>(shard(cfg.output.output_dir), "width_best");
    REQUIRE(widths.size() == profile.cutouts.written);
    CHECK(std::ranges::all_of(
        widths, [](uint32_t w) { return static_cast<double>(w) <= 30.0; }));
}

TEST_CASE("online cutouts filter by members_min and keep kChain ring headroom",
          "[cutout][online]") {
    const auto dir  = frost::test::unique_temp_dir("cutout_members_chain");
    const auto path = write_observation(dir);
    auto full_cfg   = config_for(dir, path, "all");
    const auto full_profile = run(full_cfg);
    const auto all_rows     = frost::test::read_cand(
        std::filesystem::path(full_cfg.output.output_dir) / "candidates.cand");
    REQUIRE(all_rows.size() >= 3);
    CHECK(full_profile.cutouts.dropped_evicted == 0);

    SizeType min_mem = all_rows[0].members;
    SizeType max_mem = all_rows[0].members;
    for (const auto& r : all_rows) {
        min_mem = std::min(min_mem, r.members);
        max_mem = std::max(max_mem, r.members);
    }
    if (max_mem > min_mem) {
        auto mem_cfg               = config_for(dir, path, "members");
        mem_cfg.cutout.members_min = max_mem;
        const auto mem_profile     = run(mem_cfg);
        CHECK(mem_profile.cutouts.written >= 1);
        CHECK(mem_profile.cutouts.skipped_filter >= 1);
        CHECK(mem_profile.cutouts.written +
                  mem_profile.cutouts.skipped_filter ==
              all_rows.size());
        const auto kept_members =
            read_column<uint32_t>(shard(mem_cfg.output.output_dir), "members");
        CHECK(std::ranges::all_of(kept_members,
                                  [&](uint32_t m) { return m >= max_mem; }));
    }

    // Ring memory includes extra headroom for kChain over kSeeded.
    const auto source          = frost::pipeline::open_input(full_cfg.input);
    auto seeded                = full_cfg;
    seeded.search.cluster_mode = frost::search::ClusterMode::kSeeded;
    CHECK(frost::output::estimate_cutout_memory(full_cfg, source) >
          frost::output::estimate_cutout_memory(seeded, source));
}

TEST_CASE("candidates whose data have left a small ring are counted",
          "[cutout][online][ring]") {
    const auto dir      = frost::test::unique_temp_dir("cutout_evicted");
    const auto path     = write_observation(dir);
    auto cfg            = config_for(dir, path, "search");
    cfg.cutout.ring_mib = 1;
    const frost::test::LogCapture log;
    const auto profile = run(cfg);
    const auto& cut    = profile.cutouts;
    CHECK(cut.dropped_evicted > 0);
    CHECK(cut.written + cut.dropped_evicted == profile.candidates);
    CHECK(log.text().find("not cut out") != std::string::npos);
}

TEST_CASE("a limit per gulp keeps the brightest candidates",
          "[cutout][online]") {
    const auto dir           = frost::test::unique_temp_dir("cutout_limit");
    const auto path          = write_observation(dir);
    auto cfg                 = config_for(dir, path, "search");
    cfg.search.detect_thresh = 7.0F;
    cfg.cutout.max_per_gulp  = 1;
    const auto profile       = run(cfg);
    const auto& cut          = profile.cutouts;
    CHECK(cut.written + cut.skipped_limit == profile.candidates);
    const auto rows = frost::test::read_cand(
        std::filesystem::path(cfg.output.output_dir) / "candidates.cand");
    const auto brightest = static_cast<uint64_t>(
        std::ranges::max_element(rows, {}, &frost::test::CandRow::best_snr) -
        rows.begin());
    const auto kept =
        read_column<uint64_t>(shard(cfg.output.output_dir), "source_row_idx");
    CHECK(std::ranges::find(kept, brightest) != kept.end());
}

TEST_CASE("beams share their cutout files", "[cutout][online][multibeam]") {
    const auto dir     = frost::test::unique_temp_dir("cutout_beams");
    PipelineConfig cfg = config_for(dir, write_observation(dir, 1), "search");
    std::vector<psrio::BlockSource> sources;
    std::vector<psrio::BlockSource*> beams;
    sources.reserve(3);
    std::vector<std::string> paths;
    for (unsigned k = 1; k <= 3; ++k) {
        auto input  = cfg.input;
        input.files = {
            write_observation(dir, k,
                              {.tstart      = 58000.0 + k,
                               .source_name = "beam" + std::to_string(k),
                               .src_raj     = 10000.0 * k,
                               .src_dej     = -100000.0 * k})};
        paths.push_back(input.files.front());
        sources.push_back(frost::pipeline::open_input(input));
        beams.push_back(&sources.back());
    }
    cfg.memory_limit_mib = 6000;
    cfg.dedisp.nthreads  = GENERATE(1, 2);
    const frost::test::RestoreThreads restore;
    auto plan = frost::pipeline::plan_multibeam(cfg, beams, false);
    for (std::size_t k = 0; k < paths.size(); ++k) {
        plan.configs[k].input.files = {paths[k]};
    }
    frost::pipeline::MultiBeamPipeline pipeline(plan.configs, beams);
    while (pipeline.execute() != 0) {
    }
    SizeType rows = 0;
    for (SizeType k = 0; k < 3; ++k) {
        const auto& profile = pipeline.beam(k).profile();
        CHECK(profile.cutouts.written == profile.candidates);
        CHECK(profile.cutouts.files == 1);
        rows += profile.candidates;
    }
    const auto file = shard(cfg.output.output_dir);
    const auto beam = read_column<int32_t>(file, "beam_id");
    const auto row  = read_column<uint64_t>(file, "source_row_idx");
    REQUIRE(beam.size() == rows);
    for (int k = 1; k <= 3; ++k) {
        CHECK(std::ranges::count(beam, k) ==
              static_cast<std::ptrdiff_t>(
                  pipeline.beam(static_cast<SizeType>(k - 1))
                      .profile()
                      .candidates));
    }
    CHECK(std::ranges::max(row) < rows);
    // Each beam's own header.
    using frost::test::read_beam_names;
    using frost::test::read_beams;
    CHECK(read_beams<int32_t>(file, "beam_id") ==
          std::vector<int32_t>{1, 2, 3});
    CHECK(read_beam_names(file, "source_name") ==
          std::vector<std::string>{"beam1", "beam2", "beam3"});
    CHECK(read_beam_names(file, "rawdatafile") == paths);
    CHECK(read_beams<double>(file, "tstart_mjd") ==
          std::vector<double>{58001.0, 58002.0, 58003.0});
    CHECK(read_beams<double>(file, "src_raj") ==
          std::vector<double>{10000.0, 20000.0, 30000.0});
    const auto mjd = read_column<double>(file, "mjd_top");
    for (std::size_t i = 0; i < beam.size(); ++i) {
        CHECK(std::floor(mjd[i]) == 58000.0 + beam[i]);
    }
    CHECK(frost::test::files_with(cfg.output.output_dir, ".tmp").empty());
}

TEST_CASE("run.toml records the cutouts and leads frost cutout back to them",
          "[cutout][online][provenance]") {
    const auto dir       = frost::test::unique_temp_dir("cutout_provenance");
    const auto path      = write_observation(dir);
    auto cfg             = config_for(dir, path, "search");
    cfg.rfi.zap_chans    = {{5, 6}};
    cfg.rfi.iqrm.enabled = true;
    cfg.dedisp.nthreads  = 1;
    const auto record    = (dir / "run.toml").string();
    const auto source    = frost::pipeline::open_input(cfg.input);
    frost::output::RunProvenancePlan provenance(record, cfg, source, {});
    frost::pipeline::RunProfile profile;
    profile.cutouts.written         = 12;
    profile.cutouts.dropped_evicted = 3;
    profile.cutout_s                = 0.5;
    provenance.execute("complete", profile);
    const auto table = toml::parse_file(record);
    CHECK(table["run"]["cutout_written"].value<int64_t>() == 12);
    CHECK(table["run"]["cutout_dropped_evicted"].value<int64_t>() == 3);
    CHECK(table["run"]["cutout_seconds"].value<double>() == 0.5);

    const auto back = frost::output::read_provenance_config(record);
    CHECK(back.rfi == cfg.rfi);
    CHECK(back.search == cfg.search);
    CHECK(back.nsamps_gulp == cfg.nsamps_gulp);
    CHECK(back.baseline_length == cfg.baseline_length);
    CHECK(back.dedisp.dm_max == cfg.dedisp.dm_max);
    CHECK(back.cutout == frost::config::CutoutConfig{});
    CHECK(back.input == frost::config::InputConfig{});
    CHECK_THROWS_AS(frost::output::read_provenance_config(path),
                    std::invalid_argument);
}

TEST_CASE("GPU searches cut out the same planes as CPU ones",
          "[cutout][online][gpu][parity]") {
    const auto backend         = frost::test::require_gpu_backend();
    const auto dir             = frost::test::unique_temp_dir("cutout_gpu");
    const auto path            = write_observation(dir);
    auto cfg                   = config_for(dir, path, "cpu");
    cfg.search.waterfall_nbits = GENERATE(32, 8);
    const auto cpu             = run(cfg);
    const auto cpu_dir         = cfg.output.output_dir;
    cfg.output.output_dir      = (dir / "gpu").string();
    cfg.dedisp.device          = backend;
    const auto gpu             = run(cfg);
    CHECK(gpu.cutouts.written == gpu.candidates);
    REQUIRE(gpu.candidates == cpu.candidates);
    const auto a = shard(cpu_dir);
    const auto b = shard(cfg.output.output_dir);
    // Float rounding may order two rows of one gulp differently.
    std::map<uint64_t, SizeType> place;
    const auto samples = read_column<uint64_t>(a, "samp_idx_best");
    for (SizeType i = 0; i < samples.size(); ++i) {
        place[samples[i]] = i;
    }
    const auto on_gpu = read_column<uint64_t>(b, "samp_idx_best");
    const auto ft_cpu = read_plane(a, "data_dm_time");
    const auto ft_gpu = read_plane(b, "data_dm_time");
    const auto dm_cpu = read_column<double>(a, "dm_best");
    const auto dm_gpu = read_column<double>(b, "dm_best");
    SizeType compared = 0;
    for (SizeType i = 0; i < on_gpu.size(); ++i) {
        const auto found = place.find(on_gpu[i]);
        if (found == place.end() || dm_cpu[found->second] != dm_gpu[i]) {
            continue;
        }
        ++compared;
        double sum = 0.0;
        for (SizeType k = 0; k < SizeType{256} * 256; ++k) {
            const double d = ft_cpu.row(found->second)[k] - ft_gpu.row(i)[k];
            sum += d * d;
        }
        CHECK(std::sqrt(sum / 65536.0) < 5.0e-3);
    }
    CHECK(compared > 0);
}

TEST_CASE("pipeline online cutouts record real pre-zero-DM series from "
          "RFICleaner and DeviceRfi",
          "[cutout][online][zerodm]") {
    const auto dir = frost::test::unique_temp_dir("cutout_real_zerodm");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 64;
    spec.nsamps      = 8192;
    spec.tsamp       = 1.0e-3;
    spec.fch1        = 1500.0;
    spec.foff        = -4.0;
    spec.noise_sigma = 8.0F;
    // Inject a DM=0 broadband pulse (removed by zero-DM subtract, visible in
    // data_zerodm_time) at sample 4000, plus a dispersed pulse arriving at the
    // top of the band at sample 4000 so the cutout window centres on it.
    auto samples = frost::testing::fake_samples(
        spec, {{.start = 4000, .width = 2, .amplitude = 28.0F, .dm = 60.0F}},
        42);
    // Add a strong broadband zero-DM spike at samples 4000..4001 across all
    // channels (amplitude ~4 sigma per channel -> ~32 sigma band mean).
    for (SizeType s = 4000; s < 4002; ++s) {
        for (SizeType c = 0; c < spec.nchans; ++c) {
            const auto idx = (s * spec.nchans) + c;
            const int v = static_cast<int>(samples[idx]) + static_cast<int>(32);
            samples[idx] = static_cast<uint8_t>(std::min(v, 255));
        }
    }
    const auto path = frost::testing::write_sigproc(
        (dir / "zdm.fil").string(), spec, std::as_bytes(std::span(samples)));

    const auto check_backend = [&](dmt::Backend backend,
                                   const std::string& name) {
        PipelineConfig cfg;
        cfg.input.files          = {path};
        cfg.output.output_dir    = (dir / name).string();
        cfg.dedisp.device        = backend;
        cfg.nsamps_gulp          = 4096;
        cfg.baseline_length      = 1.0F;
        cfg.dedisp.dm_min        = 20.0F;
        cfg.dedisp.dm_max        = 100.0F;
        cfg.search.boxcar_max    = 32;
        cfg.search.detect_thresh = 8.0F;
        cfg.rfi.narrow.enabled   = false;
        cfg.rfi.broad.enabled    = false;
        cfg.rfi.zero_dm          = frost::prepare::rfi::ZeroDMMode::kSubtract;
        cfg.cutout.enabled       = true;
        cfg.cutout.width_max     = 0.0;
        const auto profile       = run(cfg);
        REQUIRE(profile.cutouts.written >= 1);

        const auto file = shard(cfg.output.output_dir);
        REQUIRE(file.exist("data_zerodm_time"));
        std::vector<std::vector<float>> zdm;
        file.getDataSet("data_zerodm_time").read(zdm);
        REQUIRE(zdm.size() == profile.cutouts.written);
        // The brightest candidate's pre-zero-DM time series must show the
        // broadband spike that zero-DM subtract removed from the waterfall.
        float max_peak = 0.0F;
        for (const auto& row : zdm) {
            REQUIRE(row.size() == 256);
            for (const float v : row) {
                max_peak = std::max(max_peak, v);
            }
        }
        CHECK(max_peak > 6.0F);
    };

    check_backend(dmt::Backend::kCPU, "cpu");
    if (dmt::is_available(dmt::Backend::kCUDA)) {
        check_backend(dmt::Backend::kCUDA, "cuda");
    }
}
