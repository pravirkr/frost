// `frost cutout`: one pass over a filterbank for the candidates of a file.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <highfive/highfive.hpp>

#include <frost/common/config.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/input.hpp>

#include "support/cutout_reader.hpp"
#include "support/cutouts.hpp"
#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"
#include "support/test_helpers.hpp"

using frost::SizeType;
using frost::config::PipelineConfig;
using frost::output::CutoutStats;
using frost::search::Giant;
using frost::test::cutout_candidate;
using frost::test::CutoutBand;
using frost::test::read_column;
using frost::test::read_plane;

namespace {

constexpr CutoutBand kBand{
    .nchans = 128, .fch1 = 1498.0, .foff = -4.0, .tsamp = 1.0e-3};
constexpr SizeType kSamples = 200000;

// Bursts at both ends of the file with nothing between, two overlapping, one
// in a quarter of the band, one wide.
struct Observation {
    std::filesystem::path dir = frost::test::unique_temp_dir("cutout_stream");
    std::string path          = (dir / "obs.fil").string();
    std::vector<Giant> rows;

    Observation() {
        frost::testing::FakeFilterbankSpec spec;
        spec.nchans      = kBand.nchans;
        spec.nsamps      = kSamples;
        spec.fch1        = kBand.fch1;
        spec.foff        = kBand.foff;
        spec.noise_sigma = 8.0F;
        std::vector<frost::testing::InjectedPulse> pulses;
        const auto add = [&](SizeType start, SizeType width, double dm,
                             float amplitude, SizeType lo, SizeType hi) {
            pulses.push_back({.start      = start,
                              .width      = width,
                              .amplitude  = amplitude,
                              .dm         = static_cast<float>(dm),
                              .chan_start = kBand.nchans - hi,
                              .chan_end   = kBand.nchans - 1 - lo});
            // `start` is at the centre of the highest channel.
            const double centre = static_cast<double>(start) +
                                  (0.5 * static_cast<double>(width - 1)) -
                                  kBand.delay(dm, kBand.fch1);
            rows.push_back(cutout_candidate(kBand, {.centre  = centre,
                                                    .width   = width,
                                                    .dm      = dm,
                                                    .chan_lo = lo,
                                                    .chan_hi = hi}));
        };
        add(3000, 8, 60.0, 16.0F, 0, 128);
        add(3040, 4, 90.0, 20.0F, 0, 128);
        add(9000, 8, 60.0, 40.0F, 32, 64);
        add(180000, 64, 30.0, 8.0F, 0, 128);
        frost::testing::write_fake_filterbank(path, spec, pulses);
    }
};

PipelineConfig config_for(const Observation& obs, const std::string& name) {
    PipelineConfig cfg;
    cfg.input.files       = {obs.path};
    cfg.nsamps_gulp       = 8192;
    cfg.dedisp.dm_max     = 100.0F;
    cfg.cutout.output_dir = (obs.dir / name).string();
    cfg.cutout.width_max  = 0.0;
    return cfg;
}

CutoutStats run(const PipelineConfig& cfg, const std::vector<Giant>& rows) {
    auto source = frost::pipeline::open_input(cfg.input);
    return frost::output::run_offline_cutouts(cfg, source, rows);
}

HighFive::File shard(const PipelineConfig& cfg) {
    return HighFive::File(cfg.cutout.output_dir + "/candidates_cutouts_0000.h5",
                          HighFive::File::ReadOnly);
}

} // namespace

TEST_CASE("offline cutouts find their pulses in one pass that skips gaps",
          "[cutout][offline]") {
    const Observation obs;
    auto cfg         = config_for(obs, "out");
    cfg.async_io     = GENERATE(false, true);
    const auto stats = run(cfg, obs.rows);
    CHECK(stats.written == 4);
    CHECK(stats.dropped_evicted == 0);
    // Two clusters of bursts, 170000 samples apart.
    CHECK(stats.samples_read <= SizeType{10} * 8192);
    const auto file  = shard(cfg);
    const auto order = read_column<uint64_t>(file, "source_row_idx");
    const auto ft    = read_plane(file, "data_freq_time");
    const auto dmt   = read_plane(file, "data_dm_time");
    const auto full  = read_plane(file, "data_freq_time_full");
    const auto level = read_column<uint8_t>(file, "subband_level");
    for (SizeType i = 0; i < order.size(); ++i) {
        INFO("row " << order[i]);
        CHECK(frost::test::brightest_row_of(ft, i) == 128);
        CHECK(frost::test::brightest_row_of(full, i) == 128);
        const auto* plane = dmt.row(i);
        const auto peak =
            std::max_element(plane, plane + std::ptrdiff_t{256} * 256) - plane;
        CHECK(std::abs((peak / 256) - 128) <= 10);
        CHECK(std::abs((peak % 256) - 128) <= 1);
        CHECK(level[i] == (order[i] == 2 ? 2 : 0)); // a quarter of the band
        if (order[i] == 2) {
            // Its own band is all pulse; of the whole band, a quarter is.
            SizeType own   = 0;
            SizeType whole = 0;
            for (SizeType f = 0; f < 256; ++f) {
                own += ft.at(i, 128, f) > 2.0F ? 1U : 0U;
                whole += full.at(i, 128, f) > 2.0F ? 1U : 0U;
            }
            CHECK(own > 230);
            CHECK(whole > 50);
            CHECK(whole < 90);
        }
    }
}

TEST_CASE("offline cutouts do not depend on the order of the candidates",
          "[cutout][offline]") {
    const Observation obs;
    auto rows = obs.rows;
    for (SizeType i = 0; i < 60; ++i) {
        rows.push_back(cutout_candidate(
            kBand, {.centre = 2000.0 + (37.0 * static_cast<double>(i)),
                    .width  = 1 + (i % 9),
                    .dm     = static_cast<double>(i)}));
    }
    std::vector<SizeType> shuffled(rows.size());
    for (SizeType i = 0; i < rows.size(); ++i) {
        shuffled[i] = i;
    }
    std::ranges::shuffle(shuffled, std::mt19937(5));
    std::vector<Giant> mixed;
    mixed.reserve(rows.size());
    for (const auto i : shuffled) {
        mixed.push_back(rows[i]);
    }
    const auto a  = config_for(obs, "sorted");
    const auto b  = config_for(obs, "shuffled");
    const auto sa = run(a, rows);
    const auto sb = run(b, mixed);
    CHECK(sa.written > 0);
    CHECK(sa.written == sb.written);
    CHECK(sa.written == rows.size());
    const auto first  = shard(a);
    const auto second = shard(b);
    for (const char* name :
         {"data_freq_time", "data_dm_time", "data_freq_time_full"}) {
        CHECK(read_plane(first, name).data == read_plane(second, name).data);
    }
    const auto from_a = read_column<uint64_t>(first, "source_row_idx");
    const auto from_b = read_column<uint64_t>(second, "source_row_idx");
    REQUIRE(from_a.size() == from_b.size());
    for (std::size_t i = 0; i < from_a.size(); ++i) {
        CHECK(shuffled[from_b[i]] == from_a[i]);
    }
}

TEST_CASE("offline cutouts honour the limits and the bands asked for",
          "[cutout][offline]") {
    const Observation obs;
    auto rows               = obs.rows;
    rows[0].snr             = 7.0F;
    auto cfg                = config_for(obs, "limits");
    cfg.cutout.snr_min      = 8.0F;
    cfg.cutout.dm_min       = 40.0;
    cfg.cutout.dm_max       = 80.0;
    cfg.cutout.subband_mode = frost::config::CutoutSubbandMode::kBest;
    const auto stats        = run(cfg, rows);
    CHECK(stats.written == 1); // the sub-band burst
    CHECK(stats.skipped_filter == 3);
    const auto file = shard(cfg);
    CHECK(read_column<uint64_t>(file, "source_row_idx") ==
          std::vector<uint64_t>{2});
    CHECK_FALSE(file.exist("data_freq_time_full"));

    // Default width_max (30 ms) drops the 64 ms burst and keeps the 4 and 8 ms
    // ones.
    auto by_width             = config_for(obs, "width_default");
    by_width.cutout.width_max = frost::config::CutoutConfig{}.width_max;
    const auto w_default      = run(by_width, obs.rows);
    CHECK(w_default.written == 3);
    CHECK(w_default.skipped_filter == 1);
    auto kept_default =
        read_column<uint64_t>(shard(by_width), "source_row_idx");
    std::ranges::sort(kept_default);
    CHECK(kept_default == std::vector<uint64_t>{0, 1, 2});

    // Tighter width_max keeps only the 4 ms burst.
    by_width.cutout.output_dir = (obs.dir / "width_5ms").string();
    by_width.cutout.width_max  = 5.0;
    const auto w_tight         = run(by_width, obs.rows);
    CHECK(w_tight.written == 1);
    CHECK(w_tight.skipped_filter == 3);
    CHECK(read_column<uint64_t>(shard(by_width), "source_row_idx") ==
          std::vector<uint64_t>{1});

    // members_min filters clusters below the member threshold.
    auto with_members             = obs.rows;
    with_members[0].members       = 1;
    with_members[1].members       = 2;
    with_members[2].members       = 3;
    with_members[3].members       = 7;
    auto by_members               = config_for(obs, "members_min");
    by_members.cutout.members_min = 3;
    const auto m_res              = run(by_members, with_members);
    CHECK(m_res.written == 2);
    CHECK(m_res.skipped_filter == 2);
    auto kept_members =
        read_column<uint64_t>(shard(by_members), "source_row_idx");
    std::ranges::sort(kept_members);
    CHECK(kept_members == std::vector<uint64_t>{2, 3});

    // Nothing left to cut out: no file, and no error.
    cfg.cutout.output_dir = (obs.dir / "none").string();
    cfg.cutout.snr_min    = 1000.0F;
    CHECK(run(cfg, rows).written == 0);
    CHECK(frost::test::files_with(cfg.cutout.output_dir, ".h5").empty());

    // Candidates of another file are refused.
    rows[1].samp_idx = kSamples + 5;
    CHECK_THROWS_AS(run(cfg, rows), std::invalid_argument);
}

TEST_CASE("full-band candidates have two planes", "[cutout][offline]") {
    const Observation obs;
    const auto cfg = config_for(obs, "two");
    CHECK(run(cfg, {obs.rows[0], obs.rows[3]}).written == 2);
    CHECK_FALSE(shard(cfg).exist("data_freq_time_full"));
}

TEST_CASE("offline cutouts at the ends of the file are padded with zeros",
          "[cutout][offline]") {
    const Observation obs;
    const auto cfg = config_for(obs, "ends");
    const std::vector<Giant> rows{
        cutout_candidate(kBand, {.centre = 10.0, .width = 1}),
        cutout_candidate(
            kBand, {.centre = static_cast<double>(kSamples - 11), .width = 1})};
    CHECK(run(cfg, rows).written == 2);
    const auto ft   = read_plane(shard(cfg), "data_freq_time");
    const auto zero = [&](SizeType i, SizeType t) {
        return std::all_of(ft.row(i) + (t * 256), ft.row(i) + ((t + 1) * 256),
                           [](float x) { return x == 0.0F; });
    };
    // Bin 128 is sample 10, and sample kSamples - 11.
    CHECK(zero(0, 117));
    CHECK_FALSE(zero(0, 118));
    CHECK_FALSE(zero(1, 138));
    CHECK(zero(1, 139));
}

TEST_CASE("GPU offline cutouts match the CPU ones",
          "[cutout][offline][gpu][parity]") {
    const Observation obs;
    auto cfg = config_for(obs, "cpu");
    CHECK(run(cfg, obs.rows).written == 4);
    const auto cpu        = shard(cfg);
    cfg.dedisp.device     = frost::test::require_gpu_backend();
    cfg.cutout.output_dir = (obs.dir / "gpu").string();
    CHECK(run(cfg, obs.rows).written == 4);
    const auto gpu = shard(cfg);
    CHECK(read_column<uint64_t>(cpu, "source_row_idx") ==
          read_column<uint64_t>(gpu, "source_row_idx"));
    CHECK(read_column<float>(cpu, "masked_frac") ==
          read_column<float>(gpu, "masked_frac"));
    for (const char* name :
         {"data_freq_time", "data_dm_time", "data_freq_time_full"}) {
        const auto a = read_plane(cpu, name);
        const auto b = read_plane(gpu, name);
        double worst = 0.0;
        for (std::size_t i = 0; i < a.data.size(); ++i) {
            worst = std::max(
                worst, std::abs(static_cast<double>(a.data[i]) - b.data[i]));
        }
        INFO(name);
        // Device RFI replaces cells to 1e-3 (docs/architecture.md).
        CHECK(worst < 5.0e-3);
    }
}

TEST_CASE("offline cutouts take nothing from the search's own settings",
          "[cutout][offline][memory]") {
    // As a run.toml of a search with cutouts and a large candidate buffer
    // gives them: neither counts, and the gulp may be as short as the
    // widest boxcar.
    const Observation obs;
    auto plain                = config_for(obs, "plain");
    plain.nsamps_gulp         = 4096;
    auto cfg                  = config_for(obs, "search");
    cfg.nsamps_gulp           = 4096;
    cfg.search.boxcar_max     = 4096;
    cfg.search.max_candidates = SizeType{1} << 28U; // tens of GiB
    cfg.cutout.enabled        = true;
    plain.memory_limit_mib    = 1024;
    cfg.memory_limit_mib      = 1024;
    const auto expected       = run(plain, obs.rows);
    const auto stats          = run(cfg, obs.rows);
    CHECK(stats.written == 4);
    CHECK(stats.samples_read == expected.samples_read);
    CHECK(stats.ring_bytes == expected.ring_bytes);
}
