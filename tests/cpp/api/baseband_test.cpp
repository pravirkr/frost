#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <dmt/common/backend.hpp>
#include <dmt/common/baseband.hpp>
#include <dmt/common/types.hpp>
#include <dmt/utils/simulate.hpp>
#include <psrio/baseband.hpp>
#include <toml++/toml.h>

#include <frost/config/config.hpp>
#include <frost/pipeline/baseband.hpp>
#include <frost/pipeline/input.hpp>

#include "support/fake_guppi.hpp"
#include "support/temp_dir.hpp"

namespace {

using frost::SizeType;
using frost::config::PipelineConfig;
using frost::config::Sideband;

// A small coherent setup: 8 subbands of 1 MHz at 400 MHz, 1 us sampling.
constexpr float kFCenter   = 400.0F;
constexpr float kBwSub     = 1.0F;
constexpr SizeType kNsub   = 8;
constexpr SizeType kNsamps = SizeType{1} << 20U; // 1.05 s
constexpr double kDm       = 50.0;
constexpr double kFMin =
    static_cast<double>(kFCenter) - (0.5 * kNsub * static_cast<double>(kBwSub));

// Infinite-frequency arrival of a pulse reaching the band bottom at `t`.
double arrival_for_bottom(double t) {
    return t - (dmt::kDispConst * kDm / (kFMin * kFMin));
}

struct Row {
    float snr      = 0.0F;
    SizeType samp  = 0;
    double time    = 0.0;
    SizeType width = 0;
    SizeType dmidx = 0;
    double dm      = 0.0;
};

std::vector<Row> read_cand(const std::filesystem::path& path) {
    std::vector<Row> rows;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        Row r;
        SizeType filter = 0;
        fields >> r.snr >> r.samp >> r.time >> filter >> r.dmidx >> r.dm;
        std::string skip;
        for (int i = 0; i < 14; ++i)
            fields >> skip;
        fields >> r.width;
        rows.push_back(r);
    }
    return rows;
}

// One psrio stream per bank, recorded the GUPPI way (highest subband first,
// lower sideband, signed 8-bit), joined in frequency like GUPPI banks.
psrio::BasebandSource make_source(const std::vector<dmt::ComplexType>& volts,
                                  const std::vector<SizeType>& banks) {
    std::vector<psrio::BasebandSource> bands;
    SizeType first = 0;
    for (const auto nchan : banks) {
        dmt::BasebandFormat format;
        format.order          = "TFPRI"; // psrio's canonical time-major bytes
        format.nbits          = 8;
        format.is_signed      = true;
        format.descending     = true;
        format.lower_sideband = true;
        const auto packed     = dmt::utils::pack_baseband(
            volts, kNsub, kNsamps, format, 16.0F, first, nchan);
        psrio::BasebandHeader header;
        header.npol           = 2;
        header.nchan          = nchan;
        header.nbit           = 8;
        header.ndim           = 2;
        header.samples_signed = true;
        header.tsamp          = 1.0E-6 / static_cast<double>(kBwSub);
        header.tstart         = 60000.0;
        // Centre of this bank's first (highest) subband.
        const double top = static_cast<double>(kFCenter) +
                           (0.5 * kNsub * static_cast<double>(kBwSub));
        header.fch1      = top - ((static_cast<double>(first) + 0.5) *
                                  static_cast<double>(kBwSub));
        header.foff      = -static_cast<double>(kBwSub);
        header.bandwidth =
            -static_cast<double>(nchan) * static_cast<double>(kBwSub);
        header.center_frequency =
            header.fch1 +
            (0.5 * (static_cast<double>(nchan) - 1.0) * header.foff);
        std::vector<std::byte> bytes(packed.size());
        std::transform(packed.begin(), packed.end(), bytes.begin(),
                       [](std::uint8_t b) { return std::byte{b}; });
        bands.emplace_back(psrio::MemoryBaseband(header, std::move(bytes)));
        first += nchan;
    }
    if (bands.size() == 1)
        return std::move(bands.front());
    return psrio::BasebandSource(psrio::FrequencyStitch(std::move(bands)));
}

std::vector<dmt::ComplexType> simulate(const std::vector<double>& bottoms) {
    std::vector<dmt::utils::BasebandPulse> pulses;
    for (const auto t : bottoms) {
        pulses.push_back(
            {.dm = kDm, .t_arrival = arrival_for_bottom(t), .fluence = 120.0});
    }
    return dmt::utils::simulate_baseband(kFCenter, kBwSub, kNsub, kNsamps,
                                         pulses, 1.0F, 7, 1);
}

PipelineConfig base_config(const std::filesystem::path& out) {
    PipelineConfig cfg;
    cfg.input.files          = {"memory"};
    cfg.baseband.sideband    = Sideband::kLower;
    cfg.baseband.tsamp       = 32.0F;
    cfg.dedisp.dm_min        = 30.0F;
    cfg.dedisp.dm_max        = 70.0F;
    cfg.search.boxcar_max    = 32;
    cfg.search.detect_thresh = 8.0F;
    cfg.output.output_dir    = out.string();
    return cfg;
}

struct Run {
    std::vector<Row> rows;
    SizeType blocks   = 0;
    SizeType searched = 0;
    double tsamp      = 0.0;
    SizeType ndm_coh  = 0;
    SizeType rows_all = 0; // DM rows of every coarse trial
    std::vector<double> owned_dms;
};

Run search(const PipelineConfig& cfg, psrio::BasebandSource& source) {
    frost::pipeline::BasebandPipeline pipeline(cfg, source);
    while (!pipeline.finished())
        (void)pipeline.execute();
    Run run;
    run.blocks       = pipeline.profile().gulps;
    run.searched     = pipeline.nsamps_processed();
    run.tsamp        = static_cast<double>(pipeline.plan().get_tsamp());
    const auto& plan = pipeline.plan();
    run.ndm_coh      = plan.get_ndm_coh();
    const auto owned = plan.get_row_owned();
    run.rows_all     = owned.size();
    for (SizeType row = 0; row < owned.size(); ++row) {
        if (owned[row] != 0)
            run.owned_dms.push_back(plan.get_dm(row / plan.get_ndm_fine(),
                                                row % plan.get_ndm_fine()));
    }
    run.rows = read_cand(std::filesystem::path(cfg.output.output_dir) /
                         "candidates.cand");
    return run;
}

const Row* brightest_near(const std::vector<Row>& rows, double t, double tol) {
    const Row* best = nullptr;
    for (const auto& r : rows) {
        if (std::abs(r.time - t) <= tol &&
            (best == nullptr || r.snr > best->snr))
            best = &r;
    }
    return best;
}

} // namespace

TEST_CASE("baseband settings are required, validated and kept apart",
          "[baseband][config]") {
    PipelineConfig cfg;
    cfg.input.files = {"scan.raw"};
    CHECK_THROWS_AS(cfg.validate_baseband(), std::invalid_argument); // sideband
    cfg.baseband.sideband = Sideband::kLower;
    CHECK_THROWS_AS(cfg.validate_baseband(), std::invalid_argument); // tsamp
    cfg.baseband.tsamp = 5.46F;
    CHECK_NOTHROW(cfg.validate_baseband());
    // An intensity run refuses baseband settings, and the reverse.
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    auto intensity        = cfg;
    intensity.nsamps_gulp = 8192;
    CHECK_THROWS_AS(intensity.validate_baseband(), std::invalid_argument);
    intensity                       = cfg;
    intensity.search.subband_levels = 1;
    CHECK_THROWS_AS(intensity.validate_baseband(), std::invalid_argument);
    intensity               = cfg;
    intensity.rfi.zap_chans = {{0, 3}};
    CHECK_THROWS_AS(intensity.validate_baseband(), std::invalid_argument);
    auto range                = cfg;
    range.baseband.freq_range = frost::prepare::rfi::FrequencyRange{900, 700};
    CHECK_THROWS_AS(range.validate_baseband(), std::invalid_argument);

    const auto loaded = PipelineConfig::from_toml_string(
        "[baseband]\nsideband = \"upper\"\nfreq_range = [660, 942.5]\n"
        "tsamp = 2.5\n");
    CHECK(loaded.baseband.sideband == Sideband::kUpper);
    REQUIRE(loaded.baseband.freq_range.has_value());
    CHECK(loaded.baseband.freq_range->lo == 660.0);
    CHECK(loaded.baseband.freq_range->hi == 942.5);
    CHECK(loaded.baseband.tsamp == 2.5F);
    CHECK_THROWS(
        PipelineConfig::from_toml_string("[baseband]\nsideband = \"both\"\n"));
    CHECK_THROWS(
        PipelineConfig::from_toml_string("[baseband]\nfreq_range = [660]\n"));
    CHECK_THROWS(PipelineConfig::from_toml_string("[baseband]\nn_p = 16\n"));
    // Unset optional settings are left out and read back as unset.
    CHECK(PipelineConfig::from_toml_string(PipelineConfig{}.to_toml_string()) ==
          PipelineConfig{});
}

TEST_CASE("baseband search finds dispersed pulses at their DM and time",
          "[baseband]") {
    // One pulse mid-stream and one in the last, short block.
    const std::vector<double> bottoms{0.45, 0.99};
    const auto volts = simulate(bottoms);
    const auto out   = frost::test::unique_temp_dir("baseband_search");
    auto source      = make_source(volts, {4, 4});
    const auto cfg   = base_config(out);
    const auto run   = search(cfg, source);

    INFO("blocks " << run.blocks << ", rows " << run.rows.size());
    // Several blocks: the ring wraps and the stream ends in a tail block.
    CHECK(run.blocks >= 3);
    // Every output sample of the stream is searched, up to the last whose
    // sweep across the band ends inside it.
    CHECK(run.searched > 0);
    for (const auto t : bottoms) {
        const auto* hit = brightest_near(run.rows, t, 8.0 * run.tsamp);
        INFO("pulse reaching the band bottom at " << t << " s");
        REQUIRE(hit != nullptr);
        CHECK(hit->snr > 15.0F);
        CHECK(std::abs(hit->dm - kDm) < 0.3);
        CHECK(hit->width <= 4);
        // The time column is the window's trailing end at the band bottom.
        CHECK(hit->time >= t);
        CHECK(hit->time - t <= static_cast<double>(hit->width + 1) * run.tsamp);
    }
    // Nothing else crosses 8 sigma in Gaussian noise.
    for (const auto& r : run.rows) {
        const bool near_pulse =
            std::any_of(bottoms.begin(), bottoms.end(),
                        [&](double t) { return std::abs(r.time - t) <= 0.05; });
        CHECK(near_pulse);
    }
}

TEST_CASE("baseband rows never repeat a DM that two coherent trials compute",
          "[baseband]") {
    const auto volts   = simulate({0.45});
    const auto out     = frost::test::unique_temp_dir("baseband_seams");
    auto source        = make_source(volts, {8});
    auto cfg           = base_config(out);
    cfg.search.cluster = false; // every detection is written
    const auto run     = search(cfg, source);
    // The plan has coarse seams: several coherent trials whose DM windows
    // overlap, so some rows are not owned.
    REQUIRE(run.ndm_coh >= 2);
    REQUIRE(run.owned_dms.size() < run.rows_all);
    // The owned rows, numbered without gaps, run up in DM: trial adjacency
    // in clustering is DM adjacency across the seams.
    for (std::size_t i = 1; i < run.owned_dms.size(); ++i)
        CHECK(run.owned_dms[i] > run.owned_dms[i - 1]);
    REQUIRE_FALSE(run.rows.empty());
    std::set<std::tuple<SizeType, SizeType, std::int64_t>> seen;
    for (const auto& r : run.rows) {
        const auto key =
            std::tuple{r.samp, r.width,
                       static_cast<std::int64_t>(std::llround(r.dm * 1.0E6))};
        CHECK(seen.insert(key).second);
    }
}

TEST_CASE("baseband search on a GPU matches the CPU",
          "[baseband][gpu][parity]") {
    dmt::Backend gpu = dmt::Backend::kCPU;
    for (const auto backend : dmt::available_backends()) {
        if (backend != dmt::Backend::kCPU)
            gpu = backend;
    }
    if (gpu == dmt::Backend::kCPU)
        SKIP("no CUDA or HIP backend in this build");
    const std::vector<double> bottoms{0.45, 0.99};
    const auto volts      = simulate(bottoms);
    const auto root       = frost::test::unique_temp_dir("baseband_parity");
    auto cpu_source       = make_source(volts, {4, 4});
    auto gpu_source       = make_source(volts, {4, 4});
    auto cpu_cfg          = base_config(root / "cpu");
    auto gpu_cfg          = base_config(root / "gpu");
    gpu_cfg.dedisp.device = gpu;
    const auto cpu        = search(cpu_cfg, cpu_source);
    const auto dev        = search(gpu_cfg, gpu_source);
    CHECK(cpu.blocks == dev.blocks);
    REQUIRE(cpu.rows.size() == dev.rows.size());
    for (std::size_t i = 0; i < cpu.rows.size(); ++i) {
        CHECK(cpu.rows[i].samp == dev.rows[i].samp);
        CHECK(cpu.rows[i].dmidx == dev.rows[i].dmidx);
        CHECK(cpu.rows[i].width == dev.rows[i].width);
        CHECK(std::abs(cpu.rows[i].snr - dev.rows[i].snr) <=
              0.01F * cpu.rows[i].snr);
    }
}

TEST_CASE("frost baseband reads GUPPI RAW banks and records the plan",
          "[baseband][cli]") {
    const std::vector<double> bottoms{0.45, 0.99};
    const auto volts = simulate(bottoms);
    const auto dir   = frost::test::unique_temp_dir("baseband_guppi");
    // Two banks of four subbands, recorded from the top of the band down.
    std::vector<std::filesystem::path> files;
    for (SizeType bank = 0; bank < 2; ++bank) {
        dmt::BasebandFormat format;
        format.order          = "FTPRI";
        format.nbits          = 8;
        format.is_signed      = true;
        format.descending     = true;
        format.lower_sideband = true;
        const auto payload    = dmt::utils::pack_baseband(
            volts, kNsub, kNsamps, format, 16.0F, bank * 4, 4);
        frost::testing::FakeGuppiBank spec;
        spec.obsfreq_mhz = bank == 0 ? 402.0 : 398.0;
        spec.chan_bw_mhz = -1.0;
        spec.nchan       = 4;
        spec.tbin_s      = 1.0E-6;
        spec.payload     = payload;
        files.push_back(dir / fmt::format("bank{}.raw", bank));
        frost::testing::write_fake_guppi(files.back(), spec);
    }

    PipelineConfig cfg = base_config(dir / "lib");
    // Banks in either order on the command line.
    cfg.input.files = {files[1].string(), files[0].string()};
    auto source = frost::pipeline::open_baseband_input(cfg.input, cfg.baseband);
    CHECK(source.nchan() == kNsub);
    CHECK(source.foff() == -1.0);
    CHECK(
        source.group_nchans(psrio::VoltageRead{.frequency_ascending = false}) ==
        std::vector<std::uint64_t>{4, 4});
    CHECK(source.nsamples() == kNsamps);
    auto ranged = cfg;
    ranged.baseband.freq_range =
        frost::prepare::rfi::FrequencyRange{399.0, 405.0};
    const auto upper =
        frost::pipeline::open_baseband_input(ranged.input, ranged.baseband);
    CHECK(upper.nchan() == 5); // 403.5 down to 399.5 MHz

    const auto out = dir / "cli";
    const std::string command =
        std::string(FROST_APP_PATH) + " baseband --file " + files[1].string() +
        " " + files[0].string() +
        " --sideband lower --tsamp 32 --dm-min 30 --dm-max 70 "
        "--boxcar-max 32 --detect-thresh 8 --provenance --output-dir " +
        out.string() + " > " + (dir / "log.txt").string() + " 2>&1";
    REQUIRE(std::system(command.c_str()) == 0);
    const auto rows = read_cand(out / "candidates.cand");
    for (const auto t : bottoms) {
        const auto* hit = brightest_near(rows, t, 8.0 * 32.0E-6);
        INFO("pulse reaching the band bottom at " << t << " s");
        REQUIRE(hit != nullptr);
        CHECK(std::abs(hit->dm - kDm) < 0.3);
    }
    const auto run = toml::parse_file((out / "run.toml").string());
    CHECK(run["status"].value_or(std::string{}) == "complete");
    CHECK(run["input"]["mode"].value_or(std::string{}) == "baseband");
    CHECK(run["input"]["n_p"].value_or(std::int64_t{0}) == 32);
    CHECK(run["input"]["nsub"].value_or(std::int64_t{0}) == 8);
    CHECK(run["input"]["sideband"].value_or(std::string{}) == "lower");
    CHECK(run["config_effective"]["baseband"]["tsamp"].value_or(0.0) == 32.0);
}
