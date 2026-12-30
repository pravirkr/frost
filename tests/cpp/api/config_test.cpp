#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <frost/common/config.hpp>

#include "support/temp_dir.hpp"

using frost::SizeType;
using frost::config::PipelineConfig;

namespace {

constexpr auto load_toml = &PipelineConfig::from_toml_string;

const char* kToml = R"(
nsamps_gulp = 4096
verbosity = 2
async_io = false

[input]
files = ["foo.fil"]
dada_key = "0xdada"
beam = 2

[device]
device = "cpu"
nthreads = 3
memory_limit_mib = 512

[rfi]
baseline_length = 0.5
zap_chans = [[0, 3], [100, 120]]
zap_freqs = [[1420.0, 1421.5]]
fill = "noise"
seed = 42
zero_dm = "zdot"
mask_grow = 2

[rfi.narrow]
enabled = true
threshold = 4.5

[rfi.broad]
enabled = false
threshold = 6.0
boxcar_max = 4

[rfi.dropout]
enabled = true
min_std_fraction = 0.2

[rfi.moments]
enabled = true
threshold = 3.0
kurtosis_max = 2.5

[rfi.iqrm]
enabled = true
threshold = 2.5

[rfi.kadane_channel]
enabled = true
threshold = 8.0
min_duration = 0.1

[rfi.kadane_spectrum]
enabled = true
threshold = 6.5
min_bandwidth = 5.0
whole_band_fraction = 0.9

[dedisp]
dm_min = 1.0
dm_max = 500.0
dm_pulse_width = 50.0

[search]
boxcar_max = 64
peak_mode = "across_widths"
max_candidates = 2048
max_cands_per_dm = 64
detect_thresh = 7.5
cand_sep_time = 4
cand_sep_filter = 2
cand_sep_dm = 100
cluster_mode = "off"
subband_levels = 2

[output]
output_dir = "/tmp/frost_out"
beam = 5
per_gulp_files = true
cand_format = "extended"
)";

} // namespace

TEST_CASE("PipelineConfig::from_toml reads a file", "[config]") {
    const auto path = frost::test::unique_temp_dir("config") / "c.toml";
    CHECK_THROWS_AS(PipelineConfig::from_toml(path.string()),
                    std::runtime_error);
    std::ofstream(path) << kToml;
    CHECK(PipelineConfig::from_toml(path.string()) == load_toml(kToml));
}

TEST_CASE("PipelineConfig::from_toml loads every field", "[config]") {
    const auto cfg = load_toml(kToml);

    CHECK(cfg.nsamps_gulp == 4096);
    CHECK(cfg.baseline_length == 0.5F);
    CHECK(cfg.dedisp.nthreads == 3);
    CHECK(cfg.memory_limit_mib == 512);

    CHECK(cfg.input.files == std::vector<std::string>{"foo.fil"});
    CHECK(cfg.input.dada_key == "0xdada");
    CHECK(cfg.input.beam == 2);

    using frost::prepare::rfi::FillMode;
    using frost::prepare::rfi::ZeroDMMode;
    const auto& rfi = cfg.rfi;
    CHECK(rfi.narrow.enabled);
    CHECK(rfi.narrow.threshold == 4.5F);
    CHECK_FALSE(rfi.broad.enabled);
    CHECK(rfi.broad.threshold == 6.0F);
    CHECK(rfi.broad.boxcar_max == 4);
    REQUIRE(rfi.zap_freqs.size() == 1);
    CHECK(rfi.zap_freqs[0].lo == 1420.0);
    CHECK(rfi.zap_freqs[0].hi == 1421.5);
    CHECK(rfi.fill == FillMode::kNoise);
    CHECK(rfi.seed == 42);
    CHECK(rfi.zero_dm == ZeroDMMode::kZdot);
    CHECK(rfi.mask_grow == 2);
    CHECK(rfi.dropout.enabled);
    CHECK(rfi.dropout.min_std_fraction == 0.2F);
    CHECK(rfi.moments.enabled);
    CHECK(rfi.moments.threshold == 3.0F);
    CHECK(rfi.moments.kurtosis_max == 2.5F);
    CHECK(rfi.iqrm.enabled);
    CHECK(rfi.iqrm.threshold == 2.5F);
    CHECK(rfi.kadane_channel.enabled);
    CHECK(rfi.kadane_channel.threshold == 8.0F);
    CHECK(rfi.kadane_channel.min_duration == 0.1F);
    CHECK(rfi.kadane_spectrum.enabled);
    CHECK(rfi.kadane_spectrum.threshold == 6.5F);
    CHECK(rfi.kadane_spectrum.min_bandwidth == 5.0F);
    CHECK(rfi.kadane_spectrum.whole_band_fraction == 0.9F);

    CHECK(cfg.dedisp.dm_min == 1.0F);
    CHECK(cfg.dedisp.dm_max == 500.0F);
    CHECK(cfg.dedisp.dm_pulse_width == 50.0F);

    CHECK(cfg.search.boxcar_max == 64);
    CHECK(cfg.search.detect_thresh == 7.5F);
    CHECK(cfg.search.cand_sep_time == 4);
    CHECK(cfg.search.cand_sep_filter == 2);
    CHECK(cfg.search.cand_sep_dm == 100);
    CHECK(cfg.search.cluster_mode == frost::search::ClusterMode::kOff);
    CHECK(cfg.search.subband_levels == 2);

    CHECK(cfg.output.output_dir == "/tmp/frost_out");

    CHECK(cfg.verbosity == 2);
    CHECK_FALSE(cfg.async_io);
    REQUIRE(cfg.rfi.zap_chans.size() == 2);
    CHECK(cfg.rfi.zap_chans[0].start == 0);
    CHECK(cfg.rfi.zap_chans[0].end == 3);
    CHECK(cfg.rfi.zap_chans[1].start == 100);
    CHECK(cfg.rfi.zap_chans[1].end == 120);
    CHECK(cfg.dedisp.device == dmt::Backend::kCPU);
    CHECK(cfg.output.beam == 5);
    CHECK(cfg.output.per_gulp_files);
    CHECK(cfg.output.cand_format == frost::config::CandFormat::kExtended);
}

TEST_CASE("PipelineConfig::from_toml keeps struct defaults for omitted "
          "fields",
          "[config]") {
    const PipelineConfig defaults; // struct defaults, for comparison
    const auto cfg = load_toml("[input]\nfiles = [\"bar.fil\"]\n");

    CHECK(cfg.input.files == std::vector<std::string>{"bar.fil"});
    CHECK(cfg.input.dada_key.empty());
    CHECK(cfg.input.beam == 0);
    CHECK(cfg.async_io);
    CHECK(cfg.nsamps_gulp == defaults.nsamps_gulp);
    CHECK(cfg.rfi.narrow.threshold == defaults.rfi.narrow.threshold);
    CHECK(cfg.rfi.fill == defaults.rfi.fill);
    CHECK(cfg.search.boxcar_max == defaults.search.boxcar_max);
}

TEST_CASE("PipelineConfig defaults are the documented search defaults",
          "[config]") {
    const PipelineConfig cfg;
    CHECK(cfg.nsamps_gulp == 262144);
    CHECK(cfg.baseline_length == 2.0F);
    CHECK(cfg.rfi.narrow.enabled);
    CHECK(cfg.rfi.broad.enabled);
    CHECK(cfg.rfi.narrow.threshold == 5.0F);
    CHECK(cfg.rfi.broad.threshold == 5.0F);
    CHECK(cfg.rfi.broad.boxcar_max == 1);
    CHECK(cfg.rfi.fill == frost::prepare::rfi::FillMode::kNeighbour);
    CHECK(cfg.rfi.zero_dm == frost::prepare::rfi::ZeroDMMode::kOff);
    CHECK_FALSE(cfg.rfi.moments.enabled);
    CHECK_FALSE(cfg.rfi.iqrm.enabled);
    CHECK(cfg.dedisp.dm_min == 0.0F);
    CHECK(cfg.dedisp.dm_max == 1000.0F);
    CHECK(cfg.dedisp.dm_pulse_width == 40.0F);
    CHECK(cfg.search.boxcar_max == 4096);
    CHECK(cfg.search.wtsp == 2.0F);
    CHECK(cfg.search.detect_thresh == 6.0F);
    CHECK(cfg.search.cand_sep_time == 3);
    CHECK(cfg.search.cand_sep_filter == 6);
    CHECK(cfg.search.cand_sep_dm == 200);
    CHECK(cfg.search.cand_sep_dm_smear == 8.0F);
    CHECK(cfg.search.cluster_mode == frost::search::ClusterMode::kChain);
    CHECK(cfg.search.subband_levels == 0);
    CHECK(cfg.dedisp.device == dmt::Backend::kCPU);
    CHECK(cfg.dedisp.nthreads == 1);
    CHECK(cfg.dedisp.device_id == 0);
    CHECK(cfg.input.dada_key.empty());
    CHECK(cfg.async_io);
}

TEST_CASE("parse_dada_key accepts hex keys", "[config]") {
    using frost::config::parse_dada_key;
    CHECK(parse_dada_key("dada") == 0xdadaU);
    CHECK(parse_dada_key("0xDADA") == 0xdadaU);
    CHECK(parse_dada_key("0") == 0U);
    CHECK_THROWS_AS(parse_dada_key("zz"), std::invalid_argument);
    CHECK_THROWS_AS(parse_dada_key(""), std::invalid_argument);
}

TEST_CASE("PipelineConfig::from_toml parses the FDMT device", "[config]") {
    const auto cfg = load_toml("[device]\ndevice = \"cuda\"\n");
    CHECK(cfg.dedisp.device == dmt::Backend::kCUDA);
    CHECK(cfg.dedisp.device_id == 0);

    const auto hip = load_toml("[device]\ndevice = \"hip\"\ndevice_id = 3\n");
    CHECK(hip.dedisp.device == dmt::Backend::kHIP);
    CHECK(hip.dedisp.device_id == 3);

    const auto cpu =
        load_toml("[device]\ndevice = \"cpu\"\nnthreads = 4\ndevice_id = 0\n");
    CHECK(cpu.dedisp.device == dmt::Backend::kCPU);
    CHECK(cpu.dedisp.nthreads == 4);
    CHECK(cpu.dedisp.device_id == 0);

    CHECK_THROWS_AS(load_toml("[device]\ndevice = \"gpu\"\n"),
                    std::invalid_argument);
    CHECK_THROWS_AS(load_toml("[device]\ndevice_id = -1\n"),
                    std::invalid_argument);
}

TEST_CASE("RFI enum names round-trip", "[config]") {
    using frost::prepare::rfi::FillMode;
    using frost::prepare::rfi::ZeroDMMode;
    for (const auto m :
         {FillMode::kNeighbour, FillMode::kMean, FillMode::kNoise}) {
        CHECK(frost::config::fill_mode_from_string(
                  frost::config::to_string(m)) == m);
    }
    for (const auto m : {ZeroDMMode::kOff, ZeroDMMode::kSubtract,
                         ZeroDMMode::kZdot, ZeroDMMode::kPoly}) {
        CHECK(frost::config::zero_dm_from_string(frost::config::to_string(m)) ==
              m);
    }
}

TEST_CASE("search peak modes and capacities are validated", "[config]") {
    using frost::config::peak_mode_from_string;
    CHECK(peak_mode_from_string("per_width") ==
          dmt::PeakFindingMode::kContiguousPeakPerWidth);
    CHECK(peak_mode_from_string("across_widths") ==
          dmt::PeakFindingMode::kContiguousPeakAcrossWidths);
    CHECK(peak_mode_from_string("all") ==
          dmt::PeakFindingMode::kAllAboveThreshold);
    CHECK_THROWS_AS(peak_mode_from_string("invalid"), std::invalid_argument);
    PipelineConfig cfg;
    cfg.search.boxcar_max = 4097;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg.search.boxcar_max = 4096;
    CHECK_NOTHROW(cfg.validate());
    cfg.search.max_candidates = 0;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg.search.max_candidates   = 1;
    cfg.search.max_cands_per_dm = 0;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
}

TEST_CASE("settings at the limits of their types are validated", "[config]") {
    using Change = void (*)(PipelineConfig&);
    for (const auto change :
         {Change{[](auto& c) { c.search.waterfall_nbits = 16; }},
          Change{[](auto& c) { c.memory_limit_mib = SizeType{1} << 44U; }},
          Change{[](auto& c) {
              // Bits, not a constant: the build uses fast-math.
              const std::uint32_t inf = 0x7F800000U;
              float dm                = 0.0F;
              std::memcpy(&dm, &inf, sizeof(dm));
              c.dedisp.coherent_dm = dm;
          }},
          Change{[](auto& c) { c.nsamps_gulp = PipelineConfig::kMaxGulp + 1; }},
          Change{[](auto& c) { c.input.files = {"a.fil", ""}; }}}) {
        PipelineConfig cfg;
        CHECK_NOTHROW(cfg.validate());
        change(cfg);
        CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    }
    PipelineConfig cfg;
    cfg.search.cand_sep_dm = std::numeric_limits<SizeType>::max();
    CHECK_THROWS_AS(cfg.to_toml_string(), std::invalid_argument);
}

TEST_CASE("configuration round trips defaults and every non-default field",
          "[config]") {
    PipelineConfig cfg;
    CHECK(load_toml(cfg.to_toml_string()) == cfg);
    cfg.nsamps_gulp                 = 8192;
    cfg.memory_limit_mib            = 4096;
    cfg.baseline_length             = 0.7F;
    cfg.verbosity                   = 2;
    cfg.async_io                    = false;
    cfg.input.files                 = {"a path/quoted\"file\n.fil", "b.fil"};
    cfg.input.dada_key              = "0xdada";
    cfg.input.beam                  = 2;
    cfg.dedisp.dm_min               = 2.0F;
    cfg.dedisp.dm_max               = 202.0F;
    cfg.dedisp.dm_pulse_width       = 70.0F;
    cfg.dedisp.dm_max_snr_loss      = 0.07F;
    cfg.dedisp.coherent_dm          = 413.5F;
    cfg.dedisp.subband_max_snr_loss = 0.15F;
    cfg.dedisp.device               = dmt::Backend::kHIP;
    cfg.dedisp.nthreads             = 4;
    cfg.dedisp.device_id            = 3;
    cfg.search.boxcar_max           = 32;
    cfg.search.wtsp                 = 1.5F;
    cfg.search.use_trapezoid        = true;
    cfg.search.peak_mode            = dmt::PeakFindingMode::kAllAboveThreshold;
    cfg.search.max_candidates       = 1234;
    cfg.search.max_cands_per_dm     = 45;
    cfg.search.max_pending_candidates = 5678;
    cfg.search.detect_thresh          = 8.5F;
    cfg.search.cand_sep_time          = 5;
    cfg.search.cand_sep_filter        = 4;
    cfg.search.cand_sep_dm            = 7;
    cfg.search.cand_sep_dm_smear      = 9.5F;
    cfg.search.cluster_mode           = frost::search::ClusterMode::kSeeded;
    cfg.search.subband_levels         = 2;
    cfg.search.waterfall_nbits        = 8;
    cfg.output.output_dir             = "results/µs";
    cfg.output.beam                   = 5;
    cfg.output.per_gulp_files         = true;
    cfg.output.provenance             = true;
    cfg.output.cand_format            = frost::config::CandFormat::kExtended;
    cfg.baseband.sideband             = frost::config::Sideband::kLower;
    cfg.baseband.freq_range = frost::prepare::rfi::FrequencyRange{660.0, 942.5};
    cfg.baseband.tsamp      = 5.46F;
    auto& cut               = cfg.cutout;
    cut.enabled             = true;
    cut.output_dir          = "cut outs";
    cut.layout              = frost::config::CutoutLayout::kPerCandidate;
    cut.dtype               = frost::config::CutoutDtype::kFloat16;
    cut.dmt_span            = frost::config::DmtSpan::kFetch;
    cut.subband_mode        = frost::config::CutoutSubbandMode::kFull;
    cut.dmt_exact           = true;
    cut.ntime               = 128;
    cut.nfreq               = 64;
    cut.ndm                 = 32;
    cut.shard_size          = 320;
    cut.snr_min             = 8.25F;
    cut.dm_min              = 1.5;
    cut.dm_max              = 99.5;
    cut.width_max           = 12.5;
    cut.members_min         = 5;
    cut.max_per_gulp        = 17;
    cut.ring_mib            = 2048;
    auto& r                 = cfg.rfi;
    r.zap_chans             = {{1, 3}, {11, 15}};
    r.zap_freqs             = {{1400.0, 1401.25}};
    r.fill                  = frost::prepare::rfi::FillMode::kNoise;
    r.zero_dm               = frost::prepare::rfi::ZeroDMMode::kPoly;
    r.zero_dm_degree        = 12;
    r.seed                  = std::numeric_limits<uint64_t>::max();
    r.mask_grow             = 3;
    r.narrow                = {false, 3.3F};
    r.broad                 = {false, 4.4F, 8};
    r.dropout               = {true, 0.2F};
    r.moments               = {true, 5.1F, 6.2F};
    r.iqrm                  = {true, 2.1F};
    r.kadane_channel        = {true, 9.0F, 0.13F};
    r.kadane_spectrum       = {true, 8.0F, 20.0F, 0.6F};
    const auto text         = cfg.to_toml_string();
    const auto loaded       = load_toml(text);
    CHECK(loaded == cfg);
    CHECK(loaded.to_toml_string() == text);
    cfg.dedisp.coherent_dm.reset();
    CHECK(load_toml(cfg.to_toml_string()) == cfg);
}

TEST_CASE("config string loading preserves strict key and type checks",
          "[config]") {
    CHECK_THROWS_AS(load_toml("typo = 1"), std::invalid_argument);
    CHECK_THROWS_AS(load_toml("nsamps_gulp = -1"), std::invalid_argument);
    CHECK_THROWS_AS(load_toml("[dedisp]\ncoherent_dm = \"header\""),
                    std::invalid_argument);
    CHECK_THROWS_AS(load_toml("[dedisp]\ncoherent_dm = true"),
                    std::invalid_argument);
    CHECK(load_toml("[dedisp]\ncoherent_dm = 12").dedisp.coherent_dm == 12.0F);
    CHECK_FALSE(load_toml("[dedisp]\ncoherent_dm = \"auto\"")
                    .dedisp.coherent_dm.has_value());
    CHECK_THROWS_AS(load_toml("[device]\nnthreads = 0"), std::invalid_argument);
    CHECK_THROWS_AS(load_toml("[device]\nnthreads = -1"),
                    std::invalid_argument);
    // At most 1024 detections are kept per plane and DM trial.
    for (const char* bad :
         {"[search]\nmax_cands_per_dm = 4096",
          "[dedisp]\ndm_max_snr_loss = 1.0", "[dedisp]\ndm_max_snr_loss = -0.1",
          "[dedisp]\nsubband_max_snr_loss = 1.5"}) {
        CHECK_THROWS_AS(load_toml(bad).validate(), std::invalid_argument);
    }
}

TEST_CASE("malformed configuration values are rejected", "[config][robust]") {
    for (const char* bad :
         {"[input]\ndada_key = \"zz\"", "[search]\nsubband_levels = 17",
          "[rfi]\nzap_chans = [[5]]", "[rfi]\nzap_chans = [[9, 3]]",
          "[rfi]\nzap_freqs = [[1400.0]]",
          "[rfi]\nzap_freqs = [[1401.0, 1400.0]]", "[rfi]\nfill = \"zero\"",
          "[rfi]\nzero_dm = \"yes\"", "[output]\ncand_format = \"csv\""}) {
        INFO(bad);
        CHECK_THROWS_AS(load_toml(bad), std::invalid_argument);
    }
}

TEST_CASE("config values must have their key's TOML type", "[config][robust]") {
    for (const char* bad :
         {"async_io = 1", "nsamps_gulp = true", "nsamps_gulp = 4096.0",
          "verbosity = true", "verbosity = 1.0", "verbosity = 4294967296",
          "[search]\nboxcar_max = 64.0", "[search]\ncluster = 0",
          "[dedisp]\ndm_max = true", "[rfi]\nzap_chans = [[false, true]]",
          "[rfi]\nzap_chans = [[0.0, 3.0]]"}) {
        INFO(bad);
        CHECK_THROWS_AS(load_toml(bad), std::invalid_argument);
    }
    // A whole number is a valid float.
    CHECK(load_toml("[dedisp]\ndm_max = 500").dedisp.dm_max == 500.0F);
}

TEST_CASE("from_toml rejects unknown keys, naming the dotted path",
          "[config][robust]") {
    CHECK_THROWS_WITH(load_toml("nsamps_guls = 4096\n"),
                      Catch::Matchers::ContainsSubstring("nsamps_guls"));
    CHECK_THROWS_WITH(load_toml("[search]\nboxcar_mx = 64\n"),
                      Catch::Matchers::ContainsSubstring("search.boxcar_mx"));
    CHECK_THROWS_WITH(load_toml("[rfi.broad]\nthreshld = 3.0\n"),
                      Catch::Matchers::ContainsSubstring("threshld"));
    CHECK_THROWS_AS(load_toml("[bogus]\nx = 1\n"), std::exception);
}

TEST_CASE("PipelineConfig::validate rejects degenerate settings",
          "[config][robust]") {
    const auto good = [] {
        PipelineConfig cfg;
        cfg.nsamps_gulp = 1 << 16;
        return cfg;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    auto cfg                   = good();
    cfg.dedisp.dm_max_snr_loss = 0.0F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg                        = good();
    cfg.dedisp.dm_max_snr_loss = 1.0F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg               = good();
    cfg.dedisp.dm_max = inf;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg               = good();
    cfg.dedisp.dm_min = nan;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg               = good();
    cfg.dedisp.dm_min = 10.0F;
    cfg.dedisp.dm_max = 5.0F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg                   = good();
    cfg.search.boxcar_max = 0;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg                   = good();
    cfg.search.boxcar_max = cfg.nsamps_gulp;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg             = good();
    cfg.search.wtsp = 0.5F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg                 = good();
    cfg.baseline_length = 0.0F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg             = good();
    cfg.nsamps_gulp = 0;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg                      = good();
    cfg.search.detect_thresh = -1.0F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    cfg                          = good();
    cfg.search.cand_sep_dm_smear = -1.0F;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg.search.cand_sep_dm_smear = nan;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg.search.cand_sep_dm_smear = 0.0F; // trial count only is allowed
    CHECK_NOTHROW(cfg.validate());

    cfg                  = good();
    cfg.cutout.width_max = -1.0;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg.cutout.width_max = nan;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg.cutout.width_max = 0.0; // no limit
    CHECK_NOTHROW(cfg.validate());
}

TEST_CASE("cluster_mode loads from TOML", "[config][robust]") {
    using frost::search::ClusterMode;
    CHECK(load_toml("").search.cluster_mode == ClusterMode::kChain);
    for (const auto& [name, mode] :
         {std::pair{"off", ClusterMode::kOff},
          std::pair{"chain", ClusterMode::kChain},
          std::pair{"seeded", ClusterMode::kSeeded}}) {
        auto cfg = load_toml(std::string("[search]\ncluster_mode = \"") + name +
                             "\"\n");
        CHECK(cfg.search.cluster_mode == mode);
        cfg.search.subband_levels = 1;
        CHECK_NOTHROW(cfg.validate());
    }
    CHECK_THROWS(load_toml("[search]\ncluster_mode = \"sweep\"\n"));
}
