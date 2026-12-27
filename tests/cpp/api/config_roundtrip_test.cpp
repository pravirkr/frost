#include <cstdint>
#include <limits>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>

#include <frost/common/config.hpp>

TEST_CASE("configuration round trips defaults and every non-default field",
          "[config]") {
    using frost::config::PipelineConfig;
    PipelineConfig cfg;
    CHECK(PipelineConfig::from_toml_string(cfg.to_toml_string()) == cfg);
    cfg.nsamps_gulp                 = 8192;
    cfg.memory_limit_mib            = 4096;
    cfg.baseline_length             = 0.7F;
    cfg.verbosity                   = 2;
    cfg.async_io                    = false;
    cfg.profile                     = true;
    cfg.input.files                 = {"a path/quoted\"file\n.fil", "b.fil"};
    cfg.input.dada_key              = "0xdada";
    cfg.input.fswap                 = true;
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
    cfg.search.overflow_policy      = dmt::OverflowPolicy::kKeepBrightest;
    cfg.search.max_pending_candidates = 5678;
    cfg.search.detect_thresh          = 8.5F;
    cfg.search.cand_sep_time          = 5;
    cfg.search.cand_sep_filter        = 6;
    cfg.search.cand_sep_dm            = 7;
    cfg.search.cand_sep_dm_smear      = 9.5F;
    cfg.search.max_giant_rate         = 13.0F;
    cfg.search.cluster                = false;
    cfg.search.cluster_mode           = frost::search::ClusterMode::kSeeded;
    cfg.search.subband_levels         = 2;
    cfg.search.subband_dedup   = frost::search::SubbandDedupMode::kSeeded;
    cfg.search.waterfall_nbits = 8;
    cfg.output.output_dir      = "results/µs";
    cfg.output.beam            = 5;
    cfg.output.per_gulp_files  = true;
    cfg.output.provenance      = true;
    cfg.baseband.sideband      = frost::config::Sideband::kLower;
    cfg.baseband.freq_range = frost::prepare::rfi::FrequencyRange{660.0, 942.5};
    cfg.baseband.tsamp      = 5.46F;
    auto& r                 = cfg.rfi;
    r.zap_chans             = {{1, 3}, {11, 15}};
    r.zap_freqs             = {{1400.0, 1401.25}};
    r.fill                  = frost::prepare::rfi::FillMode::kNoise;
    r.zero_dm               = frost::prepare::rfi::ZeroDMMode::kPoly;
    r.zero_dm_degree        = 12;
    r.seed                  = std::numeric_limits<uint64_t>::max();
    r.mask_grow             = 3;
    r.equalize              = true;
    r.narrow                = {false, 3.3F};
    r.broad                 = {false, 4.4F, 8};
    r.dropout               = {true, 0.2F};
    r.moments         = {true, 5.1F, false, false, false, false, false, 6.2F};
    r.iqrm            = {true, 2.1F, 7};
    r.kadane_channel  = {true, 9.0F, 0.13F};
    r.kadane_spectrum = {true, 8.0F, 20.0F, 0.6F};
    const auto text   = cfg.to_toml_string();
    const auto loaded = PipelineConfig::from_toml_string(text);
    CHECK(loaded == cfg);
    CHECK(loaded.to_toml_string() == text);
    cfg.dedisp.coherent_dm.reset();
    CHECK(PipelineConfig::from_toml_string(cfg.to_toml_string()) == cfg);
}

TEST_CASE("config string loading preserves strict key and type checks",
          "[config]") {
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string("typo = 1"),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        frost::config::PipelineConfig::from_toml_string("nsamps_gulp = -1"),
        std::invalid_argument);
    // Removed before 0.2: PSRFITS is always decoded to float32.
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[input]\npsrfits_nbits = 8"),
                    std::invalid_argument);
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[input]\npsrfits_rescale_clip = 6.0"),
                    std::invalid_argument);
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[dedisp]\ncoherent_dm = \"header\""),
                    std::invalid_argument);
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[dedisp]\ncoherent_dm = true"),
                    std::invalid_argument);
    CHECK(frost::config::PipelineConfig::from_toml_string(
              "[dedisp]\ncoherent_dm = 12")
              .dedisp.coherent_dm == 12.0F);
    CHECK_FALSE(frost::config::PipelineConfig::from_toml_string(
                    "[dedisp]\ncoherent_dm = \"auto\"")
                    .dedisp.coherent_dm.has_value());
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[search]\noverflow_policy = \"newest\""),
                    std::invalid_argument);
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[dedisp]\nnthreads = 0"),
                    std::invalid_argument);
    CHECK_THROWS_AS(frost::config::PipelineConfig::from_toml_string(
                        "[dedisp]\nnthreads = -1"),
                    std::invalid_argument);
    // keep_brightest needs max_cands_per_dm <= 1024.
    for (const char* bad :
         {"[search]\noverflow_policy = \"keep_brightest\"\n"
          "max_cands_per_dm = 4096",
          "[dedisp]\ndm_max_snr_loss = 1.0", "[dedisp]\ndm_max_snr_loss = -0.1",
          "[dedisp]\nsubband_max_snr_loss = 1.5"}) {
        CHECK_THROWS_AS(
            frost::config::PipelineConfig::from_toml_string(bad).validate(),
            std::invalid_argument);
    }
}

TEST_CASE("config values must have their key's TOML type", "[config][robust]") {
    using frost::config::PipelineConfig;
    for (const char* bad :
         {"async_io = 1", "nsamps_gulp = true", "nsamps_gulp = 4096.0",
          "verbosity = true", "verbosity = 1.0", "verbosity = 4294967296",
          "[search]\nboxcar_max = 64.0", "[search]\ncluster = 0",
          "[dedisp]\ndm_max = true", "[rfi]\nzap_chans = [[false, true]]",
          "[rfi]\nzap_chans = [[0.0, 3.0]]"}) {
        INFO(bad);
        CHECK_THROWS_AS(PipelineConfig::from_toml_string(bad),
                        std::invalid_argument);
    }
    // A whole number is a valid float.
    CHECK(PipelineConfig::from_toml_string("[dedisp]\ndm_max = 500")
              .dedisp.dm_max == 500.0F);
}
