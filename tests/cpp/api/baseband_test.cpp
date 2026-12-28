#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/common/backend.hpp>
#include <dmt/common/baseband.hpp>
#include <dmt/common/types.hpp>
#include <dmt/utils/simulate.hpp>
#include <fmt/format.h>
#include <psrio/baseband.hpp>
#include <spdlog/spdlog.h>
#include <toml++/toml.h>

#include <frost/common/config.hpp>
#include <frost/pipeline/baseband.hpp>
#include <frost/pipeline/input.hpp>

#include "support/cand_reader.hpp"
#include "support/temp_dir.hpp"
#include "support/test_helpers.hpp"

namespace {

using frost::SizeType;
using frost::config::PipelineConfig;
using frost::config::Sideband;
using frost::test::CandRow;

// A small coherent setup: 8 subbands of 1 MHz at 400 MHz, 1 us sampling.
constexpr float kFCenter   = 400.0F;
constexpr float kBwSub     = 1.0F;
constexpr SizeType kNsub   = 8;
constexpr SizeType kNsamps = SizeType{1} << 20U; // 1.05 s
// A stream long enough for the ring to wrap (2.1 s).
constexpr SizeType kLongNsamps = SizeType{1} << 21U;
constexpr double kDm           = 50.0;
constexpr double kFMin =
    static_cast<double>(kFCenter) - (0.5 * kNsub * static_cast<double>(kBwSub));

// Infinite-frequency arrival of a pulse reaching the band bottom at `t`.
double arrival_for_bottom(double t) {
    return t - (dmt::kDispConst * kDm / (kFMin * kFMin));
}

/** One bank of a GUPPI RAW recording: header cards and one data block. */
struct FakeGuppiBank {
    double obsfreq_mhz  = 0.0; // centre of the bank
    double chan_bw_mhz  = 0.0; // negative: channels run down in frequency
    std::uint64_t nchan = 0;
    double tbin_s       = 0.0;
    // FTPRI payload: nchan * nsamps * 2 polarisations * (re, im), 8-bit.
    std::span<const std::uint8_t> payload;
};

std::string guppi_card(std::string_view key, std::string_view value) {
    auto card = fmt::format("{:<8}= {}", key, value);
    if (card.size() > 80)
        throw std::invalid_argument("GUPPI card longer than 80 characters");
    card.resize(80, ' ');
    return card;
}

/** Writes `bank` as a one-block GUPPI RAW file (8-bit, dual polarisation,
 * no DIRECTIO padding) at packet index 0. */
void write_fake_guppi(const std::filesystem::path& path,
                      const FakeGuppiBank& bank) {
    std::string header;
    header += guppi_card("BACKEND", "'GUPPI   '");
    header += guppi_card("TELESCOP", "'GBT     '");
    header += guppi_card("SRC_NAME", "'FAKE    '");
    header += guppi_card("OBSFREQ", fmt::format("{:.10g}", bank.obsfreq_mhz));
    header += guppi_card("CHAN_BW", fmt::format("{:.10g}", bank.chan_bw_mhz));
    header += guppi_card(
        "OBSBW", fmt::format("{:.10g}", bank.chan_bw_mhz *
                                            static_cast<double>(bank.nchan)));
    header += guppi_card("OBSNCHAN", fmt::format("{}", bank.nchan));
    header += guppi_card("NPOL", "4");
    header += guppi_card("NBITS", "8");
    header += guppi_card("TBIN", fmt::format("{:.17g}", bank.tbin_s));
    header += guppi_card("BLOCSIZE", fmt::format("{}", bank.payload.size()));
    header += guppi_card("DIRECTIO", "0");
    header += guppi_card("OVERLAP", "0");
    header += guppi_card("PKTSIZE", "8192");
    header += guppi_card("PKTIDX", "0");
    header += guppi_card("STT_IMJD", "60000");
    header += guppi_card("STT_SMJD", "0");
    header += guppi_card("STT_OFFS", "0");
    header.append("END").append(77, ' ');
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(bank.payload.data()),
              static_cast<std::streamsize>(bank.payload.size()));
    if (!out)
        throw std::runtime_error("cannot write " + path.string());
}

// One psrio stream per bank, recorded the GUPPI way (highest subband first,
// lower sideband, signed 8-bit), joined in frequency like GUPPI banks.
psrio::BasebandSource make_source(const std::vector<dmt::ComplexType>& volts,
                                  const std::vector<SizeType>& banks) {
    const auto nsamps = volts.size() / (2 * kNsub);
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
            volts, kNsub, nsamps, format, 16.0F, first, nchan);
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

std::vector<dmt::ComplexType> simulate(const std::vector<double>& bottoms,
                                       SizeType nsamps = kNsamps) {
    std::vector<dmt::utils::BasebandPulse> pulses;
    for (const auto t : bottoms) {
        pulses.push_back(
            {.dm = kDm, .t_arrival = arrival_for_bottom(t), .fluence = 120.0});
    }
    return dmt::utils::simulate_baseband(kFCenter, kBwSub, kNsub, nsamps,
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
    std::vector<CandRow> rows;
    SizeType blocks   = 0;
    SizeType searched = 0;
    double tsamp      = 0.0;
    SizeType ndm_coh  = 0;
    SizeType rows_all = 0; // DM rows of every coarse trial
    SizeType block    = 0; // raw samples per block
    SizeType stride   = 0;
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
    run.block        = plan.get_block_nsamps();
    run.stride       = plan.get_stride_nsamps();
    for (SizeType row = 0; row < owned.size(); ++row) {
        if (owned[row] != 0)
            run.owned_dms.push_back(plan.get_dm(row / plan.get_ndm_fine(),
                                                row % plan.get_ndm_fine()));
    }
    run.rows = frost::test::read_cand(
        std::filesystem::path(cfg.output.output_dir) / "candidates.cand");
    return run;
}

const CandRow*
brightest_near(const std::vector<CandRow>& rows, double t, double tol) {
    const CandRow* best = nullptr;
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
    auto intensity = cfg;
    using Change   = void (*)(PipelineConfig&);
    const std::vector<std::pair<const char*, Change>> changes{
        {"dada_key", [](auto& c) { c.input.dada_key = "dada"; }},
        {"input beam", [](auto& c) { c.input.beam = 1; }},
        {"dm_pulse_width", [](auto& c) { c.dedisp.dm_pulse_width = 80.0F; }},
        {"dm_max_snr_loss", [](auto& c) { c.dedisp.dm_max_snr_loss = 0.2F; }},
        {"coherent_dm", [](auto& c) { c.dedisp.coherent_dm = 12.5F; }},
        {"subband_max_snr_loss",
         [](auto& c) { c.dedisp.subband_max_snr_loss = 0.1F; }},
        {"trapezoid", [](auto& c) { c.search.use_trapezoid = true; }},
        {"subband_levels", [](auto& c) { c.search.subband_levels = 1; }},
        {"waterfall_nbits", [](auto& c) { c.search.waterfall_nbits = 8; }},
        {"per_gulp_files", [](auto& c) { c.output.per_gulp_files = true; }},
        {"nsamps_gulp", [](auto& c) { c.nsamps_gulp = 8192; }},
        {"output beam", [](auto& c) { c.output.beam = 2; }},
        {"zap_chans", [](auto& c) { c.rfi.zap_chans = {{0, 3}}; }},
        // RFI settings the zero-DM view would ignore.
        {"fill",
         [](auto& c) { c.rfi.fill = frost::prepare::rfi::FillMode::kNoise; }},
        {"zero_dm",
         [](auto& c) {
             c.rfi.zero_dm = frost::prepare::rfi::ZeroDMMode::kPoly;
         }},
        {"zero_dm_degree", [](auto& c) { c.rfi.zero_dm_degree = 3; }},
        {"kadane_channel",
         [](auto& c) { c.rfi.kadane_channel.enabled = true; }}};
    for (const auto& [name, change] : changes) {
        INFO(name);
        intensity = cfg;
        change(intensity);
        CHECK_THROWS_WITH(intensity.validate_baseband(),
                          Catch::Matchers::ContainsSubstring(name));
    }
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
    // One pulse mid-stream and one in the last, short block, in a stream
    // long enough for the ring to wrap.
    const std::vector<double> bottoms{0.45, 2.04};
    const auto volts = simulate(bottoms, kLongNsamps);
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
        CHECK(hit->best_width <= 4);
        // The time column is the window's trailing end at the band bottom;
        // the arrival falls inside a sample, so the end may be the sample
        // before it.
        CHECK(hit->time >= t - run.tsamp);
        CHECK(hit->time - t <=
              static_cast<double>(hit->best_width + 1) * run.tsamp);
    }
    // Nothing else crosses 8 sigma in Gaussian noise.
    for (const auto& r : run.rows) {
        const bool near_pulse =
            std::any_of(bottoms.begin(), bottoms.end(),
                        [&](double t) { return std::abs(r.time - t) <= 0.05; });
        CHECK(near_pulse);
    }

    // Async prefetch matches synchronous reads row for row.
    auto sync_source  = make_source(volts, {4, 4});
    auto sync_cfg     = base_config(frost::test::unique_temp_dir("bb_sync"));
    sync_cfg.async_io = false;
    const auto sync   = search(sync_cfg, sync_source);
    REQUIRE(sync.rows.size() == run.rows.size());
    for (std::size_t i = 0; i < run.rows.size(); ++i) {
        CHECK(sync.rows[i].samp_idx == run.rows[i].samp_idx);
        CHECK(sync.rows[i].dm_idx == run.rows[i].dm_idx);
        CHECK(sync.rows[i].best_width == run.rows[i].best_width);
        CHECK(sync.rows[i].snr == run.rows[i].snr);
    }
}

TEST_CASE("baseband rows never repeat a DM that two coherent trials compute",
          "[baseband]") {
    const auto volts = simulate({0.45});
    const auto out   = frost::test::unique_temp_dir("baseband_seams");
    auto source      = make_source(volts, {8});
    auto cfg         = base_config(out);
    cfg.search.cluster_mode =
        frost::search::ClusterMode::kOff; // every detection is written
    const auto run = search(cfg, source);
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
            std::tuple{r.samp_idx, r.best_width,
                       static_cast<std::int64_t>(std::llround(r.dm * 1.0E6))};
        CHECK(seen.insert(key).second);
    }
}

TEST_CASE("baseband RFI excision replaces a broad-band burst with noise",
          "[baseband][rfi]") {
    const std::vector<double> bottoms{0.45, 0.99};
    auto volts = simulate(bottoms);
    // A 1 ms zero-DM burst at 0.7 s: every subband and polarisation at four
    // times the noise amplitude.
    constexpr SizeType kBurst = 700000;
    constexpr SizeType kLen   = 1000;
    for (SizeType pol = 0; pol < 2; ++pol) {
        for (SizeType sub = 0; sub < kNsub; ++sub) {
            auto* row = volts.data() + (((pol * kNsub) + sub) * kNsamps);
            for (SizeType i = kBurst; i < kBurst + kLen; ++i)
                row[i] *= 4.0F;
        }
    }
    const auto root       = frost::test::unique_temp_dir("baseband_rfi_burst");
    const auto near_burst = [](const Run& run) {
        SizeType n = 0;
        for (const auto& r : run.rows) {
            if (r.time > 0.65 && r.time < 0.8)
                ++n;
        }
        return n;
    };
    auto off_source           = make_source(volts, {4, 4});
    auto off_cfg              = base_config(root / "off");
    off_cfg.rfi.broad.enabled = false;
    const auto off            = search(off_cfg, off_source);
    REQUIRE(near_burst(off) > 0); // the burst is found without excision

    auto on_source = make_source(volts, {4, 4});
    const auto on  = search(base_config(root / "on"), on_source);
    CHECK(near_burst(on) == 0);
    // The pulses either side keep their signal.
    for (const auto t : bottoms) {
        const auto* hit = brightest_near(on.rows, t, 0.01);
        REQUIRE(hit != nullptr);
        CHECK(hit->snr > 15.0F);
        CHECK(std::abs(hit->dm - kDm) < 0.3);
    }
    // A GPU forms the view on the device and cleans it on the host.
    for (const auto backend : dmt::available_backends()) {
        if (backend == dmt::Backend::kCPU)
            continue;
        auto gpu_source       = make_source(volts, {4, 4});
        auto gpu_cfg          = base_config(root / dmt::to_string(backend));
        gpu_cfg.dedisp.device = backend;
        const auto gpu        = search(gpu_cfg, gpu_source);
        CHECK(near_burst(gpu) == 0);
        CHECK(gpu.rows.size() == on.rows.size());
    }
}

TEST_CASE("baseband channel RFI is masked for the chunk that reads it",
          "[baseband][rfi]") {
    const std::vector<double> bottoms{0.45, 0.99};
    auto volts = simulate(bottoms);
    // 200 ms of narrow-band RFI at 0.7 s: one subband (and both
    // polarisations) at eight times the noise amplitude.
    constexpr SizeType kSub   = 2;
    constexpr SizeType kStart = 700000;
    constexpr SizeType kLen   = 200000;
    for (SizeType pol = 0; pol < 2; ++pol) {
        auto* row = volts.data() + (((pol * kNsub) + kSub) * kNsamps);
        for (SizeType i = kStart; i < kStart + kLen; ++i)
            row[i] *= 8.0F;
    }
    const auto root     = frost::test::unique_temp_dir("baseband_rfi_chan");
    const auto near_rfi = [](const Run& run) {
        SizeType n = 0;
        for (const auto& r : run.rows) {
            if (r.time > 0.6 && r.time < 0.95)
                ++n;
        }
        return n;
    };
    // Time flags off: only the channel mask can remove it.
    const auto config = [&](const std::string& name, bool channels) {
        auto cfg                = base_config(root / name);
        cfg.rfi.broad.enabled   = false;
        cfg.rfi.moments.enabled = channels;
        cfg.rfi.iqrm.enabled    = channels;
        return cfg;
    };
    auto off_source = make_source(volts, {4, 4});
    const auto off  = search(config("off", false), off_source);
    REQUIRE(near_rfi(off) > 0);

    for (const auto backend : dmt::available_backends()) {
        auto source       = make_source(volts, {4, 4});
        auto cfg          = config(std::string(dmt::to_string(backend)), true);
        cfg.dedisp.device = backend;
        const auto on     = search(cfg, source);
        INFO("backend " << dmt::to_string(backend));
        CHECK(near_rfi(on) == 0);
        for (const auto t : bottoms) {
            const auto* hit = brightest_near(on.rows, t, 0.01);
            REQUIRE(hit != nullptr);
            CHECK(hit->snr > 12.0F);
            CHECK(std::abs(hit->dm - kDm) < 0.3);
        }
    }
}

TEST_CASE("baseband RFI view supports odd and wide channelisations",
          "[baseband][rfi]") {
    const auto volts = simulate({0.45});
    for (const float tsamp_us : {15.0F, 256.0F}) {
        auto source = make_source(volts, {4, 4});
        auto cfg =
            base_config(frost::test::unique_temp_dir("bb_rfi_chan_grid"));
        cfg.baseband.tsamp = tsamp_us;
        const auto run     = search(cfg, source);
        const auto* hit    = brightest_near(run.rows, 0.45, 0.01);
        INFO("tsamp " << tsamp_us << " us");
        REQUIRE(hit != nullptr);
        CHECK(std::abs(hit->dm - kDm) < 1.0);
    }
}

TEST_CASE("baseband blocks shorten to fit a small memory budget",
          "[baseband]") {
    // Blocks default to 50% new output and fall back to 25% when the memory
    // budget cannot hold that; a budget too small even for 25% throws a frost
    // error naming --memory-mib.
    const auto volts = simulate({0.45});
    auto full_cfg = base_config(frost::test::unique_temp_dir("bb_full_budget"));
    full_cfg.search.max_candidates = 1024;
    auto full_source               = make_source(volts, {4, 4});
    const auto full                = search(full_cfg, full_source);
    auto source                    = make_source(volts, {4, 4});
    auto cfg = base_config(frost::test::unique_temp_dir("bb_small_budget"));
    cfg.search.max_candidates = 1024;
    cfg.memory_limit_mib      = 160;
    const auto run            = search(cfg, source);
    INFO("default block " << full.block << ", stride " << full.stride
                          << "; small budget block " << run.block << ", stride "
                          << run.stride);
    CHECK(run.block < full.block);
    // A smaller share of each block is new output.
    CHECK(run.stride * full.block < full.stride * run.block);
    const auto* hit = brightest_near(run.rows, 0.45, 8.0 * run.tsamp);
    REQUIRE(hit != nullptr);
    CHECK(hit->snr > 15.0F);
    CHECK(std::abs(hit->dm - kDm) < 0.3);

    auto tiny_source = make_source(volts, {4, 4});
    auto tiny        = base_config(frost::test::unique_temp_dir("bb_tiny"));
    tiny.memory_limit_mib = 1;
    CHECK_THROWS_WITH(
        search(tiny, tiny_source),
        Catch::Matchers::ContainsSubstring("--memory-mib") &&
            !Catch::Matchers::ContainsSubstring("min_useful_fraction"));
}

TEST_CASE("baseband pending overflow names the baseband remedies",
          "[baseband]") {
    const auto volts = simulate({0.45});
    auto source      = make_source(volts, {4, 4});
    auto cfg         = base_config(frost::test::unique_temp_dir("bb_pending"));
    // Noise detections at a low threshold keep clusters open at every
    // block's end.
    cfg.search.detect_thresh          = 4.0F;
    cfg.search.max_pending_candidates = 1;
    CHECK_THROWS_WITH(
        search(cfg, source),
        Catch::Matchers::ContainsSubstring("max_pending_candidates") &&
            Catch::Matchers::ContainsSubstring("--boxcar-max") &&
            !Catch::Matchers::ContainsSubstring("nsamps_gulp"));
}

TEST_CASE("a baseband pipeline applies its verbosity and accounts for RFI",
          "[baseband][profile]") {
    const auto level = spdlog::get_level();
    const auto root  = frost::test::unique_temp_dir("baseband_profile");
    auto source      = make_source(simulate({0.45}), {8});
    auto cfg         = base_config(root);
    cfg.verbosity    = 2;
    frost::pipeline::BasebandPipeline pipeline(cfg, source);
    const auto set = spdlog::get_level();
    spdlog::set_level(level);
    CHECK(set == spdlog::level::debug);
    const auto planned = pipeline.profile().rfi_reserved_bytes;
    while (!pipeline.finished())
        (void)pipeline.execute();
    // The cleaner allocates its workspace on its first block.
    CHECK(pipeline.profile().rfi_reserved_bytes > planned);
    CHECK(pipeline.profile().rfi_apply_s > 0.0);
}

TEST_CASE("a baseband GPU run warns that it ignores nthreads",
          "[baseband][gpu]") {
    const auto gpu      = frost::test::require_gpu_backend();
    const auto root     = frost::test::unique_temp_dir("baseband_threads");
    auto source         = make_source(simulate({0.45}), {8});
    auto cfg            = base_config(root);
    cfg.dedisp.device   = gpu;
    cfg.dedisp.nthreads = 4;
    const frost::test::LogCapture capture;
    const frost::pipeline::BasebandPipeline pipeline(cfg, source);
    CHECK(pipeline.profile().threads == 1);
    CHECK(capture.text().find("ignores nthreads (4)") != std::string::npos);
}

TEST_CASE("baseband search on a GPU matches the CPU",
          "[baseband][gpu][parity]") {
    const auto gpu = frost::test::require_gpu_backend();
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
        CHECK(cpu.rows[i].samp_idx == dev.rows[i].samp_idx);
        CHECK(cpu.rows[i].dm_idx == dev.rows[i].dm_idx);
        CHECK(cpu.rows[i].best_width == dev.rows[i].best_width);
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
        FakeGuppiBank spec;
        spec.obsfreq_mhz = bank == 0 ? 402.0 : 398.0;
        spec.chan_bw_mhz = -1.0;
        spec.nchan       = 4;
        spec.tbin_s      = 1.0E-6;
        spec.payload     = payload;
        files.push_back(dir / fmt::format("bank{}.raw", bank));
        write_fake_guppi(files.back(), spec);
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
    const auto rows = frost::test::read_cand(out / "candidates.cand");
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

    // --boxcar-max and the moments and IQRM channel strategies take the
    // baseband defaults unless the command line or the configuration file
    // sets them.
    const auto effective = [&](const std::string& name,
                               const std::string& extra) {
        const auto o = dir / name;
        const std::string cmd =
            std::string(FROST_APP_PATH) + " " + extra + " baseband --file " +
            files[0].string() + " " + files[1].string() +
            " --sideband lower --tsamp 32 --dm-min 30 --dm-max 70 "
            "--provenance --output-dir " +
            o.string() + " > " + (dir / (name + ".log")).string() + " 2>&1";
        REQUIRE(std::system(cmd.c_str()) == 0);
        return toml::parse_file((o / "run.toml").string());
    };
    const auto defaults = effective("default", "");
    const auto& eff     = *defaults["config_effective"].as_table();
    CHECK(eff["search"]["boxcar_max"].value_or(std::int64_t{0}) ==
          static_cast<std::int64_t>(frost::config::kBasebandBoxcarMax));
    CHECK(eff["rfi"]["moments"]["enabled"].value_or(false));
    CHECK(eff["rfi"]["iqrm"]["enabled"].value_or(false));
    const auto toml_path = dir / "box64.toml";
    std::ofstream(toml_path)
        << "[search]\nboxcar_max = 64\n[rfi.iqrm]\nenabled = false\n";
    const auto set = effective("from_config", "--config " + toml_path.string());
    const auto& eff2 = *set["config_effective"].as_table();
    CHECK(eff2["search"]["boxcar_max"].value_or(std::int64_t{0}) == 64);
    CHECK(eff2["rfi"]["moments"]["enabled"].value_or(false));
    CHECK_FALSE(eff2["rfi"]["iqrm"]["enabled"].value_or(true));

    // CLI RFI flags override the baseband defaults, beside a file's settings.
    const auto cli_rfi_out  = dir / "cli_rfi";
    const auto cli_rfi_toml = dir / "cli_rfi.toml";
    std::ofstream(cli_rfi_toml)
        << "[rfi]\nmask_grow = 2\n[rfi.dropout]\nenabled = true\n"
           "[rfi.kadane_spectrum]\nenabled = true\n";
    const std::string cli_rfi_cmd =
        std::string(FROST_APP_PATH) + " baseband --config " +
        cli_rfi_toml.string() + " --file " + files[0].string() + " " +
        files[1].string() +
        " --sideband lower --tsamp 32 --dm-min 30 --dm-max 70 "
        "--no-rfi-moments --no-rfi-iqrm --no-rfi-broad --rfi-thresh 6 "
        "--freq-range 399 405 --zap-freqs 401 402 "
        "--provenance --output-dir " +
        cli_rfi_out.string() + " > " + (dir / "cli_rfi.log").string() + " 2>&1";
    REQUIRE(std::system(cli_rfi_cmd.c_str()) == 0);
    const auto cli_rfi = toml::parse_file((cli_rfi_out / "run.toml").string());
    const auto& rfi3   = *cli_rfi["config_effective"]["rfi"].as_table();
    CHECK_FALSE(rfi3["moments"]["enabled"].value_or(true));
    CHECK_FALSE(rfi3["iqrm"]["enabled"].value_or(true));
    CHECK_FALSE(rfi3["broad"]["enabled"].value_or(true));
    CHECK(rfi3["broad"]["threshold"].value_or(0.0) == 6.0);
    CHECK(rfi3["mask_grow"].value_or(std::int64_t{0}) == 2);
    CHECK(rfi3["dropout"]["enabled"].value_or(false));
    CHECK(rfi3["kadane_spectrum"]["enabled"].value_or(false));
    CHECK(rfi3["zap_freqs"][0][0].value_or(0.0) == 401.0);
    CHECK(rfi3["zap_freqs"][0][1].value_or(0.0) == 402.0);
    CHECK(cli_rfi["input"]["nsub"].value_or(std::int64_t{0}) == 5);
}
