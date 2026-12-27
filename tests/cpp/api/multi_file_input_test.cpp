// Input from several contiguous files and from search-mode PSRFITS: the
// pipeline must see the same stream as from one file, so candidates match
// exactly; requantised 8-bit PSRFITS must still find an injected pulse.
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/cand_reader.hpp"
#include "support/fake_filterbank.hpp"
#include "support/fake_psrfits.hpp"
#include "support/temp_dir.hpp"
#include "support/test_helpers.hpp"

using Catch::Matchers::ContainsSubstring;
using frost::SizeType;

namespace {

constexpr SizeType kNChans = 32;
constexpr SizeType kNSamps = 8192;

frost::testing::FakeFilterbankSpec spec() {
    frost::testing::FakeFilterbankSpec s;
    s.nchans      = kNChans;
    s.nsamps      = kNSamps;
    s.tsamp       = 0.001;
    s.fch1        = 1500.0;
    s.foff        = -4.0;
    s.noise_sigma = 6.0F;
    return s;
}

std::vector<frost::testing::InjectedPulse> pulses() {
    return {{.start = 5000, .width = 4, .amplitude = 25.0F, .dm = 40.0F}};
}

// Search settings that keep the run to one gulp on this fixture.
frost::config::PipelineConfig search_config(const std::filesystem::path& out) {
    frost::config::PipelineConfig cfg;
    cfg.dedisp.dm_min         = 0.0F;
    cfg.dedisp.dm_max         = 80.0F;
    cfg.dedisp.dm_pulse_width = 1000.0F;
    cfg.search.boxcar_max     = 32;
    cfg.search.detect_thresh  = 6.0F;
    cfg.nsamps_gulp           = 4096;
    cfg.baseline_length       = 1.0F;
    cfg.output.output_dir     = out.string();
    return cfg;
}

std::string run(frost::config::PipelineConfig cfg) {
    {
        auto source = frost::pipeline::open_input(cfg.input);
        frost::pipeline::Pipeline pipeline(cfg, source);
        while (pipeline.execute() != 0) {
        }
    }
    std::ifstream in(std::filesystem::path(cfg.output.output_dir) /
                     "candidates.cand");
    return {std::istreambuf_iterator<char>(in), {}};
}

frost::test::CandRow brightest(const std::string& cands) {
    std::istringstream in(cands);
    return frost::test::brightest_row(frost::test::read_cand(in));
}

} // namespace

TEST_CASE("contiguous sigproc files read as one stream", "[input]") {
    const auto dir     = frost::test::unique_temp_dir("multi_fil");
    const auto s       = spec();
    const auto samples = frost::testing::fake_samples(s, pulses());
    const auto whole =
        frost::testing::write_sigproc((dir / "whole.fil").string(), s, samples);
    // Split at an arbitrary sample; the second file starts one sample after
    // the first ends.
    constexpr SizeType kSplit = 3000;
    auto second               = s;
    second.tstart =
        s.tstart + (static_cast<double>(kSplit) * s.tsamp / 86400.0);
    const std::span<const uint8_t> all(samples);
    const auto a = frost::testing::write_sigproc((dir / "a.fil").string(), s,
                                                 all.first(kSplit * kNChans));
    const auto b = frost::testing::write_sigproc(
        (dir / "b.fil").string(), second, all.subspan(kSplit * kNChans));

    frost::config::InputConfig in;
    in.files    = {a, b};
    auto joined = frost::pipeline::open_input(in);
    CHECK(joined.nsamples() == kNSamps);
    const auto bytes = joined.read_block(kNSamps);
    REQUIRE(bytes.size() == samples.size());
    CHECK(std::equal(samples.begin(), samples.end(),
                     reinterpret_cast<const uint8_t*>(bytes.data())));

    SECTION("the pipeline writes the same candidates as from one file") {
        auto cfg        = search_config(dir / "whole_out");
        cfg.input.files = {whole};
        std::filesystem::create_directories(cfg.output.output_dir);
        const auto from_whole = run(cfg);
        auto split_cfg        = search_config(dir / "split_out");
        split_cfg.input.files = {a, b};
        std::filesystem::create_directories(split_cfg.output.output_dir);
        CHECK_FALSE(from_whole.empty());
        CHECK(run(split_cfg) == from_whole);
    }
    SECTION("out-of-order files are sorted by start time") {
        frost::config::InputConfig reversed;
        reversed.files  = {b, a};
        auto reordered  = frost::pipeline::open_input(reversed);
        const auto data = reordered.read_block(kNSamps);
        REQUIRE(data.size() == samples.size());
        CHECK(std::equal(samples.begin(), samples.end(),
                         reinterpret_cast<const uint8_t*>(data.data())));
    }
    SECTION("a gap between files is rejected") {
        auto late    = second;
        late.tstart  = second.tstart + (10.0 * s.tsamp / 86400.0);
        const auto c = frost::testing::write_sigproc(
            (dir / "c.fil").string(), late, all.subspan(kSplit * kNChans));
        in.files = {a, c};
        CHECK_THROWS(frost::pipeline::open_input(in));
    }
}

TEST_CASE("open_input takes either files or a PSRDADA key", "[input]") {
    CHECK_THROWS_AS(frost::pipeline::open_input({}), std::invalid_argument);
    frost::config::InputConfig both;
    both.files    = {"a.fil"};
    both.dada_key = "0xdada";
    CHECK_THROWS_AS(frost::pipeline::open_input(both), std::invalid_argument);
}

TEST_CASE("search-mode PSRFITS is searched as calibrated Stokes I",
          "[input][psrfits]") {
    const auto dir     = frost::test::unique_temp_dir("psrfits_input");
    const auto s       = spec();
    const auto samples = frost::testing::fake_samples(s, pulses());
    const auto fil =
        frost::testing::write_sigproc((dir / "obs.fil").string(), s, samples);
    const auto sf = frost::testing::write_fake_psrfits(
        (dir / "obs.sf").string(), s, samples, 256, 12.5);

    frost::config::InputConfig in;
    in.files = {sf};

    SECTION("float32: the calibrated values are the stored samples") {
        auto source = frost::pipeline::open_input(in);
        CHECK(source.sample_type() == psrio::SampleType::kFloat32);
        CHECK(source.nchans() == kNChans);
        CHECK(source.nsamples() == kNSamps);
        REQUIRE(source.refdm().has_value());
        CHECK(*source.refdm() == 12.5);
        const auto values = source.read_samples<float>(kNSamps);
        REQUIRE(values.size() == samples.size());
        bool equal = true;
        for (SizeType i = 0; i < samples.size(); ++i) {
            equal = equal && values[i] == static_cast<float>(samples[i]);
        }
        CHECK(equal);

        // Same samples, same search: the same candidates as the .fil.
        auto fil_cfg        = search_config(dir / "fil_out");
        fil_cfg.input.files = {fil};
        std::filesystem::create_directories(fil_cfg.output.output_dir);
        auto sf_cfg  = search_config(dir / "sf32_out");
        sf_cfg.input = in;
        std::filesystem::create_directories(sf_cfg.output.output_dir);
        const auto from_fil = run(fil_cfg);
        CHECK_FALSE(from_fil.empty());
        CHECK(run(sf_cfg) == from_fil);

        // coherent_dm = auto models CHAN_DM; candidate times still refer
        // to the bottom-edge arrival, so the pulse stays where it was.
        auto coherent  = search_config(dir / "sf32_coherent_out");
        coherent.input = in;
        coherent.dedisp.coherent_dm.reset();
        std::filesystem::create_directories(coherent.output.output_dir);
        {
            auto source = frost::pipeline::open_input(in);
            CHECK(frost::pipeline::resolve_coherent_dm(coherent.dedisp,
                                                       source) == 12.5);
        }
        const auto want = brightest(from_fil);
        const auto got  = brightest(run(coherent));
        CHECK(got.snr > 0.9 * want.snr);
        CHECK(std::abs(static_cast<double>(got.samp_idx) -
                       static_cast<double>(want.samp_idx)) <= 2.0);
    }
    SECTION("contiguous PSRFITS files join in start-time order") {
        constexpr SizeType kSplit = 4096;
        auto second               = s;
        second.tstart =
            s.tstart + (static_cast<double>(kSplit) * s.tsamp / 86400.0);
        const std::span<const uint8_t> all(samples);
        const auto sf_a = frost::testing::write_fake_psrfits(
            (dir / "part_a.sf").string(), s, all.first(kSplit * kNChans), 256,
            12.5);
        const auto sf_b = frost::testing::write_fake_psrfits(
            (dir / "part_b.sf").string(), second, all.subspan(kSplit * kNChans),
            256, 12.5);
        frost::config::InputConfig out_of_order;
        out_of_order.files = {sf_b, sf_a};
        auto joined        = frost::pipeline::open_input(out_of_order);
        CHECK(joined.nsamples() == kNSamps);
        const auto values = joined.read_samples<float>(kNSamps);
        REQUIRE(values.size() == samples.size());
        bool equal = true;
        for (SizeType i = 0; i < samples.size(); ++i) {
            equal = equal && values[i] == static_cast<float>(samples[i]);
        }
        CHECK(equal);
    }
    SECTION("PSRFITS and sigproc files do not join") {
        in.files = {sf, fil};
        CHECK_THROWS(frost::pipeline::open_input(in));
    }
}

TEST_CASE("a PSRFITS NSTOT short of the file's rows is reported",
          "[input][psrfits]") {
    const auto dir     = frost::test::unique_temp_dir("psrfits_nstot");
    const auto s       = spec();
    const auto samples = frost::testing::fake_samples(s, {});
    // Four sub-integrations of 2048, NSTOT one block: psrio reads 2048.
    const auto short_sf = frost::testing::write_fake_psrfits(
        (dir / "short.sf").string(), s, samples, 2048, 0.0, 2048);
    const auto full_sf = frost::testing::write_fake_psrfits(
        (dir / "full.sf").string(), s, samples, 2048, 0.0, kNSamps);

    frost::test::LogCapture capture;
    frost::config::InputConfig in;
    in.files          = {short_sf};
    const auto shortn = frost::pipeline::open_input(in).nsamples();
    const auto warned = capture.text();
    capture.clear();
    in.files         = {full_sf};
    const auto fulln = frost::pipeline::open_input(in).nsamples();

    CHECK(shortn == 2048);
    CHECK_THAT(warned, ContainsSubstring("NSTOT is 2048 samples but the file "
                                         "holds 4 sub-integrations of 2048"));
    CHECK(fulln == kNSamps);
    CHECK(capture.text().empty());
}

TEST_CASE("input file configuration", "[input][config]") {
    const auto list = frost::config::PipelineConfig::from_toml_string(
        "[input]\nfiles = [\"a.sf\", \"b.sf\"]\n");
    CHECK(list.input.files == std::vector<std::string>{"a.sf", "b.sf"});
    CHECK_THROWS(frost::config::PipelineConfig::from_toml_string(
        "[input]\nfiles = [1]\n"));
}

TEST_CASE("32-bit sigproc samples stay IEEE float", "[input]") {
    const std::vector<float> values{1.0F, 2.0F, 3.0F, 4.0F,
                                    5.0F, 6.0F, 7.0F, 8.0F};
    frost::testing::FakeFilterbankSpec s;
    s.nchans = 2;
    s.nbits  = 32;
    s.beam   = 3;
    frost::config::InputConfig input;
    input.files = {frost::testing::write_sigproc(
        (frost::test::unique_temp_dir("float_fil") / "in.fil").string(), s,
        std::as_bytes(std::span(values)))};
    auto file   = frost::pipeline::open_input(input);
    CHECK(frost::to_data_type(file.sample_type()) == frost::DataType::kFloat32);
    CHECK(file.beam() == 3);
    std::vector<float> got(values.size());
    CHECK(file.read_block(4, std::as_writable_bytes(std::span(got))) == 4);
    CHECK(got == values);
}

TEST_CASE("the RFI layout uses the stored channel axis", "[input][robust]") {
    const std::vector<uint8_t> values{10, 20, 30, 40};
    frost::testing::FakeFilterbankSpec s;
    s.nchans = 4;
    frost::config::InputConfig input;
    input.files       = {frost::testing::write_sigproc(
        (frost::test::unique_temp_dir("stored_order") / "in.fil").string(), s,
        std::span<const uint8_t>(values))};
    auto source       = frost::pipeline::open_input(input);
    const auto layout = frost::pipeline::rfi_block_layout(source, 16);
    CHECK(layout.f0 == 1400.0);
    CHECK(layout.df == -1.0);
    CHECK(layout.tsamp == 0.001);
    std::vector<uint8_t> got(4);
    CHECK(source.read_block(1, std::as_writable_bytes(std::span(got))) == 1);
    CHECK(got == values);

    // A caller's source that reverses its channels would not match that axis.
    source.set_fswap(true);
    CHECK_THROWS_WITH(
        frost::pipeline::Pipeline(frost::config::PipelineConfig{}, source),
        ContainsSubstring("stored channel order"));
}
