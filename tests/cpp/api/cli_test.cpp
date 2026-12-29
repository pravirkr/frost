// End-to-end checks of the `frost` binary's error handling and exit codes.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/common/boxcar_plans.hpp>
#include <sys/wait.h>
#include <toml++/toml.h>

#include <frost/common/policies.hpp>
#include <frost/output/cand_writer.hpp>
#include <frost/search/candidate.hpp>

#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"

using Catch::Matchers::ContainsSubstring;

namespace {

struct Cmd {
    int status = 0;
    std::string output;
};

Cmd run_frost(const std::string& args) {
    const std::string command =
        std::string(FROST_APP_PATH) + " " + args + " 2>&1";
    Cmd result;
    FILE* pipe = popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);
    char buf[512];
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        result.output += buf;
    }
    const int closed = pclose(pipe);
    result.status    = WEXITSTATUS(closed);
    return result;
}

std::string small_filterbank(const std::filesystem::path& dir) {
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 16;
    spec.nsamps      = 4096;
    spec.noise_sigma = 5.0F;
    return frost::testing::write_fake_filterbank((dir / "in.fil").string(),
                                                 spec, {});
}

const char* kFast =
    "--dm-max 20 --boxcar-max 16 --nsamps-gulp 2048 --baseline-length 0.5";

} // namespace

TEST_CASE("frost reports a bad --config instead of aborting", "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_cfg");
    {
        std::ofstream out(dir / "typo.toml");
        out << "nsamps_guls = 4096\n";
    }
    const auto typo =
        run_frost("--config " + (dir / "typo.toml").string() + " --file x.fil");
    CHECK(typo.status == 1);
    CHECK_THAT(typo.output, ContainsSubstring("nsamps_guls"));

    const auto missing =
        run_frost("--config " + (dir / "none.toml").string() + " --file x.fil");
    CHECK(missing.status == 1);
    CHECK_THAT(missing.output, ContainsSubstring("frost: error"));
}

TEST_CASE("frost baseband takes one --config", "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_two_cfg");
    const auto cfg = (dir / "a.toml").string();
    std::ofstream(cfg) << "[search]\ndetect_thresh = 7.0\n";
    const auto two = run_frost("--config " + cfg + " baseband --config " + cfg +
                               " --file x.raw --sideband lower --tsamp 10");
    CHECK(two.status == 1);
    CHECK_THAT(two.output, ContainsSubstring("--config"));
}

TEST_CASE("frost keeps an nsamps_gulp the config file sets to the default",
          "[cli][robust]") {
    const auto dir  = frost::test::unique_temp_dir("cli_gulp");
    const auto fil  = small_filterbank(dir);
    const auto args = "--file " + fil + " --output-dir " + dir.string() +
                      " --dm-max 20 --boxcar-max 16 --memory-mib 100";
    // The default gulp shrinks to fit; one that was asked for is refused.
    const auto run = [&](const std::string& toml) {
        const auto cfg = (dir / "gulp.toml").string();
        std::ofstream(cfg) << toml << "[search]\nmax_candidates = 2000\n";
        return run_frost("--config " + cfg + " " + args);
    };
    const auto automatic = run("");
    INFO(automatic.output);
    REQUIRE(automatic.status == 0);
    const auto asked = run("nsamps_gulp = 262144\n");
    INFO(asked.output);
    CHECK(asked.status == 1);
    CHECK_THAT(asked.output, ContainsSubstring("nsamps_gulp"));
}

TEST_CASE("frost rejects values that would never terminate or overflow",
          "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_bad");
    const auto fil = small_filterbank(dir);
    const auto base =
        "--file " + fil + " --output-dir " + (dir / "o").string() + " ";
    const auto loss0 = run_frost(base + kFast + " --dm-max-snr-loss 0");
    CHECK(loss0.status == 1);
    CHECK_THAT(loss0.output, ContainsSubstring("dm_max_snr_loss"));
    const auto loss1 = run_frost(base + kFast + " --dm-max-snr-loss 1");
    CHECK(loss1.status == 1);
    CHECK_THAT(loss1.output, ContainsSubstring("dm_max_snr_loss"));
    // boxcar_max must stay below the gulp length.
    const auto box =
        run_frost(base + "--dm-max 20 --nsamps-gulp 2048 --boxcar-max 4096");
    CHECK(box.status == 1);
    CHECK_THAT(box.output, ContainsSubstring("boxcar_max"));
    const auto bad_threads = run_frost(base + kFast + " --nthreads 0");
    CHECK(bad_threads.status == 1);
    CHECK_THAT(bad_threads.output, ContainsSubstring("--nthreads"));
}

TEST_CASE("frost fails on an input with no complete sample", "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_trunc");
    const auto fil = small_filterbank(dir);
    // Keep the header and less than one 16-byte row.
    std::ifstream in(fil, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    const std::size_t header = bytes.size() - (4096 * 16);
    {
        std::ofstream out(dir / "t.fil", std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(header + 5));
    }
    const auto r = run_frost("--file " + (dir / "t.fil").string() + " " +
                             kFast + " --output-dir " + (dir / "o").string());
    CHECK(r.status == 1);
    CHECK_THAT(r.output, ContainsSubstring("no complete samples"));
}

TEST_CASE(
    "frost reports an execution failure once and records failed provenance",
    "[cli][robust][provenance]") {
    const auto dir  = frost::test::unique_temp_dir("cli_execution_failure");
    const auto file = dir / "nonfinite.fil";
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 16;
    spec.nbits  = 32;
    std::vector<std::uint32_t> samples(4096 * 16, 0x42c80000U); // 100
    samples[2048 * 16 + 2] = 0x7fc00000U;
    frost::testing::write_sigproc(
        file.string(), spec,
        std::as_bytes(std::span<const std::uint32_t>(samples)));
    const auto result =
        run_frost("--file " + file.string() + " " + kFast +
                  " --provenance --output-dir " + (dir / "out").string());
    CHECK(result.status == 1);
    const std::string message =
        "RFI: non-finite float32 input at sample 0, channel 2";
    const auto first = result.output.find(message);
    REQUIRE(first != std::string::npos);
    CHECK(result.output.find(message, first + message.size()) ==
          std::string::npos);
    const auto provenance =
        toml::parse_file((dir / "out" / "run.toml").string());
    CHECK(provenance["status"].value<std::string>() == "failed");
}

TEST_CASE("frost keeps a TOML verbosity when -v is absent", "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_verb");
    const auto fil = small_filterbank(dir);
    {
        std::ofstream out(dir / "v.toml");
        out << "verbosity = 1\n[input]\nfiles = [\"" << fil << "\"]\n";
    }
    const auto toml_only =
        run_frost("--config " + (dir / "v.toml").string() + " " + kFast +
                  " --output-dir " + (dir / "o1").string());
    CHECK(toml_only.status == 0);
    CHECK_THAT(toml_only.output, ContainsSubstring("Device: cpu"));

    // Quiet by default.
    const auto quiet = run_frost("--file " + fil + " " + kFast +
                                 " --output-dir " + (dir / "o2").string());
    CHECK(quiet.status == 0);
    CHECK_THAT(quiet.output, !ContainsSubstring("Device: cpu"));
}

TEST_CASE("frost creates a missing --output-dir", "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_out");
    const auto fil = small_filterbank(dir);
    const auto out = dir / "a" / "b";
    const auto r = run_frost("--file " + fil + " " + kFast + " --output-dir " +
                             out.string());
    CHECK(r.status == 0);
    CHECK(std::filesystem::exists(out / "candidates.cand"));
}

TEST_CASE("frost lets --file replace a TOML dada_key and rejects mixed inputs",
          "[cli][robust]") {
    const auto dir = frost::test::unique_temp_dir("cli_src");
    const auto fil = small_filterbank(dir);
    {
        std::ofstream out(dir / "d.toml");
        out << "[input]\ndada_key = \"0xdada\"\n";
    }
    const auto replaced =
        run_frost("--config " + (dir / "d.toml").string() + " --file " + fil +
                  " " + kFast + " --output-dir " + (dir / "o").string());
    CHECK(replaced.status == 0);

    // Naming both on the command line, or a file with --benchmark, is an error.
    const auto both = run_frost("--file " + fil + " --dada-key 0xdada");
    CHECK(both.status == 1);
    CHECK_THAT(both.output, ContainsSubstring("exactly one"));
    const auto bench = run_frost("--benchmark --file " + fil);
    CHECK(bench.status == 1);
    CHECK_THAT(bench.output, ContainsSubstring("exactly one"));
}

TEST_CASE("frost -v prints the stage profile", "[cli]") {
    const auto dir = frost::test::unique_temp_dir("cli_prof");
    const auto args =
        "--file " + small_filterbank(dir) + " " + kFast + " --output-dir ";
    const auto quiet = run_frost(args + (dir / "o1").string());
    CHECK(quiet.status == 0);
    CHECK_THAT(quiet.output, !ContainsSubstring("total wall"));
    // Every run says what it found and where it is.
    CHECK_THAT(quiet.output,
               ContainsSubstring("written to " +
                                 (dir / "o1" / "candidates.cand").string()));
    const auto verbose = run_frost(args + (dir / "o2").string() + " -v");
    CHECK(verbose.status == 0);
    CHECK_THAT(verbose.output, ContainsSubstring("total wall"));
    CHECK_THAT(verbose.output, ContainsSubstring("[info] Gulp 1: "));
    CHECK_THAT(verbose.output, !ContainsSubstring("[debug]"));
    const auto detailed = run_frost(args + (dir / "o3").string() + " -vv");
    CHECK(detailed.status == 0);
    CHECK_THAT(detailed.output, ContainsSubstring("[debug] RFI timing"));
    CHECK_THAT(detailed.output, ContainsSubstring("Smallest --memory-mib"));
}

TEST_CASE("frost per-gulp files from an earlier run are overwritten",
          "[cli][robust]") {
    const auto dir  = frost::test::unique_temp_dir("cli_pergulp");
    const auto fil  = small_filterbank(dir);
    const auto out  = dir / "o";
    const auto args = "--file " + fil + " " + kFast +
                      " --detect-thresh 3 --per-gulp-files --output-dir " +
                      out.string();
    const auto total_bytes = [&] {
        std::uintmax_t bytes = 0;
        std::size_t files    = 0;
        for (const auto& e : std::filesystem::directory_iterator(out)) {
            if (e.path().extension() == ".cand") {
                bytes += std::filesystem::file_size(e.path());
                ++files;
            }
        }
        return std::pair{files, bytes};
    };
    REQUIRE(run_frost(args).status == 0);
    const auto first = total_bytes();
    REQUIRE(first.first > 0);
    REQUIRE(first.second > 0);
    REQUIRE(run_frost(args).status == 0);
    CHECK(total_bytes() == first);
}

TEST_CASE("frost --version prints the release and build revisions",
          "[cli][version]") {
    const auto r = run_frost("--version");
    CHECK(r.status == 0);
    CHECK(r.output.starts_with(std::string("frost ") + FROST_PROJECT_VERSION +
                               "\n"));
    CHECK_THAT(r.output, ContainsSubstring("revision: "));
    CHECK_THAT(r.output, ContainsSubstring("dmt: "));
    CHECK_THAT(r.output, ContainsSubstring("psrio: "));
}

TEST_CASE("the CLI reference documents exactly the options frost offers",
          "[cli][docs]") {
    // The intensity options and those of the subcommands.
    auto help                = run_frost("--help");
    const auto baseband_help = run_frost("baseband --help");
    REQUIRE(help.status == 0);
    REQUIRE(baseband_help.status == 0);
    help.output += baseband_help.output;
    const auto cutout_help = run_frost("cutout --help");
    REQUIRE(cutout_help.status == 0);
    help.output += cutout_help.output;
    const auto coincide_help = run_frost("coincide --help");
    REQUIRE(coincide_help.status == 0);
    help.output += coincide_help.output;
    std::ifstream file(FROST_CLI_REFERENCE);
    REQUIRE(file);
    const std::string reference((std::istreambuf_iterator<char>(file)),
                                std::istreambuf_iterator<char>());

    // Long options anywhere in the help text, and short options in the option
    // column. Both texts explain once that --no-X turns the switch --X off.
    const auto positive = [](const std::string& option) {
        return option.starts_with("--no-") ? "--" + option.substr(5) : option;
    };
    std::set<std::string> offered;
    const std::regex long_option(R"(--[a-z][a-z0-9-]*)");
    for (std::sregex_iterator it(help.output.begin(), help.output.end(),
                                 long_option);
         it != std::sregex_iterator(); ++it) {
        if (const auto option = positive(it->str()); option != "--") {
            offered.insert(option);
        }
    }
    const std::regex short_option(R"(^\s+(-[a-z]),)");
    std::istringstream lines(help.output);
    for (std::string line; std::getline(lines, line);) {
        std::smatch match;
        if (std::regex_search(line, match, short_option)) {
            offered.insert(match[1].str());
        }
    }
    REQUIRE(offered.contains("--help"));

    for (const auto& option : offered) {
        INFO("frost --help offers " << option);
        // A whole option in code: followed by a space, comma or backtick.
        const std::regex documented("`" + option + "[ `,]");
        CHECK(std::regex_search(reference, documented));
    }
    // And the page names no option that frost does not offer.
    const std::regex documented_option(R"(`(--?[a-z][a-z0-9-]*))");
    for (std::sregex_iterator it(reference.begin(), reference.end(),
                                 documented_option);
         it != std::sregex_iterator(); ++it) {
        const auto option = positive((*it)[1].str());
        INFO("docs/reference/cli.md documents " << option);
        CHECK((offered.contains(option) || option == "-vv" || option == "--"));
    }
}

TEST_CASE("frost baseband keeps its options apart from the intensity search",
          "[cli][baseband]") {
    const auto help = run_frost("baseband --help");
    REQUIRE(help.status == 0);
    CHECK_THAT(help.output, ContainsSubstring("--sideband"));
    CHECK_THAT(help.output, ContainsSubstring("--tsamp"));
    CHECK_THAT(help.output, !ContainsSubstring("--subband-levels"));
    // An intensity option is refused after the subcommand and before it.
    const auto after =
        run_frost("baseband --file scan.raw --sideband lower --tsamp 5 "
                  "--subband-levels 1");
    CHECK(after.status != 0);
    const auto before = run_frost(
        "--subband-levels 1 baseband --file scan.raw --sideband lower "
        "--tsamp 5");
    CHECK(before.status != 0);
    CHECK_THAT(before.output, ContainsSubstring("options go after"));
    // The sideband and time resolution are required.
    const auto no_sideband = run_frost("baseband --file scan.raw --tsamp 5");
    CHECK(no_sideband.status != 0);
    CHECK_THAT(no_sideband.output, ContainsSubstring("sideband"));
    const auto no_tsamp =
        run_frost("baseband --file scan.raw --sideband lower");
    CHECK(no_tsamp.status != 0);
    CHECK_THAT(no_tsamp.output, ContainsSubstring("tsamp"));
    const auto no_file = run_frost("baseband --sideband lower --tsamp 5");
    CHECK(no_file.status != 0);
    CHECK_THAT(no_file.output, ContainsSubstring("needs input files"));
}

TEST_CASE("a repeated option takes its last value and lists collect all",
          "[cli]") {
    const auto dir = frost::test::unique_temp_dir("cli_repeat");
    const auto fil = small_filterbank(dir);
    std::ofstream(dir / "a.toml") << "[search]\nwtsp = 1.25\n";
    std::ofstream(dir / "b.toml") << "[search]\nwtsp = 1.5\n";
    const auto r =
        run_frost("--config " + (dir / "a.toml").string() + " --config " +
                  (dir / "b.toml").string() + " --file " + fil + " " + kFast +
                  " --provenance --output-dir " + dir.string() +
                  " --subband-levels 2 --subband-levels 1 --cluster-mode off "
                  "--cluster-mode seeded --rfi-iqrm --no-rfi-iqrm "
                  "--zap-chans 1 2 --zap-chans 4 5 --zap-freqs 1390 1391 "
                  "--zap-freqs 1395 1396 -v -v");
    INFO(r.output);
    REQUIRE(r.status == 0);
    const auto run = toml::parse_file((dir / "run.toml").string());
    const auto cfg = run["config_effective"];
    CHECK(cfg["search"]["wtsp"].value_or(0.0) == 1.5);
    CHECK(cfg["search"]["subband_levels"].value_or(0) == 1);
    CHECK(cfg["search"]["cluster_mode"].value_or(std::string{}) == "seeded");
    CHECK_FALSE(cfg["rfi"]["iqrm"]["enabled"].value_or(true));
    REQUIRE(cfg["rfi"]["zap_chans"].is_array());
    CHECK(cfg["rfi"]["zap_chans"].as_array()->size() == 2);
    REQUIRE(cfg["rfi"]["zap_freqs"].is_array());
    CHECK(cfg["rfi"]["zap_freqs"].as_array()->size() == 2);
    CHECK(cfg["verbosity"].value_or(0) == 2);
}

TEST_CASE("frost exposes fused search controls and rejects unknown flags",
          "[cli]") {
    const auto help = run_frost("--help");
    CHECK_THAT(help.output, ContainsSubstring("--peak-mode"));
    const auto dir = frost::test::unique_temp_dir("cli_peaks");
    const auto fil = small_filterbank(dir);
    for (const auto mode : {"per_width", "across_widths", "all"}) {
        const auto r = run_frost(
            "--file " + fil + " " + kFast + " --peak-mode " + mode +
            " --max-cands-per-dm 10 --output-dir " + (dir / mode).string());
        CHECK(r.status == 0);
    }
    CHECK(run_frost("--peak-mode invalid").status != 0);
    CHECK(run_frost("--unknown-flag").status != 0);
}

TEST_CASE("CLI provenance is opt-in and records effective overrides",
          "[cli][provenance]") {
    const auto dir  = frost::test::unique_temp_dir("cli_provenance");
    const auto file = small_filterbank(dir);
    const auto run  = [&](const std::string& output, const std::string& extra) {
        return run_frost("--file " + file + " --output-dir " +
                         (dir / output).string() +
                         " --nsamps-gulp 4096 --boxcar-max 16 --dm-max 40 "
                         "--detect-thresh 9.5 " +
                         extra);
    };
    const auto ordinary = run("ordinary", "");
    REQUIRE(ordinary.status == 0);
    CHECK_FALSE(std::filesystem::exists(dir / "ordinary/run.toml"));
    const auto recorded = run("recorded", "--provenance --nthreads 2");
    INFO(recorded.output);
    REQUIRE(recorded.status == 0);
    const auto metadata =
        toml::parse_file((dir / "recorded/run.toml").string());
    CHECK(metadata["status"].value<std::string>() == "complete");
    CHECK(metadata["config_effective"]["device"]["nthreads"].value<int64_t>() ==
          2);
    CHECK(metadata["config_effective"]["search"]["detect_thresh"]
              .value<double>() == 9.5);
    CHECK(metadata["config_effective"]["output"]["provenance"].value<bool>() ==
          true);
    CHECK(metadata["memory_plan"]["pool"].value<std::string>() == "host");
    CHECK(metadata["run"]["threads"].value<int64_t>() == 2);
    CHECK(metadata["run"]["samples_read"].value<int64_t>().value_or(0) > 0);
}

TEST_CASE("frost options set their configuration keys", "[cli][robust]") {
    const auto dir  = frost::test::unique_temp_dir("cli_wiring");
    const auto base = "--file " + small_filterbank(dir) + " " + kFast +
                      " --provenance --output-dir " + dir.string() + " ";
    const auto set  = run_frost(
        base + "--coherent-dm 12.5 --zap-chans 1 2 --zap-freqs 1390 1391 "
               "--cluster-mode seeded --subband-levels 1 --rfi-thresh 4.25 "
               "--waterfall-nbits 8 --rfi-zero-dm poly --rfi-zero-dm-degree 3");
    INFO(set.output);
    REQUIRE(set.status == 0);
    const auto run = toml::parse_file((dir / "run.toml").string());
    const auto cfg = run["config_effective"];
    CHECK(cfg["dedisp"]["coherent_dm"].value_or(0.0) == 12.5);
    CHECK(cfg["rfi"]["zap_chans"][0][1].value_or(0) == 2);
    CHECK(cfg["rfi"]["zap_freqs"][0][0].value_or(0.0) == 1390.0);
    CHECK(cfg["rfi"]["narrow"]["threshold"].value_or(0.0) == 4.25);
    CHECK(cfg["rfi"]["broad"]["threshold"].value_or(0.0) == 4.25);
    CHECK(cfg["rfi"]["zero_dm_degree"].value_or(0) == 3);
    CHECK(cfg["search"]["cluster_mode"].value_or(std::string{}) == "seeded");
    CHECK(cfg["search"]["subband_levels"].value_or(0) == 1);
    CHECK(cfg["search"]["waterfall_nbits"].value_or(0) == 8);
    // The fake file records no reference DM to take.
    const auto automatic = run_frost(base + "--coherent-dm auto");
    INFO(automatic.output);
    CHECK(automatic.status == 0);

    for (const std::string bad :
         {"--coherent-dm 12x", "--zap-chans 3 1", "--zap-freqs 1391 1390"}) {
        const auto r = run_frost(base + bad);
        INFO(r.output);
        CHECK(r.status == 1);
        CHECK_THAT(r.output, ContainsSubstring(bad.substr(0, bad.find(' '))));
    }
}

TEST_CASE("frost --kill-file zaps stored-order channels and checks the count",
          "[cli][rfi]") {
    const auto dir  = frost::test::unique_temp_dir("cli_kill_file");
    const auto file = small_filterbank(dir); // 16 channels
    {
        std::ofstream out(dir / "kill.txt");
        for (int c = 0; c < 16; ++c)
            out << (c == 1 || c == 2 || c == 9 ? 0 : 1) << '\n';
        std::ofstream short_file(dir / "short.txt");
        short_file << "1\n0\n";
    }
    const auto run = [&](const std::string& output, const std::string& extra) {
        return run_frost("--file " + file + " --output-dir " +
                         (dir / output).string() + " " + kFast +
                         " --provenance " + extra);
    };
    const auto zaps = [&](const std::string& output) {
        const auto metadata =
            toml::parse_file((dir / output / "run.toml").string());
        std::vector<std::pair<int64_t, int64_t>> out;
        const auto* ranges =
            metadata["config_effective"]["rfi"]["zap_chans"].as_array();
        REQUIRE(ranges != nullptr);
        for (const auto& range : *ranges) {
            const auto& pair = *range.as_array();
            out.emplace_back(pair[0].value<int64_t>().value(),
                             pair[1].value<int64_t>().value());
        }
        return out;
    };
    const auto plain =
        run("plain", "-v --kill-file " + (dir / "kill.txt").string());
    INFO(plain.output);
    REQUIRE(plain.status == 0);
    CHECK_THAT(plain.output, ContainsSubstring("3 of 16 channels killed"));
    CHECK(zaps("plain") ==
          std::vector<std::pair<int64_t, int64_t>>{{1, 2}, {9, 9}});

    const auto short_run =
        run("short", "--kill-file " + (dir / "short.txt").string());
    CHECK(short_run.status == 1);
    CHECK_THAT(short_run.output, ContainsSubstring("the input has 16"));
}

TEST_CASE("frost searches contiguous files listed after --file",
          "[cli][input]") {
    const auto dir = frost::test::unique_temp_dir("cli_files");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans        = 16;
    spec.nsamps        = 4096;
    spec.noise_sigma   = 5.0F;
    const auto samples = frost::testing::fake_samples(spec, {});
    const std::span<const uint8_t> all(samples);
    const auto half = all.size() / 2;
    auto second     = spec;
    second.tstart   = spec.tstart + (2048.0 * spec.tsamp / 86400.0);
    const auto a = frost::testing::write_sigproc((dir / "a.fil").string(), spec,
                                                 all.first(half));
    const auto b = frost::testing::write_sigproc((dir / "b.fil").string(),
                                                 second, all.subspan(half));
    const auto both = run_frost("-vv --file " + a + " " + b + " " + kFast +
                                " --output-dir " + (dir / "o").string());
    CHECK(both.status == 0);
    CHECK_THAT(both.output, ContainsSubstring("4096 read"));
    const auto repeated =
        run_frost("-vv --file " + a + " --file " + b + " " + kFast +
                  " --output-dir " + (dir / "o2").string());
    CHECK(repeated.status == 0);
    CHECK_THAT(repeated.output, ContainsSubstring("4096 read"));
}

TEST_CASE("frost searches beams given with --beam-files in one process",
          "[cli][multibeam]") {
    const auto dir = frost::test::unique_temp_dir("cli_beams");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 16;
    spec.nsamps      = 4096;
    spec.noise_sigma = 5.0F;
    const auto a     = frost::testing::write_fake_filterbank(
        (dir / "a.fil").string(), spec, {}, 11U);
    const auto b = frost::testing::write_fake_filterbank(
        (dir / "b.fil").string(), spec, {}, 12U);
    const auto out = dir / "o";
    const auto run = run_frost(
        "-v --beam-files " + a + " --beam-files " + b + " " + kFast +
        " --memory-mib 2048 --provenance --output-dir " + out.string());
    CHECK(run.status == 0);
    CHECK_THAT(run.output, ContainsSubstring("beam 1: 0 candidates from "));
    CHECK_THAT(run.output, ContainsSubstring("beam 2: 0 candidates from "));
    CHECK_THAT(run.output, ContainsSubstring("[info] All beams: "));
    for (const char* beam : {"beam1", "beam2"}) {
        CHECK(std::filesystem::exists(out / beam / "candidates.cand"));
        CHECK(std::filesystem::exists(out / beam / "run.toml"));
    }
    // A shortened default gulp is reported without -v.
    std::ofstream(dir / "small.toml") << "[search]\nmax_candidates = 2000\n";
    const auto tight = run_frost(
        "--config " + (dir / "small.toml").string() + " --beam-files " + a +
        " --beam-files " + b +
        " --dm-max 20 --boxcar-max 32 --memory-mib 256 --output-dir " +
        out.string());
    INFO(tight.output);
    CHECK(tight.status == 0);
    CHECK_THAT(tight.output,
               ContainsSubstring("Default nsamps_gulp 262144 does not fit"));
    CHECK_THAT(tight.output, ContainsSubstring("across 2 beams"));

    const auto mixed = run_frost("--beam-files " + a + " --file " + b + " " +
                                 kFast + " --output-dir " + out.string());
    CHECK(mixed.status != 0);
}

TEST_CASE("frost checks --device and --device-id", "[device]") {
    const auto unknown = run_frost("--device nope --file missing.fil");
    CHECK(unknown.status != 0);
    CHECK_THAT(unknown.output, ContainsSubstring("Unknown backend"));

    const auto negative = run_frost("--device hip --device-id -3");
    CHECK(negative.status != 0);
    CHECK_THAT(negative.output, ContainsSubstring("device-id"));

    const auto id = run_frost(
        "--device cuda --device-id 1 --file missing.fil --dm-max-snr-loss 0");
    CHECK(id.status != 0);
    CHECK_THAT(id.output, ContainsSubstring("dm_max_snr_loss"));

    const auto help = run_frost("--help");
    CHECK(help.status == 0);
    CHECK_THAT(help.output, ContainsSubstring("--device"));
    CHECK_THAT(help.output, !ContainsSubstring("--dedisp-backend"));
    CHECK(run_frost("--dedisp-backend cpu").status != 0);
    CHECK_THAT(help.output, ContainsSubstring("--device-id"));
}

TEST_CASE("frost --cutouts and frost cutout write the same candidates",
          "[cli][cutout]") {
    const auto dir = frost::test::unique_temp_dir("cli_cutout");
    frost::testing::FakeFilterbankSpec spec;
    spec.nsamps      = 40000;
    spec.foff        = -8.0; // a sweep much longer than the pulse
    spec.noise_sigma = 6.0F;
    const auto path  = frost::testing::write_fake_filterbank(
        (dir / "obs.fil").string(), spec,
        {{.start = 20000, .width = 8, .amplitude = 12.0F, .dm = 30.0F}});
    const auto out    = (dir / "out").string();
    const auto search = run_frost(
        "--file " + path + " --output-dir " + out +
        " --dm-max 60 --boxcar-max 64 --nsamps-gulp 8192 --provenance "
        "--cutouts --cutout-dtype fp16");
    INFO(search.output);
    REQUIRE(search.status == 0);
    CHECK_THAT(search.output, ContainsSubstring("cutout"));
    CHECK(std::filesystem::exists(out + "/candidates_cutouts_0000.h5"));

    const auto later = (dir / "later").string();
    const auto again = run_frost("cutout --file " + path + " --cand " + out +
                                 "/candidates.cand " + "--provenance-file " +
                                 out + "/run.toml --output-dir " + later);
    INFO(again.output);
    CHECK(again.status == 0);
    CHECK_THAT(again.output, ContainsSubstring("cut out to"));
    CHECK(std::filesystem::exists(later + "/candidates_cutouts_0000.h5"));

    // What the search excised is shown when asked.
    const auto raw = run_frost(
        "cutout --file " + path + " --cand " + out + "/candidates.cand " +
        "--rfi-off --cutout-layout per-candidate --output-dir " + later +
        "/raw");
    INFO(raw.output);
    CHECK(raw.status == 0);
}

TEST_CASE("help and version read no file", "[cli][robust]") {
    CHECK(run_frost("--config none.toml --help").status == 0);
    CHECK(run_frost("--config none.toml --version").status == 0);
    const auto help = run_frost("cutout --provenance-file none.toml --help");
    INFO(help.output);
    CHECK(help.status == 0);
    // Another command names the option it does not have, not the file.
    const auto search = run_frost("--file a.fil --provenance-file none.toml");
    CHECK(search.status != 0);
    CHECK_THAT(search.output, ContainsSubstring("--provenance-file"));
    CHECK_THAT(search.output, !ContainsSubstring("Cannot read"));
}

TEST_CASE("frost cutout refuses what it cannot use", "[cli][cutout]") {
    CHECK(run_frost("cutout").status != 0);
    CHECK(run_frost("cutout --file a.fil").status != 0);
    CHECK(run_frost("cutout --file a.fil --cand b.cand --subband-levels 1")
              .status != 0);
    const auto before = run_frost("--dm-max 10 cutout --file a.fil --cand b");
    CHECK(before.status != 0);
    CHECK_THAT(before.output, ContainsSubstring("options go after `cutout`"));
    const auto bad =
        run_frost("cutout --file a.fil --cand b --cutout-dtype fp8");
    CHECK(bad.status != 0);
    // The other commands do not take its options.
    CHECK(run_frost("--file a.fil --cand b.cand").status != 0);
    CHECK(run_frost("baseband --cutouts").status != 0);
}

TEST_CASE("frost coincide merges beams, flags RFI, and aligns MJD offsets",
          "[cli][coincide]") {
    const auto dir = frost::test::unique_temp_dir("cli_coincide");
    const auto b0  = dir / "b0" / "candidates.cand";
    const auto b1  = dir / "b1" / "candidates.cand";
    const auto b2  = dir / "b2" / "candidates.cand";
    const auto out = dir / "out";

    const auto make_row = [](float snr, frost::SizeType samp, double dm) {
        frost::search::Giant g;
        g.snr          = snr;
        g.snr_best     = snr;
        g.samp_idx     = samp;
        g.filter_idx   = 2;
        g.filter_width = 4;
        g.dm           = dm;
        g.begin        = samp;
        g.end          = samp + 4;
        g.f_low        = 1200.0F;
        g.f_high       = 1500.0F;
        g.chan_begin   = 0;
        g.chan_end     = 63;
        return g;
    };

    const double dt = 0.001;
    // Beam 0 starts at MJD 60000.0: burst at t=1.0 s + RFI at t=5.0 s
    {
        frost::output::CandWriter w(b0, dt);
        w.write(std::vector<frost::search::Giant>{make_row(20.0F, 1000, 100.0),
                                                  make_row(15.0F, 5000, 0.5)});
    }
    // Beam 1 starts 2.0 s later (MJD 60000.0 + 2/86400): same RFI at local
    // t=3.0 s
    {
        frost::output::CandWriter w(b1, dt);
        w.write(std::vector<frost::search::Giant>{make_row(25.0F, 3000, 0.5)});
    }
    // Beam 2 starts at MJD 60000.0 (extended .cand): same RFI at t=5.0 s
    {
        frost::output::CandWriter w(
            b2, dt, frost::output::CandWriter::OpenMode::kTruncate, 0.0,
            {.format    = frost::config::CandFormat::kExtended,
             .start_mjd = 60000.0,
             .f_top_mhz = 1500.0,
             .nchans    = 64});
        w.write(std::vector<frost::search::Giant>{make_row(18.0F, 5000, 0.5)});
    }

    const double mjd1 = 60000.0 + (2.0 / 86400.0);
    std::ostringstream mjd1_str;
    mjd1_str.precision(12);
    mjd1_str << std::fixed << mjd1;
    const auto cmd =
        "coincide --cand " + b0.string() + " " + b1.string() + " " +
        b2.string() + " --tstart-mjd 60000.0 " + mjd1_str.str() +
        " 60000.0 --max-beams 2 --write-per-beam --output-dir " + out.string();
    const auto res = run_frost(cmd);
    INFO(res.output);
    REQUIRE(res.status == 0);
    CHECK_THAT(res.output, ContainsSubstring("1 kept, 1 RFI"));

    const auto coinc_path = out / "coincident.cand";
    REQUIRE(std::filesystem::exists(coinc_path));
    const auto kept_rows = frost::output::read_cand_records(coinc_path);
    REQUIRE(kept_rows.size() == 1);
    CHECK(kept_rows[0].giant.best_snr() == 20.0F);

    // Per-beam filtered files exist and only beam 0 retains the single-beam
    // burst.
    const auto p0 = out / "beam_00_candidates.coinc.cand";
    const auto p1 = out / "beam_01_candidates.coinc.cand";
    const auto p2 = out / "beam_02_candidates.coinc.cand";
    REQUIRE(std::filesystem::exists(p0));
    REQUIRE(std::filesystem::exists(p1));
    REQUIRE(std::filesystem::exists(p2));
    CHECK(frost::output::read_cand_records(p0).size() == 1);
    CHECK(frost::output::read_cand_records(p1).empty());
    CHECK(frost::output::read_cand_records(p2).empty());

    // --keep-rfi retains both rows in coincident.cand.
    const auto res_keep = run_frost(cmd + " --keep-rfi");
    INFO(res_keep.output);
    REQUIRE(res_keep.status == 0);
    CHECK(frost::output::read_cand_records(coinc_path).size() == 2);

    // Error handling.
    CHECK(run_frost("coincide").status != 0);
    CHECK(run_frost("coincide --cand " + b0.string()).status != 0);
    CHECK(run_frost("--dm-max 10 coincide --cand " + b0.string() + " " +
                    b1.string())
              .status != 0);
}

namespace {

// A row of a sub-band search. With `width_best` set it is a merged row whose
// strongest member is another, narrower sub-band detection.
frost::search::Giant sub_band_row(frost::SizeType samp,
                                  double dm,
                                  frost::SizeType filter_idx,
                                  frost::SizeType width,
                                  frost::SizeType width_best = 0) {
    frost::search::Giant g;
    g.snr          = 12.0F;
    g.snr_best     = 12.0F;
    g.samp_idx     = samp;
    g.filter_idx   = filter_idx;
    g.filter_width = width;
    g.dm           = dm;
    g.begin        = samp;
    g.end          = samp + width;
    g.f_low        = 1200.0F;
    g.f_high       = 1500.0F;
    g.chan_begin   = 0;
    g.chan_end     = 63;
    if (width_best > 0) {
        g.snr_best        = 15.0F;
        g.n_extents       = 2;
        g.best_chan_begin = 32;
        g.best_chan_end   = 63;
        g.location_best =
            frost::search::CandidateLocation{.samp_idx     = samp,
                                             .dm           = dm,
                                             .filter_width = width_best,
                                             .f_low        = 1350.0F,
                                             .f_high       = 1500.0F};
    }
    return g;
}

// Writes one `.cand` file per beam and returns the `frost coincide` command.
std::string
coincide_command(const std::filesystem::path& dir,
                 const std::vector<std::vector<frost::search::Giant>>& beams) {
    std::string cmd = "coincide --output-dir " + (dir / "out").string() +
                      " --keep-rfi --cand";
    for (std::size_t b = 0; b < beams.size(); ++b) {
        const auto path = dir / ("beam" + std::to_string(b) + ".cand");
        frost::output::CandWriter writer(path, 0.001);
        writer.write(beams[b]);
        cmd += " " + path.string();
    }
    return cmd;
}

} // namespace

TEST_CASE("frost coincide times a merged row by its own width",
          "[cli][coincide]") {
    // The same 512-sample RFI (filter_idx 9) in five beams, 200 samples apart:
    // within 3 x 512 samples, but not within 3 x 16, the width of the sub-band
    // detection each row was merged with.
    const auto beams_with = [](bool own_rows) {
        std::vector<std::vector<frost::search::Giant>> beams;
        for (frost::SizeType b = 0; b < 5; ++b) {
            std::vector<frost::search::Giant> rows{
                sub_band_row(50000 + (200 * b), 100.0, 9, 512, 16)};
            if (own_rows) {
                // An unmerged row of the same width, alone in its beam.
                rows.push_back(
                    sub_band_row(100000 + (20000 * b), 100.0, 9, 512));
            }
            beams.push_back(std::move(rows));
        }
        return beams;
    };
    {
        const auto dir = frost::test::unique_temp_dir("cli_coincide_merged");
        const auto res = run_frost(coincide_command(dir, beams_with(true)) +
                                   " --max-beams 3");
        INFO(res.output);
        REQUIRE(res.status == 0);
        CHECK_THAT(res.output, ContainsSubstring("6 events (5 kept, 1 RFI)"));
    }
    {
        // No row tells the width of the index: `width_best` is used.
        const auto dir = frost::test::unique_temp_dir("cli_coincide_no_map");
        const auto res = run_frost(coincide_command(dir, beams_with(false)) +
                                   " --max-beams 3");
        INFO(res.output);
        REQUIRE(res.status == 0);
        CHECK_THAT(res.output, ContainsSubstring("5 events (5 kept, 0 RFI)"));
    }
}

TEST_CASE("frost coincide takes widths from the file, not from 2^filter_idx",
          "[cli][coincide]") {
    // The widths --wtsp 1.5 searches.
    constexpr frost::SizeType kIdx = 9;
    const auto widths = dmt::plans::generate_box_width_trials(4096, 1.5F);
    REQUIRE(widths.size() > kIdx);
    const auto width = static_cast<frost::SizeType>(widths[kIdx]);
    REQUIRE(4 * width < (frost::SizeType{1} << kIdx) * 3);
    REQUIRE(width > 16);
    // The tolerance is 3 widths: 2.5 apart merge, 3.5 apart do not.
    const auto beam = [&](frost::SizeType inside, frost::SizeType outside) {
        return std::vector<frost::search::Giant>{
            sub_band_row(10000 + inside, 100.0, kIdx, width, 4),
            sub_band_row(50000 + outside, 100.0, kIdx, width, 4)};
    };
    auto first  = beam(0, 0);
    auto second = beam(5 * width / 2, 7 * width / 2);
    first.push_back(sub_band_row(100000, 100.0, kIdx, width));
    second.push_back(sub_band_row(150000, 100.0, kIdx, width));
    const auto dir = frost::test::unique_temp_dir("cli_coincide_wtsp");
    const auto res =
        run_frost(coincide_command(dir, {first, second}) + " --max-beams 1");
    INFO(res.output);
    REQUIRE(res.status == 0);
    // The pair inside the tolerance, the two outside it, the two lone rows.
    CHECK_THAT(res.output, ContainsSubstring("5 events (4 kept, 1 RFI)"));
}
