#include <algorithm>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>
#include <dmt/common/backend.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>
#include <toml++/toml.h>

#include <frost/common/version.hpp>
#include <frost/config/config.hpp>
#include <frost/dedisp/dedisp.hpp>
#include <frost/output/provenance.hpp>
#include <frost/pipeline/baseband.hpp>
#include <frost/pipeline/benchmark.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/pipeline/profile.hpp>
#include <frost/prepare/rfi.hpp>

namespace {

void set_log_level(int verbosity) {
    if (verbosity <= 0) {
        spdlog::set_level(spdlog::level::warn);
    } else if (verbosity == 1) {
        spdlog::set_level(spdlog::level::info);
    } else {
        spdlog::set_level(spdlog::level::debug);
    }
}

// `frost --version`: the release first, then what a bug report needs.
std::string version_text() {
    const auto& info = frost::build_info();
    // FROST_CPU_ARCH overrides native tuning (frostCompilerOptions.cmake).
    std::string_view arch = info.native_arch == "ON" ? "native" : "portable";
    if (!info.cpu_arch.empty()) {
        arch = info.cpu_arch;
    }
    const std::string_view gpu =
        info.gpu_toolchain.empty() ? "off" : info.gpu_toolchain;
    return fmt::format("frost {}\n"
                       "revision: {}\n"
                       "dmt: {}\n"
                       "psrio: {}\n"
                       "compiler: {}\n"
                       "build: {}, GPU {}, arch {}",
                       info.version, info.revision, info.dmt_revision,
                       info.psrio_revision, info.compiler, info.build_type, gpu,
                       arch);
}

// Merges a sigproc kill file into zap_chans (stored-order channels; --fswap
// reverses the delivered order that zap_chans index), so provenance records
// the effective channels.
void apply_kill_file(frost::config::PipelineConfig& cfg,
                     const std::string& kill_file,
                     frost::SizeType nchans) {
    if (kill_file.empty())
        return;
    const auto killed = frost::prepare::rfi::read_kill_file(kill_file, nchans);
    frost::SizeType count = 0;
    for (const auto& range : killed) {
        count += range.end - range.start + 1;
        cfg.rfi.zap_chans.push_back(
            cfg.input.fswap
                ? frost::prepare::rfi::ChannelRange{nchans - 1 - range.end,
                                                    nchans - 1 - range.start}
                : range);
    }
    spdlog::info("Kill file {}: {} of {} channels killed", kill_file, count,
                 nchans);
}

// What a beam reads, for messages: its files or its PSRDADA key.
std::string input_label(const frost::config::InputConfig& input) {
    return input.files.empty()
               ? "PSRDADA key " + input.dada_key
               : fmt::format("{}", fmt::join(input.files, ", "));
}

// Several beams of one observation in one process (--beam-files,
// --beam-dada-keys): one Pipeline per beam, each in <output-dir>/beam<k>.
int run_multibeam(frost::config::PipelineConfig cfg,
                  const std::vector<frost::config::InputConfig>& inputs,
                  const std::string& kill_file,
                  bool gulp_is_default,
                  const std::vector<std::string>& command_line) {
    std::vector<psrio::BlockSource> sources;
    sources.reserve(inputs.size());
    for (const auto& input : inputs)
        sources.push_back(frost::pipeline::open_input(input));
    std::vector<psrio::BlockSource*> ptrs;
    for (auto& source : sources)
        ptrs.push_back(&source);
    apply_kill_file(cfg, kill_file,
                    static_cast<frost::SizeType>(sources.front().nchans()));
    (void)frost::pipeline::resolve_search_capacity(cfg, sources.front());
    auto plan = frost::pipeline::plan_multibeam(cfg, ptrs, gulp_is_default);
    for (std::size_t k = 0; k < plan.configs.size(); ++k)
        plan.configs[k].input = inputs[k];
    const auto mib = [](frost::SizeType bytes) {
        return static_cast<double>(bytes) / 1048576.0;
    };
    spdlog::info("{} beams: memory {:.0f} MiB split into {:.0f} MiB per beam; "
                 "nsamps_gulp {}",
                 plan.configs.size(), mib(plan.pool_bytes),
                 mib(plan.share_bytes), plan.configs.front().nsamps_gulp);
    for (std::size_t k = 0; k < plan.checks.size(); ++k) {
        const auto& check = plan.checks[k];
        spdlog::info("Beam {}: estimated {} memory {:.1f} MiB{}{}", k + 1,
                     check.device_memory ? "device" : "host",
                     mib(check.estimate.total_bytes),
                     check.search_path.empty()
                         ? std::string()
                         : fmt::format(", FDMTBoxcar {} path, chunk {}",
                                       check.search_path, check.search_chunk),
                     check.host_exceeded ? " (host memory over 90%)" : "");
    }
    std::vector<frost::output::RunProvenancePlan> provenance;
    if (cfg.output.provenance) {
        provenance.reserve(plan.configs.size());
        for (std::size_t k = 0; k < plan.configs.size(); ++k) {
            // Record the threads this beam runs with, not the run's total.
            auto recorded            = plan.configs[k];
            recorded.dedisp.nthreads = plan.beam_threads;
            provenance.emplace_back(
                std::filesystem::path(plan.configs[k].output.output_dir) /
                    "run.toml",
                recorded, sources[k], command_line, &plan.checks[k]);
            provenance.back().execute("started", {});
        }
    }
    try {
        frost::pipeline::MultiBeamPipeline pipeline(plan.configs, ptrs);
        frost::SizeType total_read = 0;
        while (const auto nsamps_read = pipeline.execute())
            total_read += nsamps_read;
        if (total_read == 0)
            throw std::runtime_error("input contained no complete samples");
        for (frost::SizeType k = 0; k < pipeline.nbeams(); ++k) {
            fmt::print("frost: beam {}: searched {} samples from {}\n", k + 1,
                       pipeline.beam(k).nsamps_processed(),
                       input_label(inputs[k]));
        }
        auto cycles = std::vector<double>(pipeline.cycle_seconds().begin(),
                                          pipeline.cycle_seconds().end());
        const double gulp_s =
            static_cast<double>(plan.configs.front().nsamps_gulp) *
            sources.front().tsamp();
        if (!cycles.empty()) {
            const double first = cycles.front();
            std::vector<double> rest(cycles.begin() + 1, cycles.end());
            std::sort(rest.begin(), rest.end());
            fmt::print("frost: {} gulp cycles of {:.2f} s for {} beams: first "
                       "{:.3f} s; after it median {:.3f} s, max {:.3f} s\n",
                       cycles.size(), gulp_s, pipeline.nbeams(), first,
                       rest.empty() ? 0.0 : rest[rest.size() / 2],
                       rest.empty() ? 0.0 : rest.back());
        }
        for (frost::SizeType k = 0; k < pipeline.nbeams(); ++k) {
            if (!provenance.empty())
                provenance[k].execute("complete", pipeline.beam(k).profile());
            if (cfg.profile) {
                fmt::print("beam {}:\n{}", k + 1,
                           frost::pipeline::format_run_profile(
                               pipeline.beam(k).profile()));
            }
        }
    } catch (const std::exception& e) {
        for (auto& p : provenance) {
            try {
                p.execute("failed", {}, e.what());
            } catch (const std::exception& metadata_error) {
                spdlog::warn("Failed to update run provenance: {}",
                             metadata_error.what());
            }
        }
        throw;
    }
    return 0;
}

// `frost baseband`: one coherent search of one baseband stream.
int run_baseband(frost::config::PipelineConfig cfg,
                 const std::vector<std::string>& command_line) {
    cfg.validate_baseband();
    auto source = frost::pipeline::open_baseband_input(cfg.input, cfg.baseband);
    const auto label = input_label(cfg.input);
    std::optional<frost::output::RunProvenancePlan> provenance;
    try {
        frost::pipeline::BasebandPipeline pipeline(cfg, source);
        if (cfg.output.provenance) {
            provenance.emplace(std::filesystem::path(cfg.output.output_dir) /
                                   "run.toml",
                               cfg, source, pipeline.plan(), command_line);
            provenance->execute("started", {});
        }
        frost::SizeType total_read = 0;
        while (!pipeline.finished())
            total_read += pipeline.execute();
        if (total_read == 0)
            throw std::runtime_error("input contained no samples: " + label);
        fmt::print("frost: read {} raw sample(s) per subband in {} block(s) "
                   "and searched {} output sample(s) from {}\n",
                   total_read, pipeline.profile().gulps,
                   pipeline.nsamps_processed(), label);
        if (provenance)
            provenance->execute("complete", pipeline.profile());
        if (cfg.profile) {
            fmt::print("{}",
                       frost::pipeline::format_run_profile(pipeline.profile()));
        }
    } catch (const std::exception& e) {
        if (provenance) {
            try {
                provenance->execute("failed", {}, e.what());
            } catch (const std::exception& metadata_error) {
                spdlog::warn("Failed to update run provenance: {}",
                             metadata_error.what());
            }
        }
        throw;
    }
    return 0;
}

// Whether the TOML file at `path` (empty: none) sets the dotted `key`.
bool config_sets(const std::string& path, std::string_view key) {
    if (path.empty())
        return false;
    const auto doc = toml::parse_file(path);
    return doc.at_path(key).node() != nullptr;
}

} // namespace

int main(int argc, char** argv) {
    // Pass 1: pick up --config alone (if given), so its values become
    // the defaults that pass 2's CLI flags can then override.
    CLI::App config_pass{"frost"};
    config_pass.allow_extras();
    std::string config_path;
    config_pass.add_option("--config", config_path,
                           "Path to a TOML pipeline config file");
    try {
        config_pass.parse(argc, argv);
    } catch (const CLI::ParseError&) {
        // Ignore: pass 2 below will report real parse errors properly.
    }

    frost::config::PipelineConfig cfg;
    if (!config_path.empty()) {
        try {
            cfg = frost::config::PipelineConfig::from_toml(config_path);
        } catch (const std::exception& err) {
            fmt::print(stderr, "frost: error: --config {}: {}\n", config_path,
                       err.what());
            return 1;
        }
    }

    // Pass 2: full option set, seeded from `cfg` (struct defaults, or
    // pass 1's TOML-loaded values) so that any flag the user does not
    // pass on the command line keeps that value.
    CLI::App app{"frost - FDMT-accelerated Optimal Search for Radio "
                 "Transients"};
    app.set_version_flag("--version", version_text,
                         "Print version and build information and exit");
    app.add_option("--config", config_path,
                   "Path to a TOML pipeline config file");
    auto* file_opt =
        app.add_option("--file", cfg.input.files,
                       "Input file; repeat, or list several, for contiguous "
                       "files in time order: sigproc (.fil), search-mode "
                       "PSRFITS (.sf/.fits) or one Breakthrough Listen HDF5 "
                       "(.h5/.hdf5) filterbank")
            ->expected(1, -1);
    app.add_option("--psrfits-nbits", cfg.input.psrfits_nbits,
                   "Bits searched from PSRFITS: 8 requantises the calibrated "
                   "Stokes I (default), 32 keeps float32")
        ->check(CLI::IsMember({8, 32}));
    app.add_option("--psrfits-rescale-clip", cfg.input.psrfits_rescale_clip,
                   "Sigma clip of the 8-bit PSRFITS rescale statistics; 0 "
                   "uses the plain mean and variance (default)");
    app.add_option("--input-beam", cfg.input.beam,
                   "0-based beam index in a multi-beam HDF5 filterbank "
                   "(default 0). Ignored for sigproc and PSRDADA");
    std::vector<std::vector<std::string>> beam_files;
    auto* beam_files_opt =
        app.add_option("--beam-files", beam_files,
                       "One beam's input file(s); repeat once per beam to "
                       "search several beams of one observation in one "
                       "process (output in <output-dir>/beam<k>)")
            ->expected(1, -1)
            ->excludes(file_opt);
    auto* dada_opt =
        app.add_option("-k,--dada-key", cfg.input.dada_key,
                       "PSRDADA ring-buffer key (hex, optional 0x prefix)");
    std::vector<std::string> beam_dada_keys;
    auto* beam_dada_opt =
        app.add_option("--beam-dada-keys", beam_dada_keys,
                       "PSRDADA keys, one per beam, to search several beams "
                       "of one observation in one process (output in "
                       "<output-dir>/beam<k>)")
            ->expected(1, -1)
            ->excludes(file_opt)
            ->excludes(beam_files_opt)
            ->excludes(dada_opt);
    bool benchmark = false;
    app.add_flag("--benchmark", benchmark,
                 "Run the frozen synthetic benchmark and print its profile");
    app.add_option("--memory-mib", cfg.memory_limit_mib,
                   "Memory limit in MiB for the selected backend (RAM on CPU, "
                   "device memory on GPU); 0 automatic");
    app.add_option("--max-pending-candidates",
                   cfg.search.max_pending_candidates,
                   "Cross-gulp candidate capacity; 0 uses max-candidates "
                   "(exceeding it fails)");
    app.add_flag("--provenance,!--no-provenance", cfg.output.provenance,
                 "Write effective configuration and run metadata to run.toml");
    app.add_flag("--profile,!--no-profile", cfg.profile,
                 "Print the accumulated stage profile at the end of the run");
    app.add_flag("--async-io,!--no-async-io", cfg.async_io,
                 "Read the next gulp while the current one is searched");
    app.add_flag("--fswap,!--no-fswap", cfg.input.fswap,
                 "Reverse channel order for negative-DM searching");
    app.add_option("--output-dir", cfg.output.output_dir,
                   "Directory for the .cand output file(s)");
    app.add_option("--beam", cfg.output.beam,
                   "Override the 1-based beam number used in output naming");
    app.add_flag("--per-gulp-files,!--single-file", cfg.output.per_gulp_files,
                 "Write <utc>_<beam>.cand files, one per gulp");
    auto* gulp_opt = app.add_option("--nsamps-gulp", cfg.nsamps_gulp,
                                    "Number of samples to process per gulp");
    app.add_option("--baseline-length", cfg.baseline_length,
                   "Baseline-smoothing window length (seconds)");
    // CLI11 resets a bound integer flag to 0 when it is absent, which would
    // overwrite a TOML `verbosity`; count into a local and apply it only
    // when -v was given.
    int verbose_count = 0;
    app.add_flag("-v,--verbose", verbose_count,
                 "Increase verbosity (-v per-gulp info, -vv stage timings)");

    auto& rfi = cfg.rfi;
    app.add_flag("--clean-broad,!--no-clean-broad", rfi.broad.enabled,
                 "Broad-band (zero-DM time-sample) RFI excision");
    app.add_flag("--clean-narrow,!--no-clean-narrow", rfi.narrow.enabled,
                 "Narrow-band (per-cell) RFI excision");
    float rfi_tol     = rfi.narrow.threshold;
    auto* rfi_tol_opt = app.add_option(
        "--rfi-tol", rfi_tol, "Narrow- and broad-band RFI threshold (sigma)");
    app.add_option("--rfi-broad-boxcar-max", rfi.broad.boxcar_max,
                   "Widest zero-DM boxcar the broad-band cleaner zaps");
    std::vector<std::pair<frost::SizeType, frost::SizeType>> zap_chans;
    app.add_option("--zap-chans", zap_chans,
                   "Zap channels START..END (inclusive); repeatable")
        ->allow_extra_args(false);
    std::string kill_file;
    app.add_option("--kill-file", kill_file,
                   "Channel kill file: one 1 (keep) or 0 (kill) per line, one "
                   "line per channel in the file's stored order (# comments "
                   "allowed); must list exactly nchans channels")
        ->check(CLI::ExistingFile);
    std::vector<std::pair<double, double>> zap_freqs;
    app.add_option("--zap-freqs", zap_freqs,
                   "Zap channels within LO..HI MHz (inclusive); repeatable")
        ->allow_extra_args(false);
    std::string fill_str = frost::config::to_string(rfi.fill);
    app.add_option("--rfi-fill", fill_str,
                   "Replacement for flagged samples (neighbour|mean|noise)")
        ->check(CLI::IsMember({"neighbour", "mean", "noise"}));
    app.add_option("--rfi-seed", rfi.seed, "Seed for random RFI replacement");
    std::string zero_dm_str = frost::config::to_string(rfi.zero_dm);
    app.add_option("--rfi-zero-dm", zero_dm_str,
                   "Zero-DM filter (off|subtract|zdot|poly)")
        ->check(CLI::IsMember({"off", "subtract", "zdot", "poly"}));
    app.add_option("--rfi-zero-dm-degree", rfi.zero_dm_degree,
                   "Polynomial degree in frequency of --rfi-zero-dm poly");
    app.add_flag("--rfi-equalize,!--no-rfi-equalize", rfi.equalize,
                 "Rewrite every channel to a common level and rms");
    app.add_flag("--rfi-dropout,!--no-rfi-dropout", rfi.dropout.enabled,
                 "Flag dropped/blanked time samples");
    app.add_flag("--rfi-moments,!--no-rfi-moments", rfi.moments.enabled,
                 "Mask channels with outlying mean/std/skewness/kurtosis/"
                 "autocorrelation");
    app.add_flag("--rfi-iqrm,!--no-rfi-iqrm", rfi.iqrm.enabled,
                 "Mask channels flagged by IQRM on their standard deviation");
    app.add_option("--rfi-mask-grow", rfi.mask_grow,
                   "Widen moments/IQRM channel masks by N channels each side");
    app.add_flag("--rfi-kadane-channel,!--no-rfi-kadane-channel",
                 rfi.kadane_channel.enabled,
                 "Flag long-lived runs along time in each channel (Kadane)");
    app.add_flag("--rfi-kadane-spectrum,!--no-rfi-kadane-spectrum",
                 rfi.kadane_spectrum.enabled,
                 "Flag wide runs across frequency in each spectrum (Kadane)");

    std::string device_name{dmt::to_string(cfg.dedisp.device)};
    app.add_option("--device,--dedisp-backend", device_name,
                   "Execution backend (cpu|cuda|hip). --dedisp-backend "
                   "is an alias of --device");
    app.add_option("--nthreads", cfg.dedisp.nthreads,
                   "OpenMP threads on CPU (default 1; overrides "
                   "OMP_NUM_THREADS; ignored and fixed to 1 on cuda/hip)");
    app.add_option("--device-id", cfg.dedisp.device_id,
                   "GPU ordinal passed to cuda or hip (default 0; ignored "
                   "on cpu)");
    app.add_option("--dm-min", cfg.dedisp.dm_min, "Minimum DM to search");
    app.add_option("--dm-max", cfg.dedisp.dm_max, "Maximum DM to search");
    auto* dm_tol_opt = app.add_option(
        "--dm-tol", cfg.dedisp.dm_tol,
        "Smear tolerance factor between DM trials (Levin spacing); used "
        "only with --dm-max-snr-loss 0");
    app.add_option("--dm-pulse-width", cfg.dedisp.dm_pulse_width,
                   "Expected intrinsic pulse width (microseconds)");
    app.add_option("--dm-max-snr-loss", cfg.dedisp.dm_max_snr_loss,
                   "Space DM trials by dmt's S/N-loss rule: the largest "
                   "fractional S/N loss between two trials, in (0, 1) "
                   "(default 0.1). 0 spaces them by --dm-tol instead");
    std::string coherent_dm;
    auto* coherent_opt = app.add_option(
        "--coherent-dm", coherent_dm,
        "DM the channels were coherently dedispersed to, or 'auto' to read "
        "it from the input (PSRFITS CHAN_DM, sigproc refdm). Default 0");
    app.add_option("--subband-max-snr-loss", cfg.dedisp.subband_max_snr_loss,
                   "Search only the sub-band DM trials needed at this "
                   "fractional S/N loss, in (0, 1); 0 (default) searches "
                   "every sub-band trial");
    int dm_nbits = frost::is_floating(cfg.dedisp.dm_dtype)
                       ? 32
                       : frost::bits_of(cfg.dedisp.dm_dtype);
    app.add_option(
           "--dm-nbits", dm_nbits,
           "Bits per dedispersed sample; FDMT writes float32, so only 32 "
           "is accepted")
        ->check(CLI::IsMember({8, 16, 32}));

    app.add_option("--boxcar-max", cfg.search.boxcar_max,
                   "Maximum boxcar width to convolve with");
    app.add_option("--wtsp", cfg.search.wtsp,
                   "Boxcar width spacing (>=1). 2 doubles, 1 is every "
                   "integer, 1.5 is geometric");
    app.add_flag("--trapezoid,!--no-trapezoid", cfg.search.use_trapezoid,
                 "Search widths >= 3 with trapezoids (half-weight edges) "
                 "instead of boxcars");
    std::string peak_mode = frost::config::to_string(cfg.search.peak_mode);
    app.add_option("--peak-mode", peak_mode,
                   "Peak reduction (per_width|across_widths|all)")
        ->check(CLI::IsMember({"per_width", "across_widths", "all"}));
    app.add_option("--max-candidates", cfg.search.max_candidates,
                   "Candidate capacity per engine call");
    app.add_option("--max-cands-per-dm", cfg.search.max_cands_per_dm,
                   "Candidate capacity per plane and DM");
    std::string overflow_policy =
        frost::config::to_string(cfg.search.overflow_policy);
    app.add_option("--overflow-policy", overflow_policy,
                   "Detections kept when a capacity is reached: drop_new "
                   "(the first ones) or keep_brightest (the brightest; needs "
                   "--max-cands-per-dm <= 1024)")
        ->check(CLI::IsMember({"drop_new", "keep_brightest"}));
    app.add_option("--detect-thresh", cfg.search.detect_thresh,
                   "Detection threshold (std. dev.)");
    app.add_option("--cand-sep-time", cfg.search.cand_sep_time,
                   "Min candidate separation in time (samples)");
    app.add_option("--cand-sep-filter", cfg.search.cand_sep_filter,
                   "Min candidate separation in filter index");
    app.add_option("--cand-sep-dm", cfg.search.cand_sep_dm,
                   "Max candidate separation in DM trials");
    app.add_option("--cand-sep-dm-smear", cfg.search.cand_sep_dm_smear,
                   "Beyond adjacent trials, cluster only within this many "
                   "boxcar widths of dispersive smearing in DM "
                   "(0 = trial count only)")
        ->check(CLI::NonNegativeNumber);
    app.add_option("--max-giant-rate", cfg.search.max_giant_rate,
                   "Max allowed giants per minute (<=0 disables)");
    std::string subband_dedup_str =
        cfg.search.subband_dedup == frost::search::SubbandDedupMode::kSeeded
            ? "seeded"
            : "transitive";
    auto* subband_dedup_opt =
        app.add_option(
               "--subband-dedup", subband_dedup_str,
               "How sub-band dedup groups matches: transitive (a nested "
               "row may join two wide rows, absorbing DM wings) or "
               "seeded (each row joins one group; no bridging)")
            ->check(CLI::IsMember({"transitive", "seeded"}));
    std::string cluster_mode_str =
        cfg.search.cluster_mode == frost::search::ClusterMode::kSeeded
            ? "seeded"
            : "chain";
    app.add_option("--cluster-mode", cluster_mode_str,
                   "Clustering within each FDMT plane: chain (friends-of-"
                   "friends) or seeded (the brightest detection takes those "
                   "within the tolerances of it; no chaining, so the pulses "
                   "of a bright periodic source stay apart; selects "
                   "--subband-dedup seeded unless given)")
        ->check(CLI::IsMember({"chain", "seeded"}));
    app.add_flag("--cluster,!--no-cluster", cfg.search.cluster,
                 "Cluster before writing: friends-of-friends within each "
                 "FDMT plane, then deduplicate nested sub-bands on the "
                 "DM curve. --no-cluster writes every detection");
    int subband_levels = static_cast<int>(cfg.search.subband_levels);
    app.add_option("--subband-levels", subband_levels,
                   "FDMT sub-band search depth d: every depth k <= d, "
                   "each with 2^k bands and 2^k - 1 staggered bands "
                   "(1: 4 planes, 2: 11, 3: 26, 4: 57)")
        ->check(CLI::Range(
            0,
            static_cast<int>(frost::config::SearchConfig::kMaxSubbandLevels)));
    app.add_option("--waterfall-nbits", cfg.search.waterfall_nbits,
                   "Bits per sample of the calibrated waterfall FDMT "
                   "searches: 32 float (default), or 8 (128 + 8 codes per "
                   "sigma, clipped): a quarter of the memory")
        ->check(CLI::IsMember({8, 32}));

    // `frost baseband`: coherent search of raw voltages. Its options are its
    // own, so intensity-only options never reach it; the ones both modes
    // share bind the same settings as above.
    auto* bb = app.add_subcommand(
        "baseband",
        "Coherent search of raw baseband voltages (GUPPI RAW) with CohFDMT");
    bb->add_option("--config", config_path,
                   "Path to a TOML pipeline config file ([baseband] table)");
    auto* bb_file_opt =
        bb->add_option("--file", cfg.input.files,
                       "GUPPI RAW files of one scan: every bank's files, in "
                       "any order (banks are joined in frequency and time)")
            ->expected(1, -1);
    std::string sideband_str;
    bb->add_option("--sideband", sideband_str,
                   "Sideband of the recorded subbands (upper|lower); "
                   "required, as headers do not record it (GBT "
                   "Breakthrough Listen: lower)")
        ->check(CLI::IsMember({"upper", "lower"}));
    std::vector<double> freq_range;
    bb->add_option("--freq-range", freq_range,
                   "Search only subbands whose centre lies in LO HI MHz")
        ->expected(2);
    bb->add_option("--tsamp", cfg.baseband.tsamp,
                   "Target time resolution in microseconds (required); "
                   "rounded to n_p subband samples, giving n_p channels "
                   "per subband");
    bb->add_option("--dm-min", cfg.dedisp.dm_min, "Minimum DM to search");
    bb->add_option("--dm-max", cfg.dedisp.dm_max, "Maximum DM to search");
    bb->add_option("--zap-freqs", zap_freqs,
                   "Remove LO..HI MHz from every block (inclusive); "
                   "repeatable")
        ->allow_extra_args(false);
    bb->add_option("--baseline-length", cfg.baseline_length,
                   "RFI view bandpass baseline window in seconds");
    bool bb_clean_broad      = rfi.broad.enabled;
    auto* bb_clean_broad_opt = bb->add_flag(
        "--clean-broad,!--no-clean-broad", bb_clean_broad,
        "Broad-band (zero-DM time-sample) RFI excision on the view");
    float bb_rfi_tol = rfi.broad.threshold;
    auto* bb_rfi_tol_opt =
        bb->add_option("--rfi-tol", bb_rfi_tol,
                       "Broad-band RFI threshold on the view (sigma)");
    bb->add_option("--rfi-broad-boxcar-max", rfi.broad.boxcar_max,
                   "Widest zero-DM boxcar the broad-band cleaner flags");
    bool bb_dropout = rfi.dropout.enabled;
    auto* bb_dropout_opt =
        bb->add_flag("--rfi-dropout,!--no-rfi-dropout", bb_dropout,
                     "Flag dropped/blanked time samples");
    bool bb_moments = true;
    auto* bb_moments_opt =
        bb->add_flag("--rfi-moments,!--no-rfi-moments", bb_moments,
                     "Mask channels with outlying mean/std/skewness/kurtosis/"
                     "autocorrelation (on by default in baseband)");
    bool bb_iqrm      = true;
    auto* bb_iqrm_opt = bb->add_flag(
        "--rfi-iqrm,!--no-rfi-iqrm", bb_iqrm,
        "Mask channels flagged by IQRM on their standard deviation "
        "(on by default in baseband)");
    bb->add_option("--rfi-mask-grow", rfi.mask_grow,
                   "Widen moments/IQRM channel masks by N channels each side");
    bool bb_kadane_spectrum      = rfi.kadane_spectrum.enabled;
    auto* bb_kadane_spectrum_opt = bb->add_flag(
        "--rfi-kadane-spectrum,!--no-rfi-kadane-spectrum", bb_kadane_spectrum,
        "Flag whole-band runs across frequency in each view spectrum (Kadane)");
    bb->add_option("--device", device_name, "Execution backend (cpu|cuda|hip)");
    bb->add_option("--nthreads", cfg.dedisp.nthreads,
                   "OpenMP threads on CPU (default 1; overrides "
                   "OMP_NUM_THREADS; ignored and fixed to 1 on cuda/hip)");
    bb->add_option("--device-id", cfg.dedisp.device_id,
                   "GPU ordinal passed to cuda or hip (default 0; ignored "
                   "on cpu)");
    bb->add_option("--memory-mib", cfg.memory_limit_mib,
                   "Memory limit in MiB for the selected backend (RAM on CPU, "
                   "device memory on GPU); 0 automatic");
    auto* bb_boxcar_opt =
        bb->add_option("--boxcar-max", cfg.search.boxcar_max,
                       fmt::format("Maximum boxcar width (output samples); "
                                   "default {}",
                                   frost::config::kBasebandBoxcarMax));
    bb->add_option("--wtsp", cfg.search.wtsp,
                   "Boxcar width spacing (>=1). 2 doubles, 1 is every "
                   "integer, 1.5 is geometric");
    bb->add_option("--peak-mode", peak_mode,
                   "Peak reduction (per_width|across_widths|all)")
        ->check(CLI::IsMember({"per_width", "across_widths", "all"}));
    bb->add_option("--detect-thresh", cfg.search.detect_thresh,
                   "Detection threshold (std. dev.)");
    bb->add_option("--max-candidates", cfg.search.max_candidates,
                   "Candidate capacity per block");
    bb->add_option("--max-cands-per-dm", cfg.search.max_cands_per_dm,
                   "Candidate capacity per DM trial and block");
    bb->add_option("--overflow-policy", overflow_policy,
                   "Detections kept when a capacity is reached: drop_new "
                   "(the first ones) or keep_brightest (the brightest; needs "
                   "--max-cands-per-dm <= 1024)")
        ->check(CLI::IsMember({"drop_new", "keep_brightest"}));
    bb->add_option("--max-pending-candidates",
                   cfg.search.max_pending_candidates,
                   "Cross-block candidate capacity; 0 uses max-candidates "
                   "(exceeding it fails)");
    bb->add_option("--cand-sep-time", cfg.search.cand_sep_time,
                   "Min candidate separation in time (samples)");
    bb->add_option("--cand-sep-filter", cfg.search.cand_sep_filter,
                   "Min candidate separation in filter index");
    bb->add_option("--cand-sep-dm", cfg.search.cand_sep_dm,
                   "Max candidate separation in DM trials");
    bb->add_option("--cand-sep-dm-smear", cfg.search.cand_sep_dm_smear,
                   "Beyond adjacent trials, cluster only within this many "
                   "boxcar widths of dispersive smearing in DM "
                   "(0 = trial count only)")
        ->check(CLI::NonNegativeNumber);
    bb->add_option("--max-giant-rate", cfg.search.max_giant_rate,
                   "Max allowed giants per minute (<=0 disables)");
    bb->add_option("--cluster-mode", cluster_mode_str,
                   "Clustering: chain (friends-of-friends) or seeded (the "
                   "brightest detection takes those within the tolerances "
                   "of it; no chaining)")
        ->check(CLI::IsMember({"chain", "seeded"}));
    // Flags bound to a variable the main app also binds would be reset by
    // CLI11 when absent here: count into locals, applied below if given.
    bool bb_cluster = cfg.search.cluster;
    auto* bb_cluster_opt =
        bb->add_flag("--cluster,!--no-cluster", bb_cluster,
                     "Cluster before writing (friends-of-friends); "
                     "--no-cluster writes every detection");
    bb->add_option("--output-dir", cfg.output.output_dir,
                   "Directory for the .cand output file");
    bool bb_provenance      = cfg.output.provenance;
    auto* bb_provenance_opt = bb->add_flag(
        "--provenance,!--no-provenance", bb_provenance,
        "Write effective configuration and run metadata to run.toml");
    bool bb_profile      = cfg.profile;
    auto* bb_profile_opt = bb->add_flag(
        "--profile,!--no-profile", bb_profile,
        "Print the accumulated stage profile at the end of the run");
    bool bb_async_io      = cfg.async_io;
    auto* bb_async_io_opt = bb->add_flag(
        "--async-io,!--no-async-io", bb_async_io,
        "Read the next baseband chunk in a background thread while searching");
    int bb_verbose_count = 0;
    bb->add_flag("-v,--verbose", bb_verbose_count,
                 "Increase verbosity (-v per-block info, -vv debug)");

    CLI11_PARSE(app, argc, argv);
    const bool baseband_mode = bb->parsed();
    if (baseband_mode) {
        // Options before `baseband` belong to the intensity search.
        for (const auto* opt : app.get_options()) {
            if (opt->count() > 0 && opt->get_name() != "--config") {
                fmt::print(stderr,
                           "frost: error: {} is not a `frost baseband` "
                           "option (options go after `baseband`)\n",
                           opt->get_name());
                return 1;
            }
        }
        if (!sideband_str.empty()) {
            cfg.baseband.sideband =
                frost::config::sideband_from_string(sideband_str);
        }
        if (!freq_range.empty()) {
            cfg.baseband.freq_range = frost::prepare::rfi::FrequencyRange{
                freq_range[0], freq_range[1]};
        }
        if (bb_file_opt->count() > 0)
            cfg.input.dada_key.clear();
        if (bb_cluster_opt->count() > 0)
            cfg.search.cluster = bb_cluster;
        if (bb_provenance_opt->count() > 0)
            cfg.output.provenance = bb_provenance;
        if (bb_profile_opt->count() > 0)
            cfg.profile = bb_profile;
        if (bb_async_io_opt->count() > 0)
            cfg.async_io = bb_async_io;
        if (bb_clean_broad_opt->count() > 0)
            cfg.rfi.broad.enabled = bb_clean_broad;
        if (bb_rfi_tol_opt->count() > 0)
            cfg.rfi.broad.threshold = bb_rfi_tol;
        if (bb_dropout_opt->count() > 0)
            cfg.rfi.dropout.enabled = bb_dropout;
        if (bb_kadane_spectrum_opt->count() > 0)
            cfg.rfi.kadane_spectrum.enabled = bb_kadane_spectrum;
        verbose_count = bb_verbose_count;
        // Baseband defaults where neither the CLI nor the configuration file
        // sets them.
        if (bb_boxcar_opt->count() == 0 &&
            !config_sets(config_path, "search.boxcar_max")) {
            cfg.search.boxcar_max = frost::config::kBasebandBoxcarMax;
        }
        if (bb_moments_opt->count() > 0) {
            cfg.rfi.moments.enabled = bb_moments;
        } else if (!config_sets(config_path, "rfi.moments.enabled")) {
            cfg.rfi.moments.enabled = true;
        }
        if (bb_iqrm_opt->count() > 0) {
            cfg.rfi.iqrm.enabled = bb_iqrm;
        } else if (!config_sets(config_path, "rfi.iqrm.enabled")) {
            cfg.rfi.iqrm.enabled = true;
        }
    }
    // An input given on the command line replaces the other kind of input
    // a --config file may have set; naming both on the command line stays
    // an error below.
    if (beam_files_opt->count() > 0) {
        // Beam 1's input stands for the input in validation and logs; each
        // beam opens its own.
        cfg.input.files = beam_files.front();
        if (dada_opt->count() == 0)
            cfg.input.dada_key.clear();
    } else if (beam_dada_opt->count() > 0) {
        cfg.input.dada_key = beam_dada_keys.front();
        cfg.input.files.clear();
    } else if (file_opt->count() > 0 && dada_opt->count() == 0) {
        cfg.input.dada_key.clear();
    } else if (dada_opt->count() > 0 && file_opt->count() == 0) {
        cfg.input.files.clear();
    }
    if (verbose_count > 0) {
        cfg.verbosity = verbose_count;
    }
    cfg.search.subband_levels = static_cast<frost::SizeType>(subband_levels);
    cfg.search.peak_mode      = frost::config::peak_mode_from_string(peak_mode);
    cfg.search.overflow_policy =
        frost::config::overflow_policy_from_string(overflow_policy);
    cfg.search.cluster_mode = cluster_mode_str == "seeded"
                                  ? frost::search::ClusterMode::kSeeded
                                  : frost::search::ClusterMode::kChain;
    // Seeded clustering needs the seeded sub-band dedup (a transitive dedup
    // re-joins the events it keeps apart): select it unless given. A
    // baseband search has no sub-bands.
    if (!baseband_mode &&
        cfg.search.cluster_mode == frost::search::ClusterMode::kSeeded &&
        subband_dedup_opt->count() == 0) {
        subband_dedup_str = "seeded";
    }
    cfg.search.subband_dedup =
        subband_dedup_str == "seeded"
            ? frost::search::SubbandDedupMode::kSeeded
            : frost::search::SubbandDedupMode::kTransitive;
    try {
        cfg.dedisp.device = dmt::parse_backend(device_name);
    } catch (const std::invalid_argument& err) {
        fmt::print(stderr, "frost: error: {}\n", err.what());
        return 1;
    }
    if (cfg.dedisp.nthreads < 1) {
        fmt::print(stderr, "frost: error: --nthreads must be >= 1\n");
        return 1;
    }
    if (cfg.dedisp.device_id < 0) {
        fmt::print(stderr, "frost: error: --device-id must be >= 0\n");
        return 1;
    }
    if (coherent_opt->count() > 0) {
        if (coherent_dm == "auto") {
            cfg.dedisp.coherent_dm.reset();
        } else {
            try {
                std::size_t used       = 0;
                cfg.dedisp.coherent_dm = std::stof(coherent_dm, &used);
                if (used != coherent_dm.size())
                    throw std::invalid_argument(coherent_dm);
            } catch (const std::exception&) {
                fmt::print(stderr,
                           "frost: error: --coherent-dm must be a number or "
                           "'auto', not '{}'\n",
                           coherent_dm);
                return 1;
            }
        }
    }
    if (dm_tol_opt->count() > 0 && cfg.dedisp.dm_max_snr_loss != 0.0F) {
        fmt::print(stderr,
                   "frost: warning: --dm-tol has no effect while "
                   "--dm-max-snr-loss is {} (dmt's grid); pass "
                   "--dm-max-snr-loss 0 to space trials by --dm-tol\n",
                   cfg.dedisp.dm_max_snr_loss);
    }
    cfg.dedisp.dm_dtype = frost::config::dm_dtype_from_nbits(dm_nbits);
    if (dm_nbits != 32) {
        fmt::print(stderr, "frost: error: FDMT writes float32 DM-time samples; "
                           "--dm-nbits must be 32\n");
        return 1;
    }
    for (const auto& [start, end] : zap_chans) {
        if (end < start) {
            fmt::print(stderr, "frost: error: --zap-chans {} {}: END < START\n",
                       start, end);
            return 1;
        }
        cfg.rfi.zap_chans.push_back({start, end});
    }
    for (const auto& [lo, hi] : zap_freqs) {
        if (hi < lo) {
            fmt::print(stderr, "frost: error: --zap-freqs {} {}: HI < LO\n", lo,
                       hi);
            return 1;
        }
        cfg.rfi.zap_freqs.push_back({lo, hi});
    }
    if (rfi_tol_opt->count() > 0) {
        rfi.narrow.threshold = rfi_tol;
        rfi.broad.threshold  = rfi_tol;
    }
    rfi.fill    = frost::config::fill_mode_from_string(fill_str);
    rfi.zero_dm = frost::config::zero_dm_from_string(zero_dm_str);

    const bool have_file = !cfg.input.files.empty();
    const bool have_dada = !cfg.input.dada_key.empty();
    const int n_sources =
        (have_file ? 1 : 0) + (have_dada ? 1 : 0) + (benchmark ? 1 : 0);
    if (!baseband_mode && n_sources != 1) {
        fmt::print(stderr, "frost: error: pass exactly one of --file, "
                           "--beam-files, --dada-key, --beam-dada-keys, or "
                           "--benchmark\n");
        return 1;
    }

    std::optional<frost::output::RunProvenancePlan> provenance;
    std::vector<std::string> command_line;
    for (int i = 0; i < argc; ++i)
        command_line.emplace_back(argv[i]);
    try {
        set_log_level(cfg.verbosity);
        if (cfg.dedisp.device != dmt::Backend::kCPU &&
            cfg.dedisp.nthreads > 1) {
            spdlog::warn("Backend {} ignores nthreads ({}); using 1 host "
                         "thread",
                         dmt::to_string(cfg.dedisp.device),
                         cfg.dedisp.nthreads);
            cfg.dedisp.nthreads = 1;
        }
        if (baseband_mode)
            return run_baseband(cfg, command_line);
        if (benchmark) {
            fmt::print(stderr, "frost: running the frozen benchmark\n");
            const auto report = frost::pipeline::run_benchmark(cfg);
            fmt::print("{}", report.text);
            return 0;
        }
        cfg.validate();
        const bool gulp_is_default =
            gulp_opt->count() == 0 &&
            cfg.nsamps_gulp == frost::config::PipelineConfig{}.nsamps_gulp;
        if (beam_files_opt->count() > 0 || beam_dada_opt->count() > 0) {
            std::vector<frost::config::InputConfig> inputs;
            for (const auto& files : beam_files) {
                inputs.push_back(cfg.input);
                inputs.back().files = files;
                inputs.back().dada_key.clear();
            }
            for (const auto& key : beam_dada_keys) {
                inputs.push_back(cfg.input);
                inputs.back().files.clear();
                inputs.back().dada_key = key;
                (void)frost::config::parse_dada_key(key);
            }
            return run_multibeam(cfg, inputs, kill_file, gulp_is_default,
                                 command_line);
        }

        auto source = frost::pipeline::open_input(cfg.input);
        apply_kill_file(cfg, kill_file,
                        static_cast<frost::SizeType>(source.nchans()));
        {
            const auto requested = cfg.search.max_candidates;
            const auto capacity =
                frost::pipeline::resolve_search_capacity(cfg, source);
            if (capacity != requested) {
                spdlog::info(
                    "Sub-band search: global candidate capacity {} (the DM "
                    "rows of {} planes x {} per DM), so no plane's brightest "
                    "detections are dropped globally",
                    capacity,
                    frost::pipeline::subband_plane_count(
                        cfg.search.subband_levels),
                    cfg.search.max_cands_per_dm);
            }
        }
        frost::pipeline::MemoryCheck memory;
        {
            // The default gulp (262144 samples) needs tens of GB at
            // wideband channel counts: fit it to the machine, or refuse
            // clearly, instead of being OOM-killed with no message.
            memory =
                frost::pipeline::check_memory(cfg, source, gulp_is_default);
            const auto gib = [](frost::SizeType bytes) {
                return static_cast<double>(bytes) / 1073741824.0;
            };
            if (memory.subband_floor) {
                spdlog::info("Sub-band search: nsamps_gulp {} (the shortest "
                             "the dispersion delay allows) instead of {}; set "
                             "--nsamps-gulp for a longer, slightly faster one",
                             cfg.nsamps_gulp, memory.gulp_requested);
            }
            if (memory.lowered) {
                spdlog::warn(
                    "Default nsamps_gulp {} does not fit; using {} ({} memory "
                    "{:.1f} of {:.1f} GiB available{}; set --nsamps-gulp to "
                    "choose)",
                    memory.gulp_requested, memory.gulp_used,
                    memory.device_memory ? "device" : "host",
                    gib(memory.estimate.total_bytes),
                    gib(memory.available_bytes),
                    memory.device_memory
                        ? fmt::format(", host memory {:.1f} of {:.1f} GiB",
                                      gib(memory.host_estimate.total_bytes),
                                      gib(memory.host_available_bytes))
                        : std::string());
            }
            if (memory.host_exceeded) {
                spdlog::warn(
                    "Estimated host memory {:.1f} GiB at nsamps_gulp {} is "
                    "over 90% of the {:.1f} GiB available (input {:.1f}, host "
                    "RFI {:.1f} GiB); the job may be killed. A shorter "
                    "--nsamps-gulp needs less",
                    gib(memory.host_estimate.total_bytes), memory.gulp_used,
                    gib(memory.host_available_bytes),
                    gib(memory.host_estimate.input_bytes),
                    gib(memory.host_estimate.rfi_bytes));
            }
            spdlog::info(
                "Memory components (MiB): input {:.1f}, RFI {:.1f}, "
                "FDMT/search {:.1f}, postprocess {:.1f}, reserve {:.1f}",
                memory.estimate.input_bytes / 1048576.0,
                memory.estimate.rfi_bytes / 1048576.0,
                memory.estimate.fdmt_bytes / 1048576.0,
                memory.estimate.postprocess_bytes / 1048576.0,
                memory.estimate.reserve_bytes / 1048576.0);
            spdlog::info("Estimated {} memory {:.2f} GiB (nsamps_gulp {})",
                         memory.device_memory ? "device" : "host",
                         static_cast<double>(memory.estimate.total_bytes) /
                             1073741824.0,
                         cfg.nsamps_gulp);
            if (memory.device_memory) {
                spdlog::info(
                    "Estimated host memory {:.2f} GiB of {:.2f} GiB available "
                    "(input {:.1f}, host RFI {:.1f}, plan and candidates "
                    "{:.1f}, postprocess {:.1f} MiB)",
                    static_cast<double>(memory.host_estimate.total_bytes) /
                        1073741824.0,
                    static_cast<double>(memory.host_available_bytes) /
                        1073741824.0,
                    memory.host_estimate.input_bytes / 1048576.0,
                    memory.host_estimate.rfi_bytes / 1048576.0,
                    memory.host_estimate.fdmt_bytes / 1048576.0,
                    memory.host_estimate.postprocess_bytes / 1048576.0);
            }
        }
        if (!memory.search_path.empty()) {
            spdlog::info(
                "FDMTBoxcar plan: {} path, chunk {} samples, "
                "search latency {} samples ({:.2f} s)",
                memory.search_path, memory.search_chunk, memory.search_latency,
                static_cast<double>(memory.search_latency) * source.tsamp());
        }
        if (cfg.verbosity >= 1) {
            // A few seconds on wide bands: only when asked for (-v).
            try {
                const auto minimum =
                    frost::pipeline::minimum_memory(cfg, source);
                spdlog::info(
                    "Smallest --memory-mib for nsamps_gulp {}: {} (frost "
                    "{:.1f} MiB, FDMTBoxcar {:.1f} MiB, {} path, chunk {})",
                    cfg.nsamps_gulp, minimum.memory_mib,
                    static_cast<double>(minimum.owned_bytes) / 1048576.0,
                    static_cast<double>(minimum.engine_bytes) / 1048576.0,
                    minimum.search_path, minimum.search_chunk);
            } catch (const std::exception& e) {
                spdlog::info("Smallest --memory-mib not available: {}",
                             e.what());
            }
        }
        // A component budget is computed without constructing an FDMT engine.
        const std::string label =
            have_file ? fmt::format("{}", fmt::join(cfg.input.files, ", "))
                      : cfg.input.dada_key;
        if (cfg.output.provenance) {
            provenance.emplace(std::filesystem::path(cfg.output.output_dir) /
                                   "run.toml",
                               cfg, source, command_line, &memory);
            provenance->execute("started", {});
        }
        frost::pipeline::Pipeline pipeline(cfg, source);

        frost::SizeType total_read = 0;
        frost::SizeType gulp_count = 0;
        while (const auto nsamps_read = pipeline.execute()) {
            total_read += nsamps_read;
            ++gulp_count;
        }
        if (total_read == 0) {
            // A header with no complete sample row (truncated file) or a
            // ring that closed at once is a failed run, not an empty search.
            throw std::runtime_error("input contained no complete samples: " +
                                     label);
        }
        fmt::print("frost: read {} sample(s) in {} gulp(s) and searched {} "
                   "from {}\n",
                   total_read, gulp_count, pipeline.nsamps_processed(), label);
        if (provenance)
            provenance->execute("complete", pipeline.profile());
        if (cfg.profile) {
            fmt::print("{}",
                       frost::pipeline::format_run_profile(pipeline.profile()));
        }
    } catch (const std::exception& e) {
        if (provenance) {
            try {
                provenance->execute("failed", {}, e.what());
            } catch (const std::exception& metadata_error) {
                spdlog::warn("Failed to update run provenance: {}",
                             metadata_error.what());
            }
        }
        fmt::print(stderr, "frost: error: {}\n", e.what());
        return 1;
    }
    return 0;
}
