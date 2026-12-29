#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>
#include <dmt/common/backend.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>
#include <toml++/toml.h>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>
#include <frost/common/version.hpp>
#include <frost/output/cand_writer.hpp>
#include <frost/output/cutout.hpp>
#include <frost/output/provenance.hpp>
#include <frost/pipeline/baseband.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/pipeline/profile.hpp>
#include <frost/prepare/rfi.hpp>
#include <frost/search/coincide.hpp>

#include "report.hpp"

namespace {

double mib(frost::SizeType bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

double gib(frost::SizeType bytes) {
    return static_cast<double>(bytes) / 1073741824.0;
}

void record_failed_provenance(frost::output::RunProvenancePlan& p,
                              std::string_view message) {
    try {
        p.execute("failed", {}, message);
    } catch (const std::exception& metadata_error) {
        spdlog::warn("Failed to update run provenance: {}",
                     metadata_error.what());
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

// Merges a sigproc kill file into zap_chans, so provenance records the
// effective channels.
void apply_kill_file(frost::config::PipelineConfig& cfg,
                     const std::string& kill_file,
                     frost::SizeType nchans) {
    if (kill_file.empty()) {
        return;
    }
    const auto killed = frost::prepare::rfi::read_kill_file(kill_file, nchans);
    frost::SizeType count = 0;
    for (const auto& range : killed) {
        count += range.end - range.start + 1;
        cfg.rfi.zap_chans.push_back(range);
    }
    spdlog::info("Kill file {}: {} of {} channels killed", kill_file, count,
                 nchans);
}

// How long a gulp of every beam took, against the data it holds: a real-time
// search needs the largest below the gulp.
void log_cycles(std::span<const double> cycles, double gulp_seconds) {
    if (cycles.size() < 2) {
        return;
    }
    std::vector<double> rest(cycles.begin() + 1, cycles.end());
    std::ranges::sort(rest);
    spdlog::info("All beams: {:.1f} s gulps took {:.2f} s at first, then "
                 "median {:.2f} s, at most {:.2f} s",
                 gulp_seconds, cycles.front(), rest[rest.size() / 2],
                 rest.back());
}

// Several beams of one observation in one process (--beam-files,
// several --dada-key): one Pipeline per beam, each in <output-dir>/beam<k>.
int run_multibeam(frost::config::PipelineConfig cfg,
                  const std::vector<frost::config::InputConfig>& inputs,
                  const std::string& kill_file,
                  bool gulp_is_default,
                  const std::vector<std::string>& command_line) {
    std::vector<psrio::BlockSource> sources;
    sources.reserve(inputs.size());
    for (const auto& input : inputs) {
        sources.push_back(frost::pipeline::open_input(input));
    }
    std::vector<psrio::BlockSource*> ptrs;
    ptrs.reserve(sources.size());
    for (auto& source : sources) {
        ptrs.push_back(&source);
    }
    apply_kill_file(cfg, kill_file,
                    static_cast<frost::SizeType>(sources.front().nchans()));
    (void)frost::pipeline::resolve_search_capacity(cfg, sources.front());
    auto plan = frost::pipeline::plan_multibeam(cfg, ptrs, gulp_is_default);
    for (std::size_t k = 0; k < plan.configs.size(); ++k) {
        plan.configs[k].input = inputs[k];
    }
    if (plan.engine_budget_bytes > 0) {
        spdlog::debug(
            "{} beams: shared engine in {:.0f} MiB pool (engine budget {:.0f} "
            "MiB, BeamState {:.1f} MiB/beam); nsamps_gulp {}",
            plan.configs.size(), mib(plan.pool_bytes),
            mib(plan.engine_budget_bytes), mib(plan.beam_state_bytes),
            plan.configs.front().nsamps_gulp);
    } else {
        spdlog::debug(
            "{} beams: memory {:.0f} MiB split into {:.0f} MiB per beam; "
            "nsamps_gulp {}",
            plan.configs.size(), mib(plan.pool_bytes), mib(plan.share_bytes),
            plan.configs.front().nsamps_gulp);
    }
    for (std::size_t k = 0; k < plan.checks.size(); ++k) {
        const auto& check = plan.checks[k];
        spdlog::debug("Beam {}: estimated {} memory {:.1f} MiB{}", k + 1,
                      check.device_memory ? "device" : "host",
                      mib(check.estimate.total_bytes),
                      check.search_path.empty()
                          ? std::string()
                          : fmt::format(", FDMTBoxcar {} path, chunk {}",
                                        check.search_path, check.search_chunk));
    }
    // Every beam has the same gulp and share, so one warning covers them.
    const auto tight = std::ranges::find_if(plan.checks, [](const auto& check) {
        return check.lowered || check.host_exceeded;
    });
    if (tight != plan.checks.end()) {
        if (plan.engine_budget_bytes > 0) {
            // Shared engine: plan.checks[k] holds beam k's share against the
            // whole pool, so sum across beams for the warning.
            auto total          = *tight;
            total.estimate      = {};
            total.host_estimate = {};
            const auto add_est =
                [](frost::pipeline::MemoryEstimate& dst,
                   const frost::pipeline::MemoryEstimate& src) {
                    dst.input_bytes += src.input_bytes;
                    dst.rfi_bytes += src.rfi_bytes;
                    dst.fdmt_bytes += src.fdmt_bytes;
                    dst.postprocess_bytes += src.postprocess_bytes;
                    dst.reserve_bytes += src.reserve_bytes;
                    dst.total_bytes += src.total_bytes;
                    dst.fixed_bytes += src.fixed_bytes;
                    dst.per_sample_bytes += src.per_sample_bytes;
                };
            for (const auto& check : plan.checks) {
                add_est(total.estimate, check.estimate);
                add_est(total.host_estimate, check.host_estimate);
            }
            frost::app::warn_memory(
                total, fmt::format(" across {} beams", plan.checks.size()));
        } else {
            frost::app::warn_memory(*tight, " for each beam");
        }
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
        frost::app::log_plan(plan, inputs, sources.front(),
                             pipeline.beam(0).profile());
        frost::app::Progress progress("Gulp");
        frost::SizeType total_read = 0;
        while (const auto nsamps_read = pipeline.execute()) {
            total_read += nsamps_read;
            frost::app::Totals sum;
            for (frost::SizeType k = 0; k < pipeline.nbeams(); ++k) {
                const auto beam =
                    frost::app::totals(pipeline.beam(k).profile());
                sum.data_s = std::max(sum.data_s, beam.data_s);
                sum.detections += beam.detections;
                sum.candidates += beam.candidates;
            }
            const auto cycles = pipeline.cycle_seconds();
            sum.wall_s = std::accumulate(cycles.begin(), cycles.end(), 0.0);
            progress.log(sum);
        }
        if (total_read == 0) {
            throw std::runtime_error("input contained no complete samples");
        }
        for (frost::SizeType k = 0; k < provenance.size(); ++k) {
            provenance[k].execute("complete", pipeline.beam(k).profile());
        }
        log_cycles(pipeline.cycle_seconds(),
                   static_cast<double>(plan.configs.front().nsamps_gulp) *
                       sources.front().tsamp());
        for (frost::SizeType k = 0; k < pipeline.nbeams(); ++k) {
            frost::app::log_usage(pipeline.beam(k).profile());
        }
        if (cfg.verbosity > 0) {
            for (frost::SizeType k = 0; k < pipeline.nbeams(); ++k) {
                fmt::print("\nBeam {}\n{}", k + 1,
                           frost::pipeline::format_run_profile(
                               pipeline.beam(k).profile()));
            }
            fmt::print("\n");
        }
        for (frost::SizeType k = 0; k < pipeline.nbeams(); ++k) {
            frost::app::print_result(pipeline.beam(k).profile(),
                                     plan.configs[k].output,
                                     fmt::format("beam {}: ", k + 1));
        }
    } catch (const std::exception& e) {
        for (auto& p : provenance) {
            record_failed_provenance(p, e.what());
        }
        throw;
    }
    return 0;
}

// The end of a single-beam run: provenance, stage times and the result.
void finish_run(const frost::pipeline::RunProfile& profile,
                const frost::config::PipelineConfig& cfg,
                std::optional<frost::output::RunProvenancePlan>& provenance) {
    if (provenance) {
        provenance->execute("complete", profile);
    }
    frost::app::log_usage(profile);
    if (cfg.verbosity > 0) {
        fmt::print("\n{}\n", frost::pipeline::format_run_profile(profile));
    }
    frost::app::print_result(profile, cfg.output);
}

// `frost baseband`: one coherent search of one baseband stream.
int run_baseband(const frost::config::PipelineConfig& cfg,
                 const std::vector<std::string>& command_line) {
    cfg.validate_baseband();
    auto source = frost::pipeline::open_baseband_input(cfg.input, cfg.baseband);
    const auto label = frost::app::input_label(cfg.input);
    std::optional<frost::output::RunProvenancePlan> provenance;
    try {
        frost::pipeline::BasebandPipeline pipeline(cfg, source);
        if (cfg.output.provenance) {
            provenance.emplace(std::filesystem::path(cfg.output.output_dir) /
                                   "run.toml",
                               cfg, source, pipeline.plan(), command_line);
            provenance->execute("started", {});
        }
        frost::app::log_plan(cfg, source, pipeline);
        frost::app::Progress progress("Block");
        const auto& profile        = pipeline.profile();
        frost::SizeType total_read = 0;
        while (!pipeline.finished()) {
            total_read += pipeline.execute();
            progress.log(frost::app::totals(profile));
        }
        if (total_read == 0) {
            throw std::runtime_error(
                fmt::format("input contained no samples: {}", label));
        }
        finish_run(profile, cfg, provenance);
    } catch (const std::exception& e) {
        if (provenance) {
            record_failed_provenance(*provenance, e.what());
        }
        throw;
    }
    return 0;
}

// Help text: one line per option, without type names, exclusions or the
// --no- form of each switch (stated once at the top).
class HelpFormatter : public CLI::Formatter {
public:
    HelpFormatter() {
        column_width(33);
        right_column_width(66);
        long_option_alignment_ratio(6.0F / 33.0F);
    }
    std::string make_option_name(const CLI::Option* opt,
                                 bool is_positional) const override {
        std::string out;
        for (const auto& name : CLI::detail::split(
                 opt->get_name(is_positional, !is_positional, true), ',')) {
            if (!name.starts_with("--no-")) {
                out += (out.empty() ? "" : ",") + name;
            }
        }
        return out;
    }
};

// "text [default]"
template <typename T> std::string with_default(std::string_view text, T value) {
    if constexpr (std::is_same_v<T, bool>) {
        return fmt::format("{} [{}]", text, value ? "on" : "off");
    } else if constexpr (std::is_floating_point_v<T>) {
        return fmt::format("{} [{:g}]", text, value);
    } else {
        return fmt::format("{} [{}]", text, value);
    }
}

// A DM, or "auto" (nullopt).
std::optional<float> parse_coherent_dm(const std::string& text) {
    if (text == "auto") {
        return std::nullopt;
    }
    std::size_t used = 0;
    float dm         = 0.0F;
    try {
        dm = std::stof(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != text.size()) {
        throw std::invalid_argument(fmt::format(
            "--coherent-dm must be a number or 'auto', not '{}'", text));
    }
    return dm;
}

void add_device_options(CLI::App& target,
                        frost::config::PipelineConfig& cfg,
                        bool baseband) {
    const frost::config::PipelineConfig defaults;
    target.option_defaults()->group("Device and memory");
    target
        .add_option_function<std::string>(
            "--device",
            [&cfg](const std::string& name) {
                cfg.dedisp.device = dmt::parse_backend(name);
            },
            with_default("cpu, cuda or hip",
                         dmt::to_string(defaults.dedisp.device)))
        ->option_text("NAME");
    target
        .add_option("--device-id", cfg.dedisp.device_id,
                    with_default("GPU number", defaults.dedisp.device_id))
        ->option_text("N");
    target
        .add_option("--nthreads", cfg.dedisp.nthreads,
                    with_default("CPU threads; a GPU run uses one",
                                 defaults.dedisp.nthreads))
        ->option_text("N");
    target
        .add_option("--memory-mib", cfg.memory_limit_mib,
                    "Memory limit in MiB, of the GPU on a GPU run [automatic]")
        ->option_text("N");
    if (!baseband) {
        target
            .add_option("--nsamps-gulp", cfg.nsamps_gulp,
                        with_default("Samples processed at a time; the default "
                                     "adapts to memory",
                                     defaults.nsamps_gulp))
            ->option_text("N");
    }
}

void add_rfi_options(CLI::App& target,
                     frost::config::PipelineConfig& cfg,
                     std::string& kill_file,
                     bool baseband) {
    const frost::config::PipelineConfig defaults;
    auto& rfi = cfg.rfi;
    target.option_defaults()->group("RFI excision");
    if (!baseband) {
        using ChannelPairs =
            std::vector<std::pair<frost::SizeType, frost::SizeType>>;
        target
            .add_option_function<ChannelPairs>(
                "--zap-chans",
                [&rfi](const ChannelPairs& ranges) {
                    for (const auto& [start, end] : ranges) {
                        if (end < start) {
                            throw std::invalid_argument(fmt::format(
                                "--zap-chans {} {}: END < START", start, end));
                        }
                        rfi.zap_chans.push_back({start, end});
                    }
                },
                "Remove channels START to END; repeatable")
            ->allow_extra_args(false)
            ->option_text("START END");
    }
    target
        .add_option_function<std::vector<std::pair<double, double>>>(
            "--zap-freqs",
            [&rfi](const std::vector<std::pair<double, double>>& ranges) {
                for (const auto& [lo, hi] : ranges) {
                    if (hi < lo) {
                        throw std::invalid_argument(
                            fmt::format("--zap-freqs {} {}: HI < LO", lo, hi));
                    }
                    rfi.zap_freqs.push_back({lo, hi});
                }
            },
            "Remove LO to HI MHz; repeatable")
        ->allow_extra_args(false)
        ->option_text("LO HI");
    if (!baseband) {
        target
            .add_option("--kill-file", kill_file,
                        "Channel mask file: a 1 (keep) or 0 (remove) per line")
            ->check(CLI::ExistingFile)
            ->option_text("FILE");
        target.add_flag("--rfi-narrow,!--no-rfi-narrow", rfi.narrow.enabled,
                        with_default("Clean bright samples in single channels",
                                     defaults.rfi.narrow.enabled));
    }
    target.add_flag("--rfi-broad,!--no-rfi-broad", rfi.broad.enabled,
                    with_default("Clean broad-band bursts at DM 0",
                                 defaults.rfi.broad.enabled));
    target
        .add_option_function<float>(
            "--rfi-thresh",
            [&rfi, baseband](const float& threshold) {
                rfi.broad.threshold = threshold;
                if (!baseband) {
                    rfi.narrow.threshold = threshold;
                }
            },
            with_default(baseband ? "Threshold of --rfi-broad, sigma"
                                  : "Threshold of --rfi-narrow and "
                                    "--rfi-broad, sigma",
                         defaults.rfi.broad.threshold))
        ->option_text("SIGMA");
    target
        .add_option("--rfi-broad-boxcar-max", rfi.broad.boxcar_max,
                    with_default("Widest burst --rfi-broad looks for, samples",
                                 defaults.rfi.broad.boxcar_max))
        ->option_text("N");
    target.add_flag("--rfi-moments,!--no-rfi-moments", rfi.moments.enabled,
                    with_default("Mask channels with unusual statistics",
                                 baseband || defaults.rfi.moments.enabled));
    target.add_flag("--rfi-iqrm,!--no-rfi-iqrm", rfi.iqrm.enabled,
                    with_default("Mask channels noisier than their neighbours",
                                 baseband || defaults.rfi.iqrm.enabled));
    if (!baseband) {
        target
            .add_option_function<std::string>(
                "--rfi-zero-dm",
                [&rfi](const std::string& mode) {
                    rfi.zero_dm = frost::config::zero_dm_from_string(mode);
                },
                with_default("Zero-DM filter: off, subtract, zdot or poly",
                             frost::config::to_string(defaults.rfi.zero_dm)))
            ->option_text("MODE");
        target
            .add_option("--rfi-zero-dm-degree", rfi.zero_dm_degree,
                        with_default("Polynomial degree of --rfi-zero-dm poly",
                                     defaults.rfi.zero_dm_degree))
            ->option_text("K");
    }
    target
        .add_option("--baseline-length", cfg.baseline_length,
                    with_default("Window for channel statistics, seconds",
                                 defaults.baseline_length))
        ->option_text("S");
}

// The cutout options of `frost` or, with `offline`, of `frost cutout`.
void add_cutout_options(CLI::App& target,
                        frost::config::CutoutConfig& cut,
                        bool offline) {
    using frost::config::to_string;
    const frost::config::CutoutConfig defaults;
    target.option_defaults()->group("Cutouts");
    if (!offline) {
        target.add_flag("--cutouts,!--no-cutouts", cut.enabled,
                        with_default("Also write a cutout of every candidate "
                                     "to HDF5",
                                     defaults.enabled));
        target
            .add_option("--cutout-dir", cut.output_dir,
                        "Directory for the cutouts [the output directory]")
            ->option_text("DIR");
    }
    target
        .add_option_function<std::string>(
            "--cutout-layout",
            [&cut](const std::string& name) {
                cut.layout = frost::config::cutout_layout_from_string(name);
            },
            with_default("Files: consolidated (many candidates each) or "
                         "per-candidate",
                         to_string(defaults.layout)))
        ->option_text("NAME");
    target
        .add_option_function<std::string>(
            "--cutout-dtype",
            [&cut](const std::string& name) {
                cut.dtype = frost::config::cutout_dtype_from_string(name);
            },
            with_default("Pixels: fp32, or fp16 for half the space",
                         to_string(defaults.dtype)))
        ->option_text("NAME");
    target
        .add_option_function<std::string>(
            "--cutout-dmt-span",
            [&cut](const std::string& name) {
                cut.dmt_span = frost::config::dmt_span_from_string(name);
            },
            with_default("DM axis: zoomed around the candidate, or fetch (0 "
                         "to twice its DM)",
                         to_string(defaults.dmt_span)))
        ->option_text("NAME");
    if (offline) {
        target.add_flag("--cutout-dmt-exact,!--no-cutout-dmt-exact",
                        cut.dmt_exact,
                        with_default("Sum every channel at every DM, without "
                                     "sub-bands (slow; fetch DM span only)",
                                     defaults.dmt_exact));
        target
            .add_option_function<std::string>(
                "--cutout-subbands",
                [&cut](const std::string& name) {
                    cut.subband_mode =
                        frost::config::cutout_subband_mode_from_string(name);
                },
                with_default("Bands of a sub-band candidate: best-full, best "
                             "or full",
                             to_string(defaults.subband_mode)))
            ->option_text("NAME");
    }
    target
        .add_option("--cutout-snr-min", cut.snr_min,
                    with_default("Lowest S/N cut out", defaults.snr_min))
        ->option_text("SNR");
    target
        .add_option("--cutout-dm-min", cut.dm_min,
                    with_default("Lowest DM cut out", defaults.dm_min))
        ->option_text("DM");
    target
        .add_option("--cutout-dm-max", cut.dm_max,
                    "Highest DM cut out [no limit]")
        ->option_text("DM");
    target
        .add_option("--cutout-width-max", cut.width_max,
                    with_default("Widest pulse cut out, ms (0: no limit)",
                                 defaults.width_max))
        ->option_text("MS");
    target
        .add_option("--cutout-members-min", cut.members_min,
                    with_default("Lowest cluster member count cut out",
                                 defaults.members_min))
        ->option_text("N");
    if (!offline) {
        target
            .add_option("--cutout-max-per-gulp", cut.max_per_gulp,
                        "Cutouts per gulp, brightest first [no limit]")
            ->option_text("N");
        target
            .add_option("--cutout-ring-mib", cut.ring_mib,
                        "Host memory for the recent data of each beam, MiB "
                        "[automatic]")
            ->option_text("N");
    }
}

// The search options of `frost` and, with `baseband`, of `frost baseband`,
// which takes a subset. A callback runs only when its option is given, so a
// configuration file's value is otherwise kept.
void add_search_options(CLI::App& target,
                        frost::config::PipelineConfig& cfg,
                        std::string& kill_file,
                        bool baseband) {
    const frost::config::PipelineConfig defaults;
    const char* unit = baseband ? "block" : "gulp";
    const auto group = [&target](const char* name) {
        target.option_defaults()->group(name);
    };

    group("Output");
    target
        .add_option("--output-dir", cfg.output.output_dir,
                    with_default("Directory for the candidate files",
                                 defaults.output.output_dir))
        ->option_text("DIR");
    target.add_flag("--provenance,!--no-provenance", cfg.output.provenance,
                    with_default("Also write the settings and run details to "
                                 "run.toml",
                                 defaults.output.provenance));
    target
        .add_option_function<std::string>(
            "--cand-format",
            [&cfg](const std::string& name) {
                cfg.output.cand_format =
                    frost::config::cand_format_from_string(name);
            },
            with_default("Candidate columns: standard (23) or extended (header "
                         "+ 27)",
                         frost::config::to_string(defaults.output.cand_format)))
        ->option_text("NAME");

    if (!baseband) {
        target.add_flag("--per-gulp-files,!--no-per-gulp-files",
                        cfg.output.per_gulp_files,
                        with_default("One candidate file per gulp, for live "
                                     "searches",
                                     defaults.output.per_gulp_files));
    }

    add_device_options(target, cfg, baseband);

    group("Dedispersion");
    target
        .add_option("--dm-min", cfg.dedisp.dm_min,
                    with_default("Lowest DM, pc cm^-3", defaults.dedisp.dm_min))
        ->option_text("DM");
    target
        .add_option(
            "--dm-max", cfg.dedisp.dm_max,
            with_default("Highest DM, pc cm^-3", defaults.dedisp.dm_max))
        ->option_text("DM");
    if (!baseband) {
        target
            .add_option("--dm-max-snr-loss", cfg.dedisp.dm_max_snr_loss,
                        with_default("Largest S/N fraction lost between DM "
                                     "trials",
                                     defaults.dedisp.dm_max_snr_loss))
            ->option_text("F");
        target
            .add_option_function<std::string>(
                "--coherent-dm",
                [&cfg](const std::string& text) {
                    cfg.dedisp.coherent_dm = parse_coherent_dm(text);
                },
                "DM the channels were coherently dedispersed to, or auto [0]")
            ->option_text("DM");
    }

    group("Search");
    target
        .add_option("--detect-thresh", cfg.search.detect_thresh,
                    with_default("Detection threshold, S/N",
                                 defaults.search.detect_thresh))
        ->option_text("SNR");
    target
        .add_option("--boxcar-max", cfg.search.boxcar_max,
                    with_default("Widest pulse searched, samples (at most "
                                 "4096)",
                                 baseband ? frost::config::kBasebandBoxcarMax
                                          : defaults.search.boxcar_max))
        ->option_text("N");
    target
        .add_option("--wtsp", cfg.search.wtsp,
                    with_default("Width spacing: 2 doubles, 1 tries every "
                                 "width",
                                 defaults.search.wtsp))
        ->option_text("F");
    if (!baseband) {
        target
            .add_option("--subband-levels", cfg.search.subband_levels,
                        with_default("Also search sub-bands: 1 halves, 2 "
                                     "quarters, ...",
                                     defaults.search.subband_levels))
            ->option_text("N");
        target
            .add_option(
                "--waterfall-nbits", cfg.search.waterfall_nbits,
                with_default(
                    "Waterfall bits: 32, or 8 for a quarter of the memory",
                    defaults.search.waterfall_nbits))
            ->option_text("N");
    }
    target
        .add_option(
            "--max-cands-per-dm", cfg.search.max_cands_per_dm,
            with_default(
                fmt::format("Detections kept per DM trial and {}", unit),
                defaults.search.max_cands_per_dm))
        ->option_text("N");
    target
        .add_option_function<std::string>(
            "--peak-mode",
            [&cfg](const std::string& mode) {
                cfg.search.peak_mode =
                    frost::config::peak_mode_from_string(mode);
            },
            with_default("Peaks kept: per_width, across_widths or all",
                         frost::config::to_string(defaults.search.peak_mode)))
        ->option_text("MODE");
    target
        .add_option_function<std::string>(
            "--cluster-mode",
            [&cfg](const std::string& mode) {
                cfg.search.cluster_mode =
                    frost::config::cluster_mode_from_string(mode);
            },
            with_default(
                "Clustering: chain, seeded (for bright pulsars) or off",
                frost::config::to_string(defaults.search.cluster_mode)))
        ->option_text("MODE");

    add_rfi_options(target, cfg, kill_file, baseband);
}

// The options every search starts with.
void add_general_options(CLI::App& target,
                         frost::config::PipelineConfig& cfg,
                         std::string& config_path,
                         const char* unit) {
    // A repeated option takes its last value; lists collect every value.
    target.option_defaults()->multi_option_policy(
        CLI::MultiOptionPolicy::TakeLast);
    target.option_defaults()->group("General");
    target.get_help_ptr()->group("General")->description("Print this help");
    target
        .add_option("--config", config_path,
                    "Settings file (TOML); options here override it")
        ->option_text("FILE");
    target.add_flag_function(
        "-v,--verbose",
        [&cfg](std::int64_t count) { cfg.verbosity = static_cast<int>(count); },
        fmt::format("Log the plan, every {} and the stage times; -vv for "
                    "details",
                    unit));
}

// What only `frost cutout` takes.
struct CutoutRun {
    std::vector<std::string> candidates;
    std::string output_dir;
    bool rfi_off         = false;
    bool gulp_is_default = true;
};

// `frost cutout`: cuts the candidates of an earlier search out of its input.
int run_cutout(frost::config::PipelineConfig cfg,
               const CutoutRun& run,
               const std::string& kill_file) {
    if (cfg.input.files.empty() || run.candidates.empty()) {
        throw std::invalid_argument("frost cutout needs --file and --cand");
    }
    cfg.input.dada_key.clear();
    if (!run.output_dir.empty()) {
        cfg.cutout.output_dir = run.output_dir;
    }
    if (run.rfi_off) {
        // The zapped channels stay out: they are part of the data's
        // description.
        const auto rfi         = std::exchange(cfg.rfi, {});
        cfg.rfi.zap_chans      = rfi.zap_chans;
        cfg.rfi.zap_freqs      = rfi.zap_freqs;
        cfg.rfi.fill           = rfi.fill;
        cfg.rfi.seed           = rfi.seed;
        cfg.rfi.narrow.enabled = false;
        cfg.rfi.broad.enabled  = false;
    }
    cfg.search.boxcar_max = 1; // nothing is searched: any gulp will do
    cfg.validate();
    const auto candidates = frost::output::read_candidates(run.candidates);
    auto source           = frost::pipeline::open_input(cfg.input);
    apply_kill_file(cfg, kill_file,
                    static_cast<frost::SizeType>(source.nchans()));
    const auto stats = frost::output::run_offline_cutouts(
        cfg, source, candidates, run.gulp_is_default);
    if (cfg.verbosity > 0) {
        fmt::print("{}", frost::output::format_cutout_stats(stats));
    }
    fmt::print("{} of {} candidates cut out to {} in {:.1f} s\n", stats.written,
               candidates.size(),
               cfg.cutout.output_dir.empty() ? cfg.output.output_dir
                                             : cfg.cutout.output_dir,
               stats.wall_s);
    return 0;
}

struct CoincideRun {
    std::vector<std::string> cand_files;
    std::vector<double> tstart_mjds;
    std::string output_dir = ".";
    frost::search::CoincideConfig cfg{};
    bool keep_rfi       = false;
    bool write_per_beam = false;
    int verbosity       = 0;
};

// The boxcar width of each `filter_idx` in one `.cand` file, from the rows
// whose `width_best` is their own: a merged row's (`n_extents > 1`) can be that
// of another sub-band's detection.
std::unordered_map<frost::SizeType, frost::SizeType>
own_widths(std::span<const frost::output::CandRecord> records) {
    std::unordered_map<frost::SizeType, frost::SizeType> widths;
    for (const auto& rec : records) {
        if (rec.giant.n_extents == 1) {
            widths.try_emplace(rec.giant.filter_idx,
                               rec.giant.strongest_location().filter_width);
        }
    }
    return widths;
}

int run_coincide(const CoincideRun& run) {
    if (run.cand_files.size() < 2) {
        throw std::invalid_argument(
            "frost coincide needs at least two --cand files");
    }
    if (!run.tstart_mjds.empty() &&
        run.tstart_mjds.size() != run.cand_files.size()) {
        throw std::invalid_argument(
            "--tstart-mjd must have one value per --cand file");
    }
    for (const double mjd : run.tstart_mjds) {
        if (!frost::is_finite(mjd)) {
            throw std::invalid_argument("--tstart-mjd values must be finite");
        }
    }
    const double ref_mjd =
        run.tstart_mjds.empty() ? 0.0 : run.tstart_mjds.front();

    std::vector<frost::search::BeamCandidate> all;
    std::vector<std::string> standard_lines;
    std::vector<double> beam_tsamps(run.cand_files.size(), 0.0);
    double fallback_tsamp = run.cfg.tsamp;

    for (frost::SizeType b = 0; b < run.cand_files.size(); ++b) {
        const auto records =
            frost::output::read_cand_records(run.cand_files[b]);
        const double tsamp = run.cfg.tsamp > 0.0
                                 ? run.cfg.tsamp
                                 : frost::output::infer_cand_tsamp(records);
        beam_tsamps[b]     = tsamp;
        if (fallback_tsamp == 0.0 && tsamp > 0.0) {
            fallback_tsamp = tsamp;
        }
        const double offset_s = run.tstart_mjds.empty()
                                    ? 0.0
                                    : (run.tstart_mjds[b] - ref_mjd) * 86400.0;
        const auto widths     = own_widths(records);
        for (frost::SizeType row = 0; row < records.size(); ++row) {
            const auto& rec    = records[row];
            auto giant         = rec.giant;
            const auto own     = widths.find(giant.filter_idx);
            giant.filter_width = own != widths.end()
                                     ? own->second
                                     : giant.strongest_location().filter_width;
            all.push_back({.beam_id    = b,
                           .source_row = row,
                           .giant      = giant,
                           .time_s     = rec.time_s + offset_s,
                           .tsamp      = tsamp});
            standard_lines.push_back(rec.standard_line);
        }
    }
    if (fallback_tsamp > 0.0) {
        for (auto& c : all) {
            if (c.tsamp == 0.0) {
                c.tsamp = fallback_tsamp;
            }
        }
    }

    const auto events = frost::search::coincide_beams(all, run.cfg);

    const std::filesystem::path out_dir(run.output_dir);
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        throw std::runtime_error(
            fmt::format("Cannot create output directory {}: {}",
                        out_dir.string(), ec.message()));
    }

    const auto out_path = out_dir / "coincident.cand";
    std::ofstream out(out_path, std::ios::out | std::ios::trunc);
    if (!out) {
        throw std::runtime_error(
            fmt::format("Failed to open output file: {}", out_path.string()));
    }
    out << "#snr\tsamp_idx\ttime\tfilter_idx\tdm_idx\tdm\tmembers\tbegin\t"
           "end\tf_low\tf_high\tchan_begin\tchan_end\tsnr_best\t"
           "chan_begin_best\tchan_end_best\tn_extents\tsamp_idx_best\t"
           "time_best\tdm_best\twidth_best\tf_low_best\tf_high_best\t"
           "beam_id\tnbeams\trfi\tbeams\n";

    frost::SizeType kept = 0;
    frost::SizeType rfi  = 0;
    std::vector<std::vector<frost::SizeType>> per_beam_rows(
        run.cand_files.size());
    for (const auto& ev : events) {
        if (ev.is_rfi) {
            ++rfi;
            if (!run.keep_rfi) {
                continue;
            }
        } else {
            ++kept;
        }
        out << standard_lines[ev.primary_index] << '\t' << ev.primary_beam
            << '\t' << ev.nbeams << '\t' << (ev.is_rfi ? 1 : 0) << '\t'
            << fmt::format("{}", fmt::join(ev.beams, ",")) << '\n';
        if (run.write_per_beam) {
            for (const auto idx : ev.members) {
                per_beam_rows[all[idx].beam_id].push_back(idx);
            }
        }
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("Failed writing coincident.cand (disk full?)");
    }

    if (run.write_per_beam) {
        for (frost::SizeType b = 0; b < run.cand_files.size(); ++b) {
            auto& indices = per_beam_rows[b];
            std::ranges::sort(indices,
                              [&](frost::SizeType i, frost::SizeType j) {
                                  return all[i].source_row < all[j].source_row;
                              });
            const auto stem =
                std::filesystem::path(run.cand_files[b]).stem().string();
            const auto beam_path =
                out_dir / fmt::format("beam_{:02d}_{}.coinc.cand", b, stem);
            std::ofstream beam_out(beam_path, std::ios::out | std::ios::trunc);
            if (!beam_out) {
                throw std::runtime_error(fmt::format(
                    "Failed to open output file: {}", beam_path.string()));
            }
            for (const auto idx : indices) {
                beam_out << standard_lines[idx] << '\n';
            }
            beam_out.flush();
            if (!beam_out) {
                throw std::runtime_error(fmt::format(
                    "Failed writing {} (disk full?)", beam_path.string()));
            }
        }
    }

    fmt::print("Coincide: {} beams, {} candidates -> {} events ({} kept, {} "
               "RFI) written to {}\n",
               run.cand_files.size(), all.size(), events.size(), kept, rfi,
               out_path.string());
    return 0;
}

// Options before a subcommand belong to the intensity search; only --config
// may stand there.
void refuse_search_options(const CLI::App& app, const CLI::App& command) {
    if (app.count("--config") > 0 && command.count("--config") > 0) {
        throw std::invalid_argument("--config may be given once");
    }
    for (const auto* opt : app.get_options()) {
        if (opt->count() > 0 && opt->get_name() != "--config") {
            throw std::invalid_argument(fmt::format(
                "{} is not a `frost {}` option (options go after `{}`)",
                opt->get_name(), command.get_name(), command.get_name()));
        }
    }
}

int run_cli(int argc, char const* const* argv) {
    // Pass 1: pick up --config alone (if given), so its values become
    // the defaults that pass 2's CLI flags can then override.
    CLI::App config_pass{"frost"};
    config_pass.allow_extras();
    std::string config_path;
    config_pass.add_option("--config", config_path)
        ->multi_option_policy(CLI::MultiOptionPolicy::TakeLast);
    std::string provenance_path;
    config_pass.add_option("--provenance-file", provenance_path)
        ->multi_option_policy(CLI::MultiOptionPolicy::TakeLast);
    config_pass.set_version_flag("--version", std::string());
    bool print_only = false; // --help or --version: no file is read
    try {
        config_pass.parse(argc, argv);
    } catch (const CLI::Success&) {
        print_only = true;
    } catch (const CLI::ParseError&) { // NOLINT(bugprone-empty-catch)
        // Ignore: pass 2 below will report real parse errors properly.
    }
    // Only `frost cutout` takes --provenance-file, and only --config may
    // stand before a subcommand; pass 2 refuses it anywhere else.
    const auto others      = config_pass.remaining();
    const bool cutout_pass = !others.empty() && others.front() == "cutout";

    frost::config::PipelineConfig cfg;
    std::optional<toml::table> config_doc;
    if (!config_path.empty() && !print_only) {
        try {
            // Read once: the path may be a pipe.
            std::ifstream in(config_path);
            if (!in) {
                throw std::runtime_error("cannot open file");
            }
            const std::string text(std::istreambuf_iterator<char>{in}, {});
            cfg        = frost::config::PipelineConfig::from_toml_string(text);
            config_doc = toml::parse(text, config_path);
        } catch (const std::exception& err) {
            throw std::runtime_error(
                fmt::format("--config {}: {}", config_path, err.what()));
        }
    }
    if (!provenance_path.empty() && cutout_pass && !print_only) {
        // The search's own settings; how and where to run stays the user's.
        const auto run = frost::output::read_provenance_config(provenance_path);
        const auto here      = cfg.dedisp;
        cfg.rfi              = run.rfi;
        cfg.search           = run.search;
        cfg.nsamps_gulp      = run.nsamps_gulp;
        cfg.baseline_length  = run.baseline_length;
        cfg.dedisp           = run.dedisp;
        cfg.dedisp.device    = here.device;
        cfg.dedisp.device_id = here.device_id;
        cfg.dedisp.nthreads  = here.nthreads;
    }
    // Whether the configuration file gives `key` (dotted), whatever its value.
    const auto config_sets = [&](std::string_view key) {
        return config_doc && config_doc->at_path(key).node() != nullptr;
    };

    // Pass 2: full option set, seeded from `cfg` (struct defaults, or
    // pass 1's TOML-loaded values) so that any flag the user does not
    // pass on the command line keeps that value.
    const frost::config::PipelineConfig defaults;
    CLI::App app{"frost - FDMT-accelerated Optimal Search for Radio "
                 "Transients"};
    app.formatter(std::make_shared<HelpFormatter>());
    app.usage("Usage:\n"
              "  frost --file obs.fil --dm-max 1000 --output-dir out\n"
              "  frost --file obs.fil --device cuda --subband-levels 2 -v\n"
              "  frost cutout --help\n"
              "  frost coincide --help\n"
              "  frost baseband --help\n\n"
              "Defaults are in brackets. A switch that is on is turned off by "
              "its --no- form\n"
              "(--no-rfi-broad). A repeated option takes its last value.");
    add_general_options(app, cfg, config_path, "gulp");
    app.set_version_flag("--version", version_text,
                         "Print the version and build details");
    bool benchmark = false;
    app.add_flag("--benchmark", benchmark,
                 "Search a fixed synthetic observation and print the timings");

    app.option_defaults()->group("Input (one of --file, --beam-files, -k)");
    auto* file_opt =
        app.add_option(
               "--file", cfg.input.files,
               "sigproc, PSRFITS or HDF5; several in time order are joined")
            ->expected(1, -1)
            ->option_text("FILE...");
    std::vector<std::vector<std::string>> beam_files;
    auto* beam_files_opt =
        app.add_option("--beam-files", beam_files,
                       "Files of one beam; repeat for each beam")
            ->expected(1, -1)
            ->excludes(file_opt)
            ->option_text("FILE...");
    std::vector<std::string> dada_keys;
    app.add_option("-k,--dada-key", dada_keys,
                   "PSRDADA key (hexadecimal); repeat for each beam")
        ->allow_extra_args(false)
        ->excludes(beam_files_opt)
        ->option_text("KEY");
    app.add_option("--input-beam", cfg.input.beam,
                   with_default("Beam of a multi-beam HDF5 file, from 0",
                                defaults.input.beam))
        ->option_text("N");
    std::string kill_file;
    add_search_options(app, cfg, kill_file, false);
    add_cutout_options(app, cfg.cutout, false);

    // `frost baseband`: coherent search of raw voltages. Its options are its
    // own, so intensity-only options never reach it.
    auto& rfi = cfg.rfi;
    auto* bb  = app.add_subcommand(
        "baseband", "Coherent search of raw voltages (GUPPI RAW)");
    bb->group("Other commands");
    bb->usage("Usage:\n"
              "  frost baseband --file scan.raw --sideband lower --tsamp 20 "
              "--dm-max 100\n\n"
              "Defaults are in brackets. A switch that is on is turned off by "
              "its --no- form\n"
              "(--no-rfi-broad). A repeated option takes its last value.");
    add_general_options(*bb, cfg, config_path, "block");
    bb->option_defaults()->group("Input");
    bb->add_option("--file", cfg.input.files,
                   "Every GUPPI RAW file of the scan, in any order")
        ->expected(1, -1)
        ->option_text("FILE...");
    bb->add_option_function<std::string>(
          "--sideband",
          [&cfg](const std::string& side) {
              cfg.baseband.sideband = frost::config::sideband_from_string(side);
          },
          "upper or lower [required; Breakthrough Listen: lower]")
        ->option_text("SIDE");
    bb->add_option("--tsamp", cfg.baseband.tsamp,
                   "Time resolution to search at, microseconds [required]")
        ->option_text("US");
    bb->add_option_function<std::pair<double, double>>(
          "--freq-range",
          [&cfg](const std::pair<double, double>& range) {
              cfg.baseband.freq_range = {range.first, range.second};
          },
          "Search only subbands centred in LO to HI MHz [all]")
        ->option_text("LO HI");
    add_search_options(*bb, cfg, kill_file, true);

    // `frost cutout`: cutouts of the candidates of an earlier search.
    CutoutRun cutout_run;
    auto* cut = app.add_subcommand(
        "cutout", "Cut candidates of an earlier search out of its input");
    cut->group("Other commands");
    cut->usage("Usage:\n"
               "  frost cutout --file obs.fil --cand out/candidates.cand "
               "--provenance-file out/run.toml --output-dir cutouts\n\n"
               "Defaults are in brackets. A switch that is on is turned off by "
               "its --no- form\n"
               "(--no-rfi-broad). A repeated option takes its last value.");
    add_general_options(*cut, cfg, config_path, "step");
    cut->option_defaults()->group("Input");
    cut->add_option("--file", cfg.input.files,
                    "The files that were searched, in time order")
        ->expected(1, -1)
        ->option_text("FILE...");
    cut->add_option("--input-beam", cfg.input.beam,
                    with_default("Beam of a multi-beam HDF5 file, from 0",
                                 defaults.input.beam))
        ->option_text("N");
    cut->add_option("--cand", cutout_run.candidates,
                    "Candidate files of the search")
        ->expected(1, -1)
        ->option_text("FILE...");
    cut->add_option("--provenance-file", provenance_path,
                    "run.toml of the search: use its RFI excision, gulp and "
                    "search range")
        ->option_text("FILE");
    cut->option_defaults()->group("Output");
    cut->add_option("--output-dir", cutout_run.output_dir,
                    with_default("Directory for the cutout files",
                                 defaults.output.output_dir))
        ->option_text("DIR");
    add_cutout_options(*cut, cfg.cutout, true);
    add_device_options(*cut, cfg, false);
    add_rfi_options(*cut, cfg, kill_file, false);
    cut->option_defaults()->group("RFI excision");
    cut->add_flag("--rfi-off", cutout_run.rfi_off,
                  "Calibrate and apply the channel masks given, but excise "
                  "nothing");

    // `frost coincide`: offline multi-beam coincidencing and RFI flagging.
    CoincideRun coincide_run;
    const frost::search::CoincideConfig coinc_defaults;
    auto* coinc = app.add_subcommand(
        "coincide", "Match candidates across beams and flag multi-beam RFI");
    coinc->group("Other commands");
    coinc->usage(
        "Usage:\n"
        "  frost coincide --cand b0/candidates.cand b1/candidates.cand "
        "b2/candidates.cand --output-dir out\n\n"
        "Defaults are in brackets.");
    coinc->option_defaults()->group("General");
    coinc->add_flag("-v,--verbose", coincide_run.verbosity,
                    "Log coincidence summary (-vv for details)");
    coinc->option_defaults()->group("Input");
    coinc
        ->add_option("--cand", coincide_run.cand_files,
                     "Candidate files, one per beam (at least 2)")
        ->expected(2, -1)
        ->option_text("FILE...");
    coinc
        ->add_option("--tstart-mjd", coincide_run.tstart_mjds,
                     "Observation start MJD per beam (same count as --cand) "
                     "[aligned]")
        ->expected(2, -1)
        ->option_text("MJD...");
    coinc
        ->add_option("--tsamp", coincide_run.cfg.tsamp,
                     "Sampling interval in seconds [inferred from .cand]")
        ->option_text("SEC");
    coinc->option_defaults()->group("Matching");
    coinc
        ->add_option("--max-beams", coincide_run.cfg.max_beams,
                     with_default("Flag events seen in more than N beams as "
                                  "RFI (0: flag none)",
                                  coinc_defaults.max_beams))
        ->option_text("N");
    coinc
        ->add_option("--time-tol-s", coincide_run.cfg.time_tol_s,
                     "Arrival-time tolerance in seconds [automatic from width]")
        ->option_text("SEC");
    coinc
        ->add_option("--dm-tol", coincide_run.cfg.dm_tol,
                     "DM tolerance in pc cm^-3 [automatic from DM smear]")
        ->option_text("DM");
    coinc
        ->add_option(
            "--snr-min", coincide_run.cfg.snr_min,
            with_default("Lowest snr_best to include", coinc_defaults.snr_min))
        ->option_text("SNR");
    coinc->option_defaults()->group("Output");
    coinc
        ->add_option("--output-dir", coincide_run.output_dir,
                     with_default("Directory for coincident.cand",
                                  defaults.output.output_dir))
        ->option_text("DIR");
    coinc->add_flag(
        "--keep-rfi", coincide_run.keep_rfi,
        with_default("Include RFI-flagged rows in coincident.cand", false));
    coinc->add_flag(
        "--write-per-beam", coincide_run.write_per_beam,
        with_default("Also write filtered beam_BB_<stem>.coinc.cand per beam",
                     false));

    CLI11_PARSE(app, argc, argv);
    if (coinc->parsed()) {
        if (app.count("--config") > 0) {
            throw std::invalid_argument(
                "--config is not a `frost coincide` option");
        }
        refuse_search_options(app, *coinc);
        frost::app::setup_logging(coincide_run.verbosity);
        return run_coincide(coincide_run);
    }
    const bool cutout_mode = cut->parsed();
    if (cutout_mode) {
        refuse_search_options(app, *cut);
        cutout_run.gulp_is_default = cut->count("--nsamps-gulp") == 0 &&
                                     provenance_path.empty() &&
                                     !config_sets("nsamps_gulp");
        frost::app::setup_logging(cfg.verbosity);
        return run_cutout(cfg, cutout_run, kill_file);
    }
    const bool baseband_mode = bb->parsed();
    if (baseband_mode) {
        refuse_search_options(app, *bb);
        // Baseband defaults where neither the CLI nor the configuration file
        // sets them.
        const auto unset = [&](const char* option, std::string_view key) {
            return bb->count(option) == 0 && !config_sets(key);
        };
        if (unset("--boxcar-max", "search.boxcar_max")) {
            cfg.search.boxcar_max = frost::config::kBasebandBoxcarMax;
        }
        if (unset("--rfi-moments", "rfi.moments.enabled")) {
            rfi.moments.enabled = true;
        }
        if (unset("--rfi-iqrm", "rfi.iqrm.enabled")) {
            rfi.iqrm.enabled = true;
        }
    }
    // An input given on the command line replaces the other kind of input
    // a --config file may have set; naming both on the command line stays
    // an error below.
    const bool file_given = app.count("--file") > 0 || bb->count("--file") > 0;
    if (!beam_files.empty()) {
        // Beam 1's input stands for the input in validation and logs; each
        // beam opens its own.
        cfg.input.files = beam_files.front();
        cfg.input.dada_key.clear();
    } else if (!dada_keys.empty()) {
        cfg.input.dada_key = dada_keys.front();
        if (!file_given) {
            cfg.input.files.clear();
        }
    } else if (file_given) {
        cfg.input.dada_key.clear();
    }
    if (cfg.dedisp.nthreads < 1) {
        throw std::invalid_argument("--nthreads must be >= 1");
    }
    if (cfg.dedisp.device_id < 0) {
        throw std::invalid_argument("--device-id must be >= 0");
    }

    const bool have_file = !cfg.input.files.empty();
    const bool have_dada = !cfg.input.dada_key.empty();
    const int n_sources =
        (have_file ? 1 : 0) + (have_dada ? 1 : 0) + (benchmark ? 1 : 0);
    if (!baseband_mode && n_sources != 1) {
        throw std::invalid_argument("pass exactly one of --file, "
                                    "--beam-files, --dada-key, or "
                                    "--benchmark");
    }

    std::optional<frost::output::RunProvenancePlan> provenance;
    std::vector<std::string> command_line;
    command_line.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        command_line.emplace_back(argv[i]);
    }
    try {
        frost::app::setup_logging(cfg.verbosity);
        if (cfg.dedisp.device != dmt::Backend::kCPU &&
            cfg.dedisp.nthreads > 1) {
            spdlog::warn("Backend {} ignores nthreads ({}); using 1 host "
                         "thread",
                         dmt::to_string(cfg.dedisp.device),
                         cfg.dedisp.nthreads);
            cfg.dedisp.nthreads = 1;
        }
        if (baseband_mode) {
            return run_baseband(cfg, command_line);
        }
        if (benchmark) {
            fmt::print(stderr, "frost: running the fixed benchmark\n");
            const auto report = frost::pipeline::run_benchmark(cfg);
            fmt::print("{}", report.text);
            return 0;
        }
        cfg.validate();
        const bool gulp_is_default =
            app.count("--nsamps-gulp") == 0 && !config_sets("nsamps_gulp");
        if (!beam_files.empty() || dada_keys.size() > 1) {
            std::vector<frost::config::InputConfig> inputs;
            for (const auto& files : beam_files) {
                inputs.push_back(cfg.input);
                inputs.back().files = files;
                inputs.back().dada_key.clear();
            }
            for (const auto& key : dada_keys) {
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
                spdlog::debug(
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
            frost::app::warn_memory(memory);
            spdlog::debug(
                "Memory components (MiB): input {:.1f}, RFI {:.1f}, "
                "FDMT/search {:.1f}, postprocess {:.1f}, reserve {:.1f}",
                mib(memory.estimate.input_bytes),
                mib(memory.estimate.rfi_bytes), mib(memory.estimate.fdmt_bytes),
                mib(memory.estimate.postprocess_bytes),
                mib(memory.estimate.reserve_bytes));
            spdlog::debug("Estimated {} memory {:.2f} GiB (nsamps_gulp {})",
                          memory.device_memory ? "device" : "host",
                          gib(memory.estimate.total_bytes), cfg.nsamps_gulp);
            if (memory.device_memory) {
                spdlog::debug(
                    "Estimated host memory {:.2f} GiB of {:.2f} GiB available "
                    "(input {:.1f}, host RFI {:.1f}, plan and candidates "
                    "{:.1f}, postprocess {:.1f} MiB)",
                    gib(memory.host_estimate.total_bytes),
                    gib(memory.host_available_bytes),
                    mib(memory.host_estimate.input_bytes),
                    mib(memory.host_estimate.rfi_bytes),
                    mib(memory.host_estimate.fdmt_bytes),
                    mib(memory.host_estimate.postprocess_bytes));
            }
        }
        if (!memory.search_path.empty()) {
            spdlog::debug(
                "FDMTBoxcar plan: {} path, chunk {} samples, "
                "search latency {} samples ({:.2f} s)",
                memory.search_path, memory.search_chunk, memory.search_latency,
                static_cast<double>(memory.search_latency) * source.tsamp());
        }
        if (cfg.verbosity >= 2) {
            // A few seconds on wide bands: only when asked for (-vv).
            try {
                const auto minimum =
                    frost::pipeline::minimum_memory(cfg, source);
                spdlog::debug(
                    "Smallest --memory-mib for nsamps_gulp {}: {} (frost "
                    "{:.1f} MiB, FDMTBoxcar {:.1f} MiB, {} path, chunk {})",
                    cfg.nsamps_gulp, minimum.memory_mib,
                    mib(minimum.owned_bytes), mib(minimum.engine_bytes),
                    minimum.search_path, minimum.search_chunk);
            } catch (const std::exception& e) {
                spdlog::debug("Smallest --memory-mib not available: {}",
                              e.what());
            }
        }
        // A component budget is computed without constructing an FDMT engine.
        const auto label = frost::app::input_label(cfg.input);
        if (cfg.output.provenance) {
            provenance.emplace(std::filesystem::path(cfg.output.output_dir) /
                                   "run.toml",
                               cfg, source, command_line, &memory);
            provenance->execute("started", {});
        }
        frost::pipeline::Pipeline pipeline(cfg, source);

        const auto& profile = pipeline.profile();
        frost::app::log_plan(cfg, source, memory, profile);
        frost::app::Progress progress("Gulp");
        while (pipeline.execute() != 0) {
            progress.log(frost::app::totals(profile));
        }
        if (profile.samples_read == 0) {
            // A header with no complete sample row (truncated file) or a
            // ring that closed at once is a failed run, not an empty search.
            throw std::runtime_error(
                fmt::format("input contained no complete samples: {}", label));
        }
        finish_run(profile, cfg, provenance);
    } catch (const std::exception& e) {
        if (provenance) {
            record_failed_provenance(*provenance, e.what());
        }
        fmt::print(stderr, "frost: error: {}\n", e.what());
        return 1;
    }
    return 0;
}

} // namespace

// NOLINTNEXTLINE(misc-const-correctness): the standard signature
int main(int argc, char** argv) {
    try {
        return run_cli(argc, argv);
    } catch (const std::exception& e) {
        std::fputs("frost: error: ", stderr);
        std::fputs(e.what(), stderr);
        std::fputc('\n', stderr);
        return 1;
    } catch (...) {
        std::fputs("frost: error: unknown exception\n", stderr);
        return 1;
    }
}
