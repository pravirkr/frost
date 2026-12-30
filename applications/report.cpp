#include "report.hpp"

#include <algorithm>
#include <filesystem>
#include <string_view>

#include <fmt/core.h>
#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

#include <frost/pipeline/pipeline.hpp>

namespace frost::app {

namespace {

double gib(SizeType bytes) { return static_cast<double>(bytes) / 1073741824.0; }

std::string count(SizeType n, std::string_view noun) {
    return fmt::format("{} {}{}", n, noun, n == 1 ? "" : "s");
}

double mib(SizeType bytes) { return static_cast<double>(bytes) / 1048576.0; }

// File names without their directories; the first one stands for many.
std::string short_label(const config::InputConfig& input) {
    if (input.files.empty()) {
        return input_label(input);
    }
    const auto first =
        std::filesystem::path(input.files.front()).filename().string();
    return input.files.size() == 1
               ? first
               : fmt::format("{} and {}", first,
                             count(input.files.size() - 1, "more file"));
}

std::string observation(const psrio::BlockSource& source) {
    const auto nchans  = static_cast<double>(source.nchans());
    const double first = source.fch1() - (0.5 * source.foff());
    const double last  = first + (nchans * source.foff());
    auto out = fmt::format("{} channels, {:.6g}-{:.6g} MHz, {:.6g} us",
                           source.nchans(), std::min(first, last),
                           std::max(first, last), source.tsamp() * 1.0E6);
    // A live ring does not know its length.
    if (source.nsamples() > 0) {
        out +=
            fmt::format(", {:.1f} s", static_cast<double>(source.nsamples()) *
                                          source.tsamp());
    }
    return out;
}

void log_search(const config::PipelineConfig& cfg,
                const psrio::BlockSource& source,
                const pipeline::RunProfile& profile) {
    spdlog::info("Search: DM {:g}-{:g} ({} trials){}, boxcars to {} samples",
                 cfg.dedisp.dm_min, cfg.dedisp.dm_max, profile.dm_trials,
                 profile.planes.size() > 1 ? fmt::format(", {} sub-band planes",
                                                         profile.planes.size())
                                           : std::string(),
                 cfg.search.boxcar_max);
    const double coherent_dm =
        pipeline::resolve_coherent_dm(cfg.dedisp, source);
    const auto refdm = source.refdm();
    if (coherent_dm != 0.0) {
        spdlog::info("Channels coherently dedispersed to DM {:g}", coherent_dm);
    } else if (refdm && *refdm != 0.0) {
        spdlog::info("The input was coherently dedispersed to DM {:g}; "
                     "--coherent-dm auto models it",
                     *refdm);
    }
}

std::string device_label(const config::DedispConfig& cfg) {
    return cfg.device == dmt::Backend::kCPU
               ? fmt::format(
                     "cpu, {}",
                     count(static_cast<SizeType>(cfg.nthreads), "thread"))
               : std::string(dmt::to_string(cfg.device));
}

std::string memory_label(const pipeline::MemoryCheck& memory) {
    return memory.device_memory
               ? fmt::format("{:.1f} GiB device + {:.1f} GiB host memory "
                             "(estimated)",
                             gib(memory.estimate.total_bytes),
                             gib(memory.host_estimate.total_bytes))
               : fmt::format("{:.1f} GiB host memory (estimated)",
                             gib(memory.estimate.total_bytes));
}

void log_gulp(SizeType nsamps,
              double tsamp,
              const pipeline::MemoryCheck& memory) {
    spdlog::info("Gulp: {} samples ({:.1f} s){}", nsamps,
                 static_cast<double>(nsamps) * tsamp,
                 memory.subband_floor
                     ? fmt::format(", shortened from {} to save memory",
                                   memory.gulp_requested)
                     : std::string());
}

} // namespace

void setup_logging(int verbosity) {
    spdlog::set_level(verbosity <= 0   ? spdlog::level::warn
                      : verbosity == 1 ? spdlog::level::info
                                       : spdlog::level::debug);
    spdlog::set_pattern("[%Y-%m-%d %H:%M:%S] [%^%l%$] %v");
}

std::string input_label(const config::InputConfig& input) {
    return input.files.empty()
               ? fmt::format("PSRDADA key {}", input.dada_key)
               : fmt::format("{}", fmt::join(input.files, ", "));
}

void warn_memory(const pipeline::MemoryCheck& memory,
                 const std::string& share) {
    if (memory.lowered) {
        spdlog::warn("Default nsamps_gulp {} does not fit; using {} ({} memory "
                     "{:.1f} of {:.1f} GiB available{}{}; set --nsamps-gulp to "
                     "choose)",
                     memory.gulp_requested, memory.gulp_used,
                     memory.device_memory ? "device" : "host",
                     gib(memory.estimate.total_bytes),
                     gib(memory.available_bytes),
                     memory.device_memory
                         ? fmt::format(", host memory {:.1f} of {:.1f} GiB",
                                       gib(memory.host_estimate.total_bytes),
                                       gib(memory.host_available_bytes))
                         : std::string(),
                     share);
    }
    if (memory.host_exceeded) {
        spdlog::warn("Estimated host memory {:.1f} GiB at nsamps_gulp {} is "
                     "over 90% of the {:.1f} GiB available{} (input {:.1f}, "
                     "host RFI {:.1f} GiB); the job may be killed. A shorter "
                     "--nsamps-gulp needs less",
                     gib(memory.host_estimate.total_bytes), memory.gulp_used,
                     gib(memory.host_available_bytes), share,
                     gib(memory.host_estimate.input_bytes),
                     gib(memory.host_estimate.rfi_bytes));
    }
}

void log_plan(const config::PipelineConfig& cfg,
              const psrio::BlockSource& source,
              const pipeline::MemoryCheck& memory,
              const pipeline::RunProfile& profile) {
    spdlog::info("Input: {}", short_label(cfg.input));
    spdlog::info("Observation: {}", observation(source));
    log_search(cfg, source, profile);
    spdlog::info("Device: {}, {}", device_label(cfg.dedisp),
                 memory_label(memory));
    log_gulp(cfg.nsamps_gulp, source.tsamp(), memory);
}

void log_plan(const pipeline::MultiBeamPlan& plan,
              std::span<const config::InputConfig> inputs,
              const psrio::BlockSource& source,
              const pipeline::RunProfile& profile) {
    const auto& cfg    = plan.configs.front();
    const auto& memory = plan.checks.front();
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        spdlog::info("Input beam {}: {}", k + 1, short_label(inputs[k]));
    }
    spdlog::info("Observation: {}", observation(source));
    log_search(cfg, source, profile);
    if (plan.configs.size() > 1 && plan.engine_budget_bytes > 0) {
        auto total                      = memory;
        total.estimate.total_bytes      = 0;
        total.host_estimate.total_bytes = 0;
        for (const auto& check : plan.checks) {
            total.estimate.total_bytes += check.estimate.total_bytes;
            total.host_estimate.total_bytes += check.host_estimate.total_bytes;
        }
        spdlog::info("Device: {}, {} total (1 shared engine, {} beams)",
                     device_label(cfg.dedisp), memory_label(total),
                     plan.configs.size());
    } else {
        spdlog::info("Device: {}, {} per beam", device_label(cfg.dedisp),
                     memory_label(memory));
    }
    log_gulp(cfg.nsamps_gulp, source.tsamp(), memory);
}

void log_plan(const config::PipelineConfig& cfg,
              const psrio::BasebandSource& source,
              const pipeline::BasebandPipeline& pipeline) {
    const auto& plan    = pipeline.plan();
    const auto& profile = pipeline.profile();
    const double tbin   = plan.get_tbin();
    spdlog::info("Input: {}", short_label(cfg.input));
    spdlog::info("Observation: {} subbands of {:.4g} MHz, {:.6g}-{:.6g} MHz, "
                 "{} sideband, {} bits",
                 plan.get_nsub(), plan.get_bw_sub(), plan.get_f_min(),
                 plan.get_f_max(), config::to_string(cfg.baseband.sideband),
                 source.nbit());
    spdlog::info("Search: DM {:g}-{:g} ({} trials), {} channels, {:.4g} us, "
                 "boxcars to {} samples",
                 plan.get_dm_min(), plan.get_dm_max(), profile.dm_trials,
                 plan.get_nchans(), plan.get_tsamp() * 1.0E6,
                 cfg.search.boxcar_max);
    spdlog::info("Device: {}, {:.1f} GiB for the search engine",
                 device_label(cfg.dedisp), gib(profile.engine_reported_bytes));
    spdlog::info("Block: {:.3f} s, a new one every {:.3f} s",
                 static_cast<double>(plan.get_block_nsamps()) * tbin,
                 static_cast<double>(plan.get_stride_nsamps()) * tbin);
}

void Progress::log(const Totals& totals) {
    ++m_count;
    spdlog::info("{} {}: {:.1f} s of data, {}, {} so far; took {:.2f} s",
                 m_unit, m_count, totals.data_s,
                 count(totals.detections, "detection"),
                 count(totals.candidates, "candidate"), totals.wall_s - m_wall);
    m_wall = totals.wall_s;
}

void log_usage(const pipeline::RunProfile& profile) {
    spdlog::debug("Samples: {} read, {} searched", profile.samples_read,
                  profile.samples_searched);
    spdlog::debug("Detections dropped, weakest first: {} per DM trial, {} per "
                  "gulp",
                  profile.dropped_per_dm, profile.dropped_global);
    spdlog::debug("Pending candidates: {} at most",
                  profile.peak_pending_candidates);
    spdlog::debug("Memory used (MiB): input {:.1f}, host RFI {:.1f}, search "
                  "engine {:.1f}, post-processing {:.1f}, device RFI {:.1f}, "
                  "device upload {:.1f}",
                  mib(profile.input_reserved_bytes),
                  mib(profile.rfi_reserved_bytes),
                  mib(profile.engine_reported_bytes),
                  mib(profile.postprocess_reserved_bytes),
                  mib(profile.device_rfi_reserved_bytes),
                  mib(profile.device_upload_reserved_bytes));
}

Totals totals(const pipeline::RunProfile& profile) {
    Totals out{.data_s     = static_cast<double>(profile.samples_read) *
                             static_cast<double>(profile.tsamp),
               .detections = 0,
               .candidates = profile.candidates,
               .wall_s     = profile.wall_s};
    for (const auto& plane : profile.planes) {
        out.detections += plane.detected;
    }
    return out;
}

void print_result(const pipeline::RunProfile& profile,
                  const config::OutputConfig& output,
                  const std::string& prefix) {
    const std::filesystem::path dir(output.output_dir);
    const auto path =
        output.per_gulp_files ? dir / "*.cand" : dir / "candidates.cand";
    const auto sum = totals(profile);
    fmt::print("{}{} from {}\n", prefix, count(sum.candidates, "candidate"),
               count(sum.detections, "detection"));
    fmt::print("{}written to {} ({:.1f} s of data in {:.1f} s)\n", prefix,
               path.string(), sum.data_s, sum.wall_s);
    const auto& best = profile.best;
    if (sum.candidates > 0) {
        fmt::print("{}best: S/N {:.1f}, DM {:.2f}, t = {:.3f} s, width {}, "
                   "{:.6g}-{:.6g} MHz\n",
                   prefix, best.snr, best.dm, best.time_s,
                   count(best.width, "sample"), best.f_low_mhz,
                   best.f_high_mhz);
    }
    const auto& cut = profile.cutouts;
    if (cut.ring_bytes > 0) {
        const auto dropped = cut.dropped_evicted + cut.dropped_queue;
        fmt::print("{}{} written{}\n", prefix, count(cut.written, "cutout"),
                   dropped > 0 ? fmt::format(", {} dropped", dropped)
                               : std::string());
    }
}

} // namespace frost::app
