#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <frost/pipeline/memory.hpp>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <dmt/common/candidate.hpp>
#include <dmt/dmt.hpp>
#include <fmt/format.h>

#include <frost/output/cutout.hpp>
#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/search/candidate.hpp>
#include <frost/search/postprocess.hpp>

#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/device.hpp"
#include "lib/internal/engine_config.hpp"
#include "lib/internal/psrfits_raw.hpp"
#include "lib/internal/rfi_shared.hpp"

namespace frost::pipeline {

namespace {

constexpr SizeType kMiB = SizeType{1} << 20U;
constexpr SizeType kGiB = SizeType{1} << 30U;

// Runtime, plan tables and bounded RFI statistics, with 10% headroom below.
constexpr SizeType kFixedBase    = 64 * kMiB;
constexpr SizeType kGulpRounding = 1024;

SizeType saturating_mul(SizeType a, SizeType b) {
    if (a != 0 && b > std::numeric_limits<SizeType>::max() / a) {
        return std::numeric_limits<SizeType>::max();
    }
    return a * b;
}

SizeType saturating_add(SizeType a, SizeType b) {
    return b > std::numeric_limits<SizeType>::max() - a
               ? std::numeric_limits<SizeType>::max()
               : a + b;
}

SizeType saturating_sub(SizeType a, SizeType b) noexcept {
    return a > b ? a - b : 0;
}

SizeType round_up_gulp(SizeType n) {
    return saturating_mul((n + kGulpRounding - 1) / kGulpRounding,
                          kGulpRounding);
}

// The smallest gulp the Pipeline accepts (it must exceed max_delay +
// boxcar_max), rounded up to kGulpRounding.
SizeType round_floor_gulp(SizeType delay, SizeType boxcar_max) {
    const SizeType needed =
        saturating_add(saturating_add(delay, boxcar_max), 1);
    return std::max<SizeType>(round_up_gulp(needed), kGulpRounding);
}

namespace fs = std::filesystem;

constexpr SizeType kNoLimit = std::numeric_limits<SizeType>::max();
// cgroup v1 reports a huge page-aligned number rather than "max".
constexpr SizeType kV1Unlimited = SizeType{1} << 60U;

// Reads the first unsigned integer of a file, or `fallback`.
SizeType read_number(const fs::path& path, SizeType fallback) {
    std::ifstream in(path);
    std::string token;
    if (!(in >> token)) {
        return fallback;
    }
    try {
        return static_cast<SizeType>(std::stoull(token));
    } catch (const std::exception&) {
        return fallback; // "max"
    }
}

// Value of `key` in a "key value" file (memory.stat), or 0.
SizeType read_stat(const fs::path& path, std::string_view key) {
    std::ifstream in(path);
    std::string name;
    unsigned long long value = 0;
    while (in >> name >> value) {
        if (name == key) {
            return static_cast<SizeType>(value);
        }
    }
    return 0;
}

SizeType meminfo_available(const fs::path& proc_root) {
    std::ifstream in(proc_root / "meminfo");
    std::string key;
    while (in >> key) {
        unsigned long long kb = 0;
        if (key == "MemAvailable:" && (in >> kb)) {
            return static_cast<SizeType>(kb) * 1024;
        }
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

// This process's cgroup path for the v2 unified hierarchy (`v2`) or the
// v1 memory controller, from /proc/self/cgroup ("id:controllers:path").
std::string own_cgroup(const fs::path& proc_root, bool v2) {
    std::ifstream in(proc_root / "self" / "cgroup");
    std::string line;
    while (std::getline(in, line)) {
        const std::string_view sv(line);
        const auto c1 = sv.find(':');
        const auto c2 =
            c1 == std::string_view::npos ? c1 : sv.find(':', c1 + 1);
        if (c2 == std::string_view::npos) {
            continue;
        }
        const auto id   = sv.substr(0, c1);
        const auto ctrl = sv.substr(c1 + 1, c2 - c1 - 1);
        const auto path = sv.substr(c2 + 1);
        if (v2 && id == "0" && ctrl.empty()) {
            return std::string(path);
        }
        if (!v2) {
            std::size_t pos = 0;
            while (pos <= ctrl.size()) {
                const auto comma = ctrl.find(',', pos);
                const auto name  = ctrl.substr(
                    pos, comma == std::string_view::npos ? comma : comma - pos);
                if (name == "memory") {
                    return std::string(path);
                }
                if (comma == std::string_view::npos) {
                    break;
                }
                pos = comma + 1;
            }
        }
    }
    return {};
}

// Smallest room (limit minus non-reclaimable usage) over the cgroup at
// `rel` under `base` and each of its ancestors up to `base`. Page cache
// that the kernel can drop (`inactive_file`) does not count as used.
// kNoLimit when no level has a limit.
SizeType cgroup_room(const fs::path& base, const std::string& rel, bool v2) {
    if (!fs::exists(base)) {
        return kNoLimit;
    }
    fs::path dir = base / fs::path(rel).relative_path();
    if (!fs::exists(dir)) {
        dir = base; // a namespaced path that is not visible here
    }
    const char* limit_file = v2 ? "memory.max" : "memory.limit_in_bytes";
    const char* usage_file = v2 ? "memory.current" : "memory.usage_in_bytes";
    const char* cache_key  = v2 ? "inactive_file" : "total_inactive_file";
    const fs::path stop    = base.lexically_normal();
    SizeType room          = kNoLimit;
    while (true) {
        const SizeType limit = read_number(dir / limit_file, kNoLimit);
        if (limit < kV1Unlimited) {
            const SizeType used  = read_number(dir / usage_file, 0);
            const SizeType cache = read_stat(dir / "memory.stat", cache_key);
            const SizeType held  = saturating_sub(used, cache);
            room                 = std::min(room, saturating_sub(limit, held));
        }
        if (dir.lexically_normal() == stop || !dir.has_parent_path() ||
            dir.parent_path() == dir) {
            break;
        }
        dir = dir.parent_path();
    }
    return room;
}

std::string gib(SizeType bytes) {
    return fmt::format("{:.1f} GiB",
                       static_cast<double>(bytes) / static_cast<double>(kGiB));
}

// frost's own buffers in host memory for a CPU run at cfg.nsamps_gulp, without
// FDMTBoxcar: input, RFI and post-processing with the cutouts. GulpPrefetch
// uses two buffers with prefetch, one synchronously, next to the reader's own
// (`read_scratch_bytes`).
MemoryEstimate host_owned(const config::PipelineConfig& cfg,
                          SizeType nchans,
                          SizeType bytes_per_sample,
                          SizeType read_scratch_bytes,
                          SizeType rfi_scratch_bytes,
                          SizeType cutout_bytes) {
    MemoryEstimate out;
    out.input_bytes = saturating_add(
        saturating_mul(saturating_mul(cfg.async_io ? 2 : 1, bytes_per_sample),
                       cfg.nsamps_gulp),
        read_scratch_bytes);
    // --waterfall-nbits 8: the codes FDMTBoxcar reads, next to the float.
    if (cfg.search.waterfall_nbits == 8) {
        out.input_bytes = saturating_add(
            out.input_bytes, saturating_mul(nchans, cfg.nsamps_gulp));
    }
    // The cleaner's float work and normalized output, at least.
    const SizeType float_and_rows = saturating_mul(
        saturating_add(saturating_mul(2 * sizeof(float), nchans), 128),
        cfg.nsamps_gulp);
    out.rfi_bytes         = std::max(float_and_rows, rfi_scratch_bytes);
    out.postprocess_bytes = saturating_add(
        search::CandidatePostprocessPlan::estimate_memory(cfg.search),
        cutout_bytes);
    return out;
}

// Device RFI's chunk tables (per chunk of the row scan and channel):
// zdot sums and the two Kadane-channel states.
SizeType device_rfi_chunk_bytes(const config::PipelineConfig& cfg,
                                SizeType nchans,
                                SizeType gulp) {
    SizeType per_cell = 0;
    if (cfg.rfi.zero_dm == prepare::rfi::ZeroDMMode::kZdot) {
        per_cell += sizeof(prepare::rfi::detail::ZdotSums);
    }
    if (cfg.rfi.kadane_channel.enabled) {
        per_cell += 2 * sizeof(prepare::rfi::kernels::KadaneState);
    }
    return saturating_mul(
        saturating_mul(prepare::rfi::detail::chunk_count(gulp), nchans),
        per_cell);
}

// Calibration windows in `gulp`, as both RFI backends count them.
SizeType rfi_windows(const config::PipelineConfig& cfg,
                     const psrio::BlockSource& source,
                     SizeType gulp) {
    const auto window = std::max<SizeType>(
        5, static_cast<SizeType>(std::min(
               static_cast<double>(gulp),
               static_cast<double>(cfg.baseline_length) / source.tsamp())));
    return std::max<SizeType>(1, gulp / window);
}

// Whether RFI takes per-window channel moments.
bool channel_moments(const prepare::rfi::RfiConfig& rfi) {
    return rfi.moments.enabled || rfi.iqrm.enabled ||
           rfi.kadane_channel.enabled;
}

// frost's own device buffers on a GPU run at `gulp`: DeviceRfi's float
// waterfall handed to FDMTBoxcar, the raw block and its tables.
MemoryEstimate device_owned(const config::PipelineConfig& cfg,
                            const psrio::BlockSource& source,
                            SizeType gulp) {
    MemoryEstimate out;
    const auto nchans = static_cast<SizeType>(source.nchans());
    // With --waterfall-nbits 8 the device cleans the block into codes chunk
    // by chunk (below), unless a transform needs the whole float block.
    const bool codes = cfg.search.waterfall_nbits == 8;
    const auto chunk =
        device::codes_chunk(cfg.rfi, cfg.baseline_length, source.tsamp());
    const bool chunked = codes && chunk.chunk > 0;
    // Per sample: the raw row, the series of the row scan (zero-DM
    // detector, kept band mean, spread, Kadane-spectrum spans, time flags)
    // and, with polynomial zero-DM, one double coefficient per term (for
    // one chunk at a time when chunked).
    const SizeType poly_per_sample =
        cfg.rfi.zero_dm == prepare::rfi::ZeroDMMode::kPoly
            ? (cfg.rfi.zero_dm_degree + 1) * sizeof(double)
            : 0;
    const SizeType poly_fixed =
        chunked ? saturating_mul(poly_per_sample, std::min(gulp, chunk.chunk))
                : 0;
    const SizeType rfi_per_sample = saturating_add(
        source.bytes_per_sample(), 48 + (chunked ? 0 : poly_per_sample));
    const auto windows = rfi_windows(cfg, source, gulp);
    // Per window and channel: bandpass loc, scale and inverse scale, the
    // output calibration, the clipped moments and, when channel statistics
    // are on, the moment sums.
    const SizeType per_cell =
        (7 * sizeof(float)) + (channel_moments(cfg.rfi)
                                   ? sizeof(prepare::rfi::detail::MomentSums)
                                   : 0);
    // Three sampled-bandpass work arrays, then the tables per window.
    SizeType rfi_tables = saturating_add(
        saturating_add(
            saturating_mul(nchans, (SizeType{3} * 3125 * sizeof(float)) + 64),
            saturating_mul(saturating_mul(windows, nchans), per_cell)),
        saturating_add(device_rfi_chunk_bytes(cfg, nchans, gulp), poly_fixed));
    if (const auto raw = detail::psrfits_raw_layout(source)) {
        // DevicePsrfitsDecoder holds one raw chunk staging buffer plus the
        // calibration arrays of the SUBINT rows one chunk touches (at least
        // 2 MiB, the previous fixed headroom).
        const SizeType raw_stage = saturating_add(
            detail::psrfits_raw_chunk_bytes(*raw, gulp),
            std::max<SizeType>(
                detail::psrfits_raw_calibration_bytes(source, *raw, gulp),
                2 * kMiB));
        rfi_tables = saturating_add(rfi_tables, raw_stage);
    }
    // The waterfall FDMTBoxcar reads: float, or with --waterfall-nbits 8
    // the codes, cleaned chunk by chunk through a float scratch of one chunk
    // and its halo. Zero-DM subtract and zdot clean the whole
    // float block first and keep it beside the codes.
    const SizeType cell =
        codes ? (chunked ? 1 : sizeof(float) + 1) : sizeof(float);
    const SizeType scratch =
        chunked ? saturating_mul(saturating_mul(nchans, sizeof(float)),
                                 std::min(gulp, saturating_add(chunk.chunk,
                                                               2 * chunk.halo)))
                : 0;
    out.input_bytes = saturating_add(
        saturating_mul(saturating_mul(cell, nchans), gulp), scratch);
    out.rfi_bytes =
        saturating_add(rfi_tables, saturating_mul(rfi_per_sample, gulp));
    if (cfg.cutout.enabled) {
        out.postprocess_bytes = output::cutout::device_work_bytes(
            cfg.cutout, nchans, cfg.search.subband_levels > 0);
    }
    return out;
}

// Host memory of a GPU run at `gulp`: raw input buffers, device RFI's
// downloaded reductions, FDMTBoxcar's host side (`engine_bytes`) and
// post-processing.
MemoryEstimate gpu_host_estimate(const config::PipelineConfig& cfg,
                                 const psrio::BlockSource& source,
                                 SizeType gulp,
                                 SizeType engine_bytes) {
    MemoryEstimate est;
    const auto nchans    = static_cast<SizeType>(source.nchans());
    SizeType fixed_input = 0; // the part of the input a longer gulp keeps
    if (const auto raw = detail::psrfits_raw_layout(source)) {
        // GPU raw PSRFITS path streams through a small pinned chunk ring
        // (1 or 2 chunks) instead of holding whole float32 gulps on the host.
        const SizeType chunk = detail::psrfits_raw_chunk_bytes(*raw, gulp);
        const SizeType ring  = saturating_mul(cfg.async_io ? 2 : 1, chunk);
        est.input_bytes      = saturating_add(ring, 4 * kMiB);
        const bool full =
            detail::psrfits_raw_chunk_bytes(*raw, gulp + 1) == chunk;
        fixed_input = full ? est.input_bytes : 4 * kMiB;
    } else {
        const SizeType raw_per_sample =
            saturating_mul(cfg.async_io ? 2 : 1, source.bytes_per_sample());
        const SizeType scratch = detail::host_read_scratch_bytes(source, gulp);
        est.input_bytes =
            saturating_add(saturating_mul(raw_per_sample, gulp), scratch);
        if (detail::host_read_scratch_bytes(source, gulp + 1) == scratch) {
            fixed_input = scratch;
        }
    }
    // RFI runs on the device; the host keeps only the downloaded reductions
    // (per-sample series and flags, chunk tables, and per window and channel
    // the moment sums, scale and clipped moments of the channel statistics).
    const SizeType per_cell =
        channel_moments(cfg.rfi)
            ? sizeof(prepare::rfi::detail::MomentSums) + sizeof(float) +
                  (cfg.rfi.kadane_channel.enabled ? 2 * sizeof(float) : 0)
            : 0;
    est.rfi_bytes = saturating_add(
        saturating_add(saturating_mul(gulp, 16),
                       device_rfi_chunk_bytes(cfg, nchans, gulp)),
        saturating_mul(saturating_mul(rfi_windows(cfg, source, gulp), nchans),
                       per_cell));
    // dmt's host bytes (plan copies, result storage) and plan tables, from
    // the caller.
    est.fdmt_bytes        = engine_bytes;
    auto at_gulp          = cfg;
    at_gulp.nsamps_gulp   = gulp;
    est.postprocess_bytes = saturating_add(
        search::CandidatePostprocessPlan::estimate_memory(cfg.search),
        output::estimate_cutout_memory(at_gulp, source));
    const SizeType grows = saturating_add(est.input_bytes - fixed_input,
                                          est.rfi_bytes); // with the gulp
    const SizeType fixed =
        saturating_add(saturating_add(kFixedBase, fixed_input),
                       saturating_add(est.fdmt_bytes, est.postprocess_bytes));
    est.per_sample_bytes = gulp ? saturating_add(grows, grows / 10) / gulp : 0;
    est.fixed_bytes      = saturating_add(fixed, fixed / 10);
    est.total_bytes =
        saturating_add(saturating_add(grows, grows / 10), est.fixed_bytes);
    const auto components =
        saturating_add(saturating_add(est.input_bytes, est.rfi_bytes),
                       saturating_add(est.fdmt_bytes, est.postprocess_bytes));
    est.reserve_bytes = saturating_sub(est.total_bytes, components);
    return est;
}

} // namespace

SizeType
engine::available_host_memory(const std::filesystem::path& proc_root,
                              const std::filesystem::path& cgroup_root) {
    SizeType avail = meminfo_available(proc_root);
    // cgroup v2 (unified), then the v1 memory controller.
    SizeType room = cgroup_room(cgroup_root, own_cgroup(proc_root, true), true);
    if (room == kNoLimit) {
        room = cgroup_room(cgroup_root / "memory", own_cgroup(proc_root, false),
                           false);
    }
    if (room != kNoLimit) {
        avail = avail == 0 ? room : std::min(avail, room);
    }
    return avail;
}

SizeType available_host_memory() {
#ifdef __APPLE__
    const auto host = mach_host_self();
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_size          = 0;
    const auto page_status       = host_page_size(host, &page_size);
    const auto vm_status         = host_statistics64(
        host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (page_status != KERN_SUCCESS || vm_status != KERN_SUCCESS) {
        return 0;
    }
    return saturating_mul(saturating_add(vm.free_count, vm.inactive_count),
                          page_size);
#else
    return engine::available_host_memory("/proc", "/sys/fs/cgroup");
#endif
}

SizeType engine::memory_pool_bytes(const config::PipelineConfig& cfg,
                                   SizeType available_bytes) {
    SizeType pool = available_bytes;
    if (pool == 0) {
        pool = cfg.dedisp.device != dmt::Backend::kCPU
                   ? available_device_memory({.backend = cfg.dedisp.device,
                                              .device  = cfg.dedisp.device_id})
                   : pipeline::available_host_memory();
    }
    const SizeType limit = saturating_mul(cfg.memory_limit_mib, kMiB);
    if (limit == 0) {
        return pool;
    }
    return pool != 0 ? std::min(pool, limit) : limit;
}

namespace {

// One gulp length, planned: frost's own buffers in each pool, FDMTBoxcar's
// exact allocation from dmt::FDMTBoxcar::estimate_memory() with the budget
// it will be given, and whether that fits the selected pool.
struct GulpPlan {
    bool fits = false;
    std::string why; // why it does not fit, when it does not
    // Of the FDMT plan, the same at every gulp.
    SizeType ndm   = 0;
    SizeType delay = 0;
    MemoryEstimate estimate;
    MemoryEstimate host; // GPU runs: host memory of the run
    std::string search_path;
    SizeType search_chunk   = 0;
    SizeType search_latency = 0;
};

// Largest `nsamps_gulp` whose estimate fits in `budget_bytes`; 0 when even a
// gulp of 1 sample does not.
SizeType max_gulp_within(const MemoryEstimate& estimate,
                         SizeType budget_bytes) {
    if (budget_bytes <= estimate.fixed_bytes ||
        estimate.per_sample_bytes == 0) {
        return 0;
    }
    return (budget_bytes - estimate.fixed_bytes) / estimate.per_sample_bytes;
}

// Sizes gulps for one configuration and input. Each plan() builds an FDMT
// plan and asks dmt for its estimate (a few seconds on wide bands), so
// check_memory() calls it only a handful of times.
class Planner {
public:
    Planner(const config::PipelineConfig& cfg,
            const psrio::BlockSource& source,
            SizeType pool)
        : m_cfg(cfg),
          m_source(source),
          m_device(cfg.dedisp.device != dmt::Backend::kCPU),
          m_room(pool - (pool / 10)),
          m_pool(pool),
          m_threads(
              static_cast<SizeType>(engine::effective_threads(m_cfg.dedisp))),
          m_nchans(static_cast<SizeType>(source.nchans())) {
        // The constructor mask, as Pipeline passes it (static zaps and kill
        // files): on the CPU a non-empty one adds dmt's staging block.
        const auto layout = rfi_block_layout(source, cfg.nsamps_gulp);
        prepare::rfi::detail::validate_cleaner(cfg.rfi, layout,
                                               cfg.baseline_length);
        const auto picked = engine::fdmt_kill_mask(
            prepare::rfi::detail::static_mask(cfg.rfi, layout),
            std::vector<uint8_t>(m_nchans, 1U), source.foff() < 0.0,
            m_kill_mask);
        if (picked.empty()) {
            m_kill_mask.clear();
        }
    }

    [[nodiscard]] SizeType room() const noexcept { return m_room; }
    [[nodiscard]] SizeType pool() const noexcept { return m_pool; }

    // frost's own bytes in the selected pool at `gulp`, with 10% headroom.
    [[nodiscard]] SizeType owned(SizeType gulp) const {
        const auto e         = own_estimate(gulp);
        const SizeType bytes = saturating_add(
            kFixedBase,
            saturating_add(saturating_add(e.input_bytes, e.rfi_bytes),
                           e.postprocess_bytes));
        return saturating_add(bytes, bytes / 10);
    }

    // max_memory_bytes for FDMTBoxcar at `gulp`; 0 when frost's own
    // buffers leave nothing.
    [[nodiscard]] SizeType dmt_budget(SizeType gulp) const {
        if (m_pool == 0) {
            return dmt::algorithms::kFDMTDefaultMaxMemory; // unknown
        }
        return saturating_sub(m_room, owned(gulp));
    }

    [[nodiscard]] GulpPlan plan(SizeType gulp) const {
        auto trial        = m_cfg;
        trial.nsamps_gulp = gulp;
        const auto fdmt =
            make_dmt_fdmt_plan(make_dedisp_plan_config(trial, m_source));
        GulpPlan out;
        out.ndm         = fdmt.get_dm_grid_final().size();
        out.delay       = engine::plan_lag(fdmt);
        auto const own  = own_estimate(gulp);
        out.estimate    = own;
        const auto room = dmt_budget(gulp);
        if (room == 0) {
            out.why = fmt::format(
                "frost's own {} buffers need about {} at nsamps_gulp {}, "
                "leaving nothing of the {} available (90% of {}) for "
                "FDMTBoxcar",
                m_device ? "device" : "host", gib(owned(gulp)), gulp,
                gib(m_room), gib(m_pool));
            finish(out, gulp, own, 0, 0);
            return out;
        }
        // A build without this GPU backend (CPU-only tests planning a GPU
        // run) sizes the CPU engine instead: same plan, comparable memory.
        const auto exec = engine_exec();
        try {
            const auto est = dmt::algorithms::FDMTBoxcar::estimate_memory(
                fdmt, engine::boxcar_config(m_cfg.search), true, exec, 1,
                dmt::algorithms::kFDMTAutoFuse, 0, room, m_kill_mask);
            const SizeType selected = exec.backend == dmt::Backend::kCPU
                                          ? est.usage.total()
                                          : est.usage.budgeted();
            const SizeType host_side =
                exec.backend == dmt::Backend::kCPU ? 0 : est.usage.host;
            out.fits           = true;
            out.search_path    = est.selected_path;
            out.search_chunk   = est.chunk_nsamps;
            out.search_latency = static_cast<SizeType>(est.search_latency);
            finish(out, gulp, own, selected,
                   saturating_add(host_side,
                                  fdmt.get_container().get_memory_usage()));
        } catch (const std::invalid_argument& e) {
            out.why = fmt::format(
                "frost's own {} buffers take {} and FDMTBoxcar does not fit "
                "the {} left for it: {}",
                m_device ? "device" : "host", gib(owned(gulp)), gib(room),
                e.what());
            finish(out, gulp, own, 0, fdmt.get_container().get_memory_usage());
        }
        return out;
    }

    // The smallest pool that plans at `gulp`: frost's buffers plus
    // FDMTBoxcar's minimum, over the 90% handed out (pool - pool / 10).
    [[nodiscard]] MinimumMemory minimum(SizeType gulp) const {
        MinimumMemory out;
        auto trial        = m_cfg;
        trial.nsamps_gulp = gulp;
        const auto fdmt =
            make_dmt_fdmt_plan(make_dedisp_plan_config(trial, m_source));
        const auto exec = engine_exec();
        const auto est  = dmt::algorithms::FDMTBoxcar::estimate_minimum_memory(
            fdmt, engine::boxcar_config(m_cfg.search), true, exec, 1,
            dmt::algorithms::kFDMTAutoFuse, 0, m_kill_mask);
        out.owned_bytes     = owned(gulp);
        out.engine_bytes    = est.max_memory_bytes;
        out.search_path     = est.selected_path;
        out.search_chunk    = est.chunk_nsamps;
        const SizeType need = saturating_add(out.owned_bytes, out.engine_bytes);
        // Smallest pool with pool - pool / 10 >= need.
        SizeType pool = need / 9 * 10;
        while (pool - (pool / 10) < need) {
            ++pool;
        }
        while (pool > 0 && (pool - 1) - ((pool - 1) / 10) >= need) {
            --pool;
        }
        out.memory_mib = (pool + kMiB - 1) / kMiB;
        return out;
    }

private:
    // The engine's execution, as plan() sizes it.
    [[nodiscard]] dmt::Exec engine_exec() const {
        auto exec = engine::execution(m_cfg.dedisp);
        if (!dmt::is_available(exec.backend)) {
            exec.backend = dmt::Backend::kCPU;
        }
        return exec;
    }

    // frost's own components in the selected pool (no FDMTBoxcar).
    [[nodiscard]] MemoryEstimate own_estimate(SizeType gulp) const {
        if (m_device) {
            return device_owned(m_cfg, m_source, gulp);
        }
        auto trial        = m_cfg;
        trial.nsamps_gulp = gulp;
        const auto rfi    = prepare::rfi::RFICleaner::estimate_memory(
            m_cfg.rfi, rfi_block_layout(m_source, gulp), m_cfg.baseline_length,
            m_threads);
        return host_owned(trial, m_nchans,
                          static_cast<SizeType>(m_source.bytes_per_sample()),
                          detail::host_read_scratch_bytes(m_source, gulp), rfi,
                          output::estimate_cutout_memory(trial, m_source));
    }

    // Totals: frost's components with 10% headroom plus FDMTBoxcar's exact
    // bytes (`engine`, in the selected pool; drain() allocates nothing
    // beyond them). On a GPU also the host side (`engine_host`: dmt's host
    // bytes and plan tables).
    void finish(GulpPlan& out,
                SizeType gulp,
                const MemoryEstimate& own,
                SizeType engine,
                SizeType engine_host) const {
        auto& e         = out.estimate;
        e               = own;
        e.fdmt_bytes    = engine;
        const auto mine = owned(gulp);
        e.total_bytes   = saturating_add(mine, e.fdmt_bytes);
        const auto components =
            saturating_add(saturating_add(e.input_bytes, e.rfi_bytes),
                           saturating_add(e.fdmt_bytes, e.postprocess_bytes));
        e.reserve_bytes = saturating_sub(e.total_bytes, components);
        // Bytes per gulp sample, from the slope between this gulp and twice
        // it (a buffer that is full by now no longer grows), and the rest.
        // Only frost's buffers grow with the gulp: FDMTBoxcar works in chunks.
        const SizeType growth = saturating_sub(owned(2 * gulp), mine);
        e.per_sample_bytes    = gulp > 0 ? growth / gulp : 0;
        e.fixed_bytes         = saturating_sub(
            e.total_bytes, saturating_mul(e.per_sample_bytes, gulp));
        if (m_device) {
            out.host = gpu_host_estimate(m_cfg, m_source, gulp, engine_host);
        }
    }

    const config::PipelineConfig& m_cfg;
    const psrio::BlockSource& m_source;
    bool m_device;
    SizeType m_room;
    SizeType m_pool;
    SizeType m_threads;
    SizeType m_nchans;
    std::vector<uint8_t> m_kill_mask;
};

} // namespace

SizeType engine::own_memory_bytes(const config::PipelineConfig& cfg,
                                  const psrio::BlockSource& source,
                                  SizeType gulp) {
    return Planner(cfg, source, 0).owned(gulp);
}

SizeType floor_gulp(const config::PipelineConfig& cfg,
                    const psrio::BlockSource& source) {
    const auto fdmt = make_dmt_fdmt_plan(make_dedisp_plan_config(cfg, source));
    return round_floor_gulp(engine::plan_lag(fdmt), cfg.search.boxcar_max);
}

MemoryCheck check_memory(config::PipelineConfig& cfg,
                         const psrio::BlockSource& source,
                         bool gulp_is_default,
                         SizeType available_bytes,
                         SizeType available_host_bytes) {
    MemoryCheck out;
    cfg.validate();
    out.device_memory   = cfg.dedisp.device != dmt::Backend::kCPU;
    out.gulp_requested  = cfg.nsamps_gulp;
    out.gulp_used       = cfg.nsamps_gulp;
    out.available_bytes = engine::memory_pool_bytes(cfg, available_bytes);
    if (out.device_memory) {
        // A GPU run also holds raw input, host RFI work, plan tables and
        // candidates in host memory; a batch job is killed when they exceed
        // its cgroup, so they are checked too.
        out.host_available_bytes = available_host_bytes != 0
                                       ? available_host_bytes
                                       : available_host_memory();
    }
    const SizeType host_room =
        out.host_available_bytes - (out.host_available_bytes / 10);
    const Planner planner(cfg, source, out.available_bytes);
    const auto host_ok = [&](const GulpPlan& p) {
        return !out.device_memory || out.host_available_bytes == 0 ||
               p.host.total_bytes <= host_room;
    };
    const auto record = [&](const GulpPlan& p) {
        out.estimate       = p.estimate;
        out.host_estimate  = p.host;
        out.search_path    = p.search_path;
        out.search_chunk   = p.search_chunk;
        out.search_latency = p.search_latency;
    };
    // Only on the refusal path: a few seconds on wide bands.
    const auto smallest = [&](SizeType gulp) {
        try {
            const auto m = planner.minimum(gulp);
            return fmt::format(
                "; the smallest --memory-mib for nsamps_gulp {} is {} (frost "
                "{}, FDMTBoxcar {})",
                gulp, m.memory_mib, gib(m.owned_bytes), gib(m.engine_bytes));
        } catch (const std::exception&) {
            return std::string();
        }
    };

    // `cfg` changes only on return: a refused run keeps its gulp.
    SizeType gulp  = cfg.nsamps_gulp;
    auto requested = planner.plan(gulp);
    // For a default sub-band gulp, keep 262144 when it fits comfortably
    // (<= 50% of the pool and within host memory): short gulps multiply
    // per-call candidate emissions into host clustering on RFI-heavy bands.
    // When 262144 is heavy for the pool (e.g. wide-band Parkes UWL depth 4),
    // drop toward max(floor_gulp, 4 * baseline_length) before falling back to
    // binary search down to floor_gulp.
    if (gulp_is_default && cfg.search.subband_levels > 0 &&
        out.available_bytes > 0 &&
        (!requested.fits || !host_ok(requested) ||
         requested.estimate.total_bytes > out.available_bytes / 2)) {
        const SizeType floor =
            round_floor_gulp(requested.delay, cfg.search.boxcar_max);
        const double baseline_samps =
            source.tsamp() > 0.0
                ? std::ceil((4.0 * static_cast<double>(cfg.baseline_length)) /
                            source.tsamp())
                : 0.0;
        const SizeType min_baseline =
            baseline_samps > 0.0 &&
                    baseline_samps < static_cast<double>(cfg.nsamps_gulp)
                ? round_up_gulp(static_cast<SizeType>(baseline_samps))
                : cfg.nsamps_gulp;
        const SizeType target = std::max(floor, min_baseline);
        if (target < gulp) {
            gulp      = target;
            requested = planner.plan(gulp);
        }
    }
    // An unknown pool is not enforced: do not guess.
    const bool device_ok = out.available_bytes == 0 || requested.fits;
    if (device_ok && host_ok(requested)) {
        record(requested);
        out.subband_floor = gulp < cfg.nsamps_gulp;
        out.gulp_used     = gulp;
        cfg.nsamps_gulp   = gulp;
        return out;
    }
    // Host memory of a GPU run may shorten a default gulp but never refuses
    // a run: an explicit gulp, or one already at the floor, is reported in
    // `host_exceeded` for the caller to warn about.
    if (device_ok && !gulp_is_default) {
        record(requested);
        out.host_exceeded = true;
        return out;
    }
    // The gulp must exceed max_delay + boxcar_max (the Pipeline constructor
    // refuses anything smaller), so never lower it below that.
    const SizeType min_gulp =
        round_floor_gulp(requested.delay, cfg.search.boxcar_max);
    const std::string pool_name = out.device_memory ? "device" : "host";
    // Without FDMTBoxcar (it did not fit) the total is frost's share only,
    // so name no total then: the reason gives both shares.
    const std::string what = fmt::format(
        "{} for {} channels, {} DM trials and nsamps_gulp {} does not fit "
        "the {} available (90% of {}){}",
        requested.fits ? fmt::format("estimated {} memory {}", pool_name,
                                     gib(requested.estimate.total_bytes))
                       : fmt::format("{} memory", pool_name),
        source.nchans(), requested.ndm, gulp, gib(planner.room()),
        gib(out.available_bytes),
        requested.why.empty() ? std::string{}
                              : fmt::format(": {}", requested.why));

    // FDMTBoxcar's own memory barely depends on the gulp, frost's grows in
    // proportion to it: plan the floor once, solve for the gulp that fills
    // each pool, then confirm (shortening by 10% while it does not fit).
    const auto at_floor = planner.plan(min_gulp);
    if (out.available_bytes != 0 && !at_floor.fits) {
        throw std::runtime_error(fmt::format(
            "{}; not even nsamps_gulp {} (about max_delay {} + boxcar_max {}) "
            "fits{}. Reduce dm_max or boxcar_max, use fewer channels, or use a "
            "larger machine (or raise --memory-mib)",
            what, min_gulp, requested.delay, cfg.search.boxcar_max,
            smallest(gulp_is_default ? min_gulp : gulp)));
    }
    SizeType guess = gulp;
    if (out.available_bytes != 0) {
        guess =
            std::min(guess, max_gulp_within(at_floor.estimate, planner.room()));
    }
    const bool host_limited =
        out.device_memory && out.host_available_bytes != 0 && gulp_is_default;
    if (host_limited) {
        guess = std::min(guess, max_gulp_within(at_floor.host, host_room));
    }
    guess = std::max(min_gulp, (guess / kGulpRounding) * kGulpRounding);

    GulpPlan chosen = at_floor;
    SizeType used   = min_gulp;
    for (int attempt = 0; attempt < 6 && guess > min_gulp; ++attempt) {
        auto trial = planner.plan(guess);
        if ((out.available_bytes == 0 || trial.fits) &&
            (!host_limited || host_ok(trial))) {
            chosen = std::move(trial);
            used   = guess;
            break;
        }
        guess = std::max(min_gulp, ((guess - (guess / 10)) / kGulpRounding) *
                                       kGulpRounding);
    }
    if (!gulp_is_default) {
        throw std::runtime_error(fmt::format(
            "{}; the largest nsamps_gulp that fits is about {}{} (or reduce "
            "dm_max)",
            what, used, smallest(gulp)));
    }
    // The device fits at the floor; host memory may still not.
    out.host_exceeded = !host_ok(chosen);
    cfg.nsamps_gulp   = used;
    out.gulp_used     = used;
    out.lowered       = true;
    record(chosen);
    return out;
}

MinimumMemory minimum_memory(const config::PipelineConfig& cfg,
                             const psrio::BlockSource& source) {
    cfg.validate();
    // The pool size does not change frost's buffers or dmt's minimum.
    const Planner planner(cfg, source, 0);
    return planner.minimum(cfg.nsamps_gulp);
}

SizeType engine_memory_budget(const config::PipelineConfig& cfg,
                              const psrio::BlockSource& source,
                              SizeType available_bytes) {
    const Planner planner(cfg, source,
                          engine::memory_pool_bytes(cfg, available_bytes));
    const SizeType budget = planner.dmt_budget(cfg.nsamps_gulp);
    if (budget == 0) {
        throw std::runtime_error(fmt::format(
            "frost's own {} buffers need about {} at nsamps_gulp {}, leaving "
            "nothing of the {} available (90% of {}) for FDMTBoxcar; lower "
            "nsamps_gulp or raise the memory limit",
            cfg.dedisp.device != dmt::Backend::kCPU ? "device" : "host",
            gib(planner.owned(cfg.nsamps_gulp)), cfg.nsamps_gulp,
            gib(planner.room()), gib(planner.pool())));
    }
    return budget;
}

SizeType available_device_memory(dmt::Exec exec) {
#ifdef FROST_ENABLE_GPU
    if (exec.backend != dmt::Backend::kCPU) {
        return device::available_memory(exec.backend, exec.device);
    }
#else
    (void)exec;
#endif
    return 0;
}
} // namespace frost::pipeline
