// Memory pre-flight: the estimate tracks stage workspaces and the check
// refuses, or lowers a default gulp, before anything is allocated.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <dmt/algorithms/fdmt_boxcar.hpp>
#include <omp.h>

#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/input.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/pipeline.hpp>

#include "support/fake_filterbank.hpp"
#include "support/fake_psrfits.hpp"
#include "support/temp_dir.hpp"

using Catch::Matchers::ContainsSubstring;
using frost::SizeType;
using frost::config::PipelineConfig;
using frost::pipeline::check_host_memory;
using frost::pipeline::estimate_host_memory;
using frost::pipeline::max_gulp_within;

namespace {

constexpr SizeType kMiB = SizeType{1} << 20U;
constexpr SizeType kGiB = SizeType{1} << 30U;

} // namespace

TEST_CASE("estimate_host_memory counts normalized input and engine state",
          "[memory]") {
    PipelineConfig cfg;
    cfg.search.boxcar_max = 128;
    cfg.nsamps_gulp       = 8192;
    const auto base       = estimate_host_memory(cfg, 6656, 338, 6656, 16);
    CHECK(base.per_sample_bytes >= 10 * 6656);
    // Streaming FDMTBoxcar allocates no full DM-time output plane: increasing
    // ndm affects only fixed boxcar history, peaks and lookup tables.
    const auto more_dm = estimate_host_memory(cfg, 6656, 676, 6656, 16);
    CHECK(more_dm.per_sample_bytes == base.per_sample_bytes);
    CHECK(more_dm.fixed_bytes > base.fixed_bytes);
    const auto state =
        estimate_host_memory(cfg, 6656, 338, 6656, 16, 128 * kMiB, 32 * kMiB);
    CHECK(state.fixed_bytes >= base.fixed_bytes + 160 * kMiB);
    const auto single = estimate_host_memory(cfg, 6656, 338, 6656, 1);
    CHECK(single.per_sample_bytes == base.per_sample_bytes);
    CHECK(single.fixed_bytes < base.fixed_bytes);
    cfg.search.max_candidates *= 2;
    CHECK(estimate_host_memory(cfg, 6656, 338, 6656, 16).fixed_bytes >
          base.fixed_bytes);
}

TEST_CASE("max_gulp_within inverts the estimate", "[memory]") {
    PipelineConfig cfg;
    cfg.search.boxcar_max = 128;
    cfg.nsamps_gulp       = 4096;
    const auto est        = estimate_host_memory(cfg, 3328, 524, 3328, 16);
    const auto gulp       = max_gulp_within(est, 8 * kGiB);
    cfg.nsamps_gulp       = gulp;
    const auto at_gulp    = estimate_host_memory(cfg, 3328, 524, 3328, 16);
    CHECK(at_gulp.total_bytes <= 8 * kGiB + kGiB / 8); // slot term moves a bit
    CHECK(gulp > 30000);
    CHECK(max_gulp_within(est, est.fixed_bytes) == 0);
}

TEST_CASE("memory fallback budgets staggered sub-band planes", "[memory]") {
    PipelineConfig cfg;
    cfg.search.boxcar_max = 16;
    for (const auto depth : {0U, 1U, 2U}) {
        cfg.search.subband_levels = depth;
        const SizeType planes     = depth == 0 ? 1 : depth == 1 ? 4 : 11;
        const auto fallback       = estimate_host_memory(cfg, 16, 10, 16, 1);
        const auto exact_bound =
            estimate_host_memory(cfg, 16, 10, 16, 1, 0, 0, 10 * planes);
        CHECK(fallback.total_bytes == exact_bound.total_bytes);
    }
}

TEST_CASE("check_host_memory lowers a default gulp and refuses an explicit one",
          "[memory][robust]") {
    const auto dir = frost::test::unique_temp_dir("memory");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 512;
    spec.nsamps      = 4096;
    spec.noise_sigma = 5.0F;
    const auto fil   = frost::testing::write_fake_filterbank(
        (dir / "m.fil").string(), spec, {});
    frost::config::InputConfig in;
    in.files    = {fil};
    auto source = frost::pipeline::open_input(in);

    PipelineConfig cfg; // default gulp 262144
    cfg.dedisp.dm_max     = 50.0F;
    cfg.search.boxcar_max = 64;

    // Ample memory: unchanged.
    auto roomy = cfg;
    auto ok    = check_host_memory(roomy, source, true, 1024 * kGiB);
    CHECK_FALSE(ok.lowered);
    CHECK(roomy.nsamps_gulp == cfg.nsamps_gulp);

    // 2 GiB available: the default gulp is lowered to fit.
    auto small = cfg;
    auto lower = check_host_memory(small, source, true, 2 * kGiB);
    CHECK(lower.lowered);
    CHECK(small.nsamps_gulp < cfg.nsamps_gulp);
    CHECK(small.nsamps_gulp % 1024 == 0);
    CHECK(lower.estimate.total_bytes <= (2 * kGiB) - ((2 * kGiB) / 10));

    // The same shortfall with an explicit gulp is an error that names the fix.
    auto explicit_cfg = cfg;
    CHECK_THROWS_WITH(check_host_memory(explicit_cfg, source, false, 2 * kGiB),
                      ContainsSubstring("largest nsamps_gulp that fits"));
    CHECK(explicit_cfg.nsamps_gulp == cfg.nsamps_gulp);

    // Nothing fits at all.
    auto tiny = cfg;
    CHECK_THROWS_WITH(check_host_memory(tiny, source, true, 64 * kMiB),
                      ContainsSubstring("not even nsamps_gulp"));
}

namespace {

void write_file(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

std::string bytes(SizeType value) { return std::to_string(value) + "\n"; }

} // namespace

TEST_CASE("available_host_memory follows this process's cgroup",
          "[memory][robust]") {
    const auto root = frost::test::unique_temp_dir("memory_cgroup");
    const auto proc = root / "proc";
    const auto cg   = root / "cgroup";
    write_file(proc / "meminfo", "MemTotal: 209715200 kB\n"
                                 "MemAvailable: 104857600 kB\n");
    using frost::pipeline::available_host_memory;

    SECTION("no cgroup limit: MemAvailable") {
        write_file(proc / "self" / "cgroup", "0::/\n");
        write_file(cg / "memory.max", "max\n");
        CHECK(available_host_memory(proc, cg) == 100 * kGiB);
    }
    SECTION("v2: the tightest ancestor limit, page cache not counted") {
        write_file(proc / "self" / "cgroup", "0::/user.slice/job\n");
        write_file(cg / "memory.max", "max\n");
        write_file(cg / "user.slice" / "memory.max", bytes(8 * kGiB));
        write_file(cg / "user.slice" / "memory.current", bytes(3 * kGiB));
        write_file(cg / "user.slice" / "memory.stat",
                   "anon 1073741824\ninactive_file " + bytes(2 * kGiB));
        write_file(cg / "user.slice" / "job" / "memory.max", "max\n");
        CHECK(available_host_memory(proc, cg) == 7 * kGiB);
    }
    SECTION("v1: the memory controller's own path") {
        write_file(proc / "self" / "cgroup",
                   "5:cpu,cpuacct:/other\n4:memory:/slurm/job1\n");
        write_file(cg / "memory" / "memory.limit_in_bytes",
                   "9223372036854771712\n");
        const auto job = cg / "memory" / "slurm" / "job1";
        write_file(job / "memory.limit_in_bytes", bytes(4 * kGiB));
        write_file(job / "memory.usage_in_bytes", bytes(kGiB));
        write_file(job / "memory.stat",
                   "cache 1\ntotal_inactive_file " + bytes(kGiB / 2));
        CHECK(available_host_memory(proc, cg) == (3 * kGiB) + (kGiB / 2));
    }
    std::filesystem::remove_all(root);
}

TEST_CASE("check_host_memory never lowers the gulp below max_delay + "
          "boxcar_max",
          "[memory][robust]") {
    const auto dir = frost::test::unique_temp_dir("memory_delay");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans      = 512;
    spec.nsamps      = 1024;
    spec.fch1        = 1400.0;
    spec.foff        = -1.0;
    spec.noise_sigma = 5.0F;
    const auto fil   = frost::testing::write_fake_filterbank(
        (dir / "d.fil").string(), spec, {});
    frost::config::InputConfig in;
    in.files    = {fil};
    auto source = frost::pipeline::open_input(in);

    PipelineConfig cfg; // default gulp 262144
    cfg.dedisp.dm_max     = 2000.0F;
    cfg.search.boxcar_max = 64;
    const auto engine     = frost::pipeline::make_dmt_fdmt_plan(
        frost::pipeline::make_dedisp_plan_config(cfg, source));
    const SizeType needed = engine.get_dt_max() + cfg.search.boxcar_max;
    REQUIRE(needed > 4096); // multiple 1024-sample rounding steps

    bool lowered = false;
    bool refused = false;
    for (SizeType mib = 256; mib <= 4096; mib += 32) {
        auto trial = cfg;
        try {
            const auto check =
                check_host_memory(trial, source, true, mib * kMiB);
            if (check.lowered) {
                lowered = true;
                CHECK(trial.nsamps_gulp > needed);
            }
        } catch (const std::runtime_error& e) {
            refused = true;
            CHECK_THAT(e.what(), ContainsSubstring("max_delay"));
        }
    }
    CHECK(lowered);
    CHECK(refused);
    std::filesystem::remove_all(dir);
}

TEST_CASE("backend memory budget controls only the selected memory pool",
          "[memory]") {
    const auto dir = frost::test::unique_temp_dir("backend_budget");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 16;
    spec.nsamps = 1024;
    PipelineConfig cfg;
    cfg.input.files       = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.nsamps_gulp       = 4096;
    cfg.search.boxcar_max = 16;
    cfg.dedisp.dm_max     = 40.0F;
    auto source           = frost::pipeline::open_input(cfg.input);
    cfg.memory_limit_mib  = 1;
    CHECK_THROWS_AS(frost::pipeline::check_memory(cfg, source, false, 4 * kGiB),
                    std::runtime_error);
    cfg.memory_limit_mib = 256;
    CHECK_THROWS_AS(frost::pipeline::check_memory(cfg, source, false, 4 * kGiB),
                    std::runtime_error);
    // This is a pure planning check: injecting device availability exercises
    // the GPU budget without constructing an engine or requiring a toolkit.
    cfg.dedisp.device = dmt::Backend::kCUDA;
    const auto gpu =
        frost::pipeline::check_memory(cfg, source, false, 4 * kGiB);
    CHECK(gpu.device_memory);
    CHECK(gpu.estimate.postprocess_bytes == 0);
    CHECK(gpu.available_bytes == 256 * kMiB);
    CHECK(gpu.estimate.total_bytes < gpu.available_bytes);
    std::filesystem::remove_all(dir);
}
TEST_CASE("synchronous input budgets one raw buffer", "[memory]") {
    PipelineConfig cfg;
    const auto async = estimate_host_memory(cfg, 16, 10, 16, 1);
    cfg.async_io     = false;
    const auto sync  = estimate_host_memory(cfg, 16, 10, 16, 1);
    CHECK(async.input_bytes == 2 * sync.input_bytes);
    CHECK(async.total_bytes > sync.total_bytes);
    CHECK(async.total_bytes == async.input_bytes + async.rfi_bytes +
                                   async.fdmt_bytes + async.postprocess_bytes +
                                   async.reserve_bytes);
}

TEST_CASE("FDMT preflight equals reported allocations at every sub-band "
          "depth and DM grid",
          "[memory][dedisp]") {
    const auto dir = frost::test::unique_temp_dir("fdmt_budget");
    struct RestoreThreads {
        int count = omp_get_max_threads();
        ~RestoreThreads() { omp_set_num_threads(count); }
    } restore;
    for (const auto nchans : {16U, 24U, 64U}) {
        frost::testing::FakeFilterbankSpec spec;
        spec.nchans = nchans;
        spec.nsamps = 4096;
        PipelineConfig cfg;
        cfg.input.files           = {frost::testing::write_fake_filterbank(
            (dir / "in.fil").string(), spec, {})};
        cfg.search.boxcar_max     = 16;
        cfg.search.max_candidates = 64;
        cfg.dedisp.dm_max         = 200.0F;
        auto source               = frost::pipeline::open_input(cfg.input);
        for (const auto threads : {1, 4}) {
            // Set a conflicting global OpenMP thread count to confirm that
            // dedisp.nthreads supersedes OMP_NUM_THREADS during planning.
            omp_set_num_threads(threads == 1 ? 4 : 1);
            cfg.dedisp.nthreads = threads;
            for (const auto gulp : {128U, 4096U}) {
                cfg.nsamps_gulp = gulp;
                for (const auto& [depth, coherent, nbits] :
                     {std::tuple{0U, false, 32U}, std::tuple{1U, false, 32U},
                      std::tuple{2U, false, 32U}, std::tuple{0U, true, 32U},
                      std::tuple{2U, true, 32U}, std::tuple{0U, false, 8U},
                      std::tuple{2U, true, 8U}}) {
                    cfg.search.subband_levels  = depth;
                    cfg.search.waterfall_nbits = nbits;
                    // A coherent DM, dmt's grid and pruned sub-band grids.
                    cfg.dedisp.coherent_dm          = coherent ? 60.0F : 0.0F;
                    cfg.dedisp.dm_max_snr_loss      = coherent ? 0.1F : 0.2F;
                    cfg.dedisp.subband_max_snr_loss = coherent ? 0.2F : 0.0F;
                    INFO("channels=" << nchans << " threads=" << threads
                                     << " gulp=" << gulp << " depth=" << depth
                                     << " coherent=" << coherent
                                     << " nbits=" << nbits);
                    const auto budget = frost::pipeline::check_memory(
                        cfg, source, false, 4 * kGiB);
                    dmt::BoxcarConfig search;
                    search.max_boxcar       = cfg.search.boxcar_max;
                    search.max_candidates   = cfg.search.max_candidates;
                    search.max_cands_per_dm = cfg.search.max_cands_per_dm;
                    search.overflow_policy =
                        cfg.search.overflow_policy ==
                                dmt::OverflowPolicy::kKeepBrightest
                            ? dmt::OverflowPolicy::kKeepBrightestByWidth
                            : cfg.search.overflow_policy;
                    search.per_call_masks = true;
                    if (nbits == 8) {
                        // Codes 128 + 8 z: unit noise is 8 codes, plus the
                        // rounding's 1/12 code^2.
                        search.input_nbits = 8;
                        search.input_mean  = 128.0F;
                        search.noise_sigma =
                            static_cast<float>(std::sqrt(64.0 + (1.0 / 12.0)));
                    }
                    // Built as Pipeline builds it, with the budget frost
                    // gives it: the plan is dmt's exact allocation, which
                    // drain() stays within at end of input.
                    const dmt::algorithms::FDMTBoxcar engine(
                        frost::pipeline::make_dmt_fdmt_plan(
                            frost::pipeline::make_dedisp_plan_config(cfg,
                                                                     source)),
                        search, true, {.nthreads = threads}, 1,
                        dmt::algorithms::kFDMTAutoFuse, 0,
                        frost::pipeline::engine_memory_budget(cfg, source,
                                                              4 * kGiB));
                    CHECK(engine.get_memory_usage().total() ==
                          budget.estimate.fdmt_bytes);
                }
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("engine budget is the pool less headroom and frost's own buffers",
          "[memory]") {
    const auto dir = frost::test::unique_temp_dir("engine_budget");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 64;
    spec.nsamps = 1024;
    PipelineConfig cfg;
    cfg.input.files       = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.nsamps_gulp       = 8192;
    cfg.search.boxcar_max = 16;
    cfg.dedisp.dm_max     = 40.0F;
    auto source           = frost::pipeline::open_input(cfg.input);

    // GPU run: RFI runs on the device, so frost's device buffers are at
    // least the float waterfall handed to FDMTBoxcar and the raw block,
    // plus the fixed 64 MiB base, all with 10% headroom. Planning only: no
    // toolkit or engine is needed.
    cfg.dedisp.device     = dmt::Backend::kCUDA;
    const SizeType pool   = 4 * kGiB;
    const SizeType upload = sizeof(float) * spec.nchans * cfg.nsamps_gulp;
    const SizeType raw    = source.bytes_per_sample() * cfg.nsamps_gulp;
    const SizeType least  = (64 * kMiB) + upload + raw;
    const SizeType budget =
        frost::pipeline::engine_memory_budget(cfg, source, pool);
    CHECK(budget <= pool - (pool / 10) - (least + (least / 10)));
    CHECK(budget > pool / 2);

    // An explicit limit caps the pool; it is no longer handed to the engine
    // whole on top of frost's buffers.
    cfg.memory_limit_mib = 1024;
    const SizeType capped =
        frost::pipeline::engine_memory_budget(cfg, source, pool);
    CHECK(capped ==
          budget - (pool - (pool / 10)) + (1024 * kMiB - (1024 * kMiB / 10)));

    // Strategies with chunk tables (zdot, Kadane channel) take more.
    cfg.rfi.zero_dm                = frost::prepare::rfi::ZeroDMMode::kZdot;
    cfg.rfi.kadane_channel.enabled = true;
    CHECK(frost::pipeline::engine_memory_budget(cfg, source, pool) < capped);

    // frost's buffers alone fill a small pool: refuse, naming the gulp.
    cfg.memory_limit_mib = 64;
    CHECK_THROWS_WITH(frost::pipeline::engine_memory_budget(cfg, source, pool),
                      ContainsSubstring("lower nsamps_gulp"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("a GPU run is also checked against host memory", "[memory]") {
    const auto dir = frost::test::unique_temp_dir("gpu_host_memory");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 512;
    spec.nsamps = 4096;
    PipelineConfig cfg; // default gulp 262144
    cfg.input.files       = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.dedisp.device     = dmt::Backend::kCUDA;
    cfg.dedisp.dm_max     = 50.0F;
    cfg.search.boxcar_max = 64;
    auto source           = frost::pipeline::open_input(cfg.input);

    // Ample device and host memory: unchanged. RFI runs on the device, so
    // the host keeps the raw input and small reductions, not a float
    // waterfall.
    auto roomy    = cfg;
    const auto ok = frost::pipeline::check_memory(roomy, source, true,
                                                  1024 * kGiB, 1024 * kGiB);
    CHECK_FALSE(ok.lowered);
    CHECK(ok.host_available_bytes == 1024 * kGiB);
    CHECK(ok.host_estimate.rfi_bytes > 0);
    CHECK(ok.host_estimate.rfi_bytes <
          sizeof(float) * spec.nchans * cfg.nsamps_gulp / 4);
    CHECK(ok.host_estimate.input_bytes >=
          source.bytes_per_sample() * cfg.nsamps_gulp);

    // Ample device memory but too little host memory for the default gulp's
    // raw input: the gulp shrinks until the host part fits (the budget is
    // 90% of what is available).
    const SizeType tight =
        ((ok.host_estimate.total_bytes - (ok.host_estimate.input_bytes / 2)) /
         9 * 10);
    auto small = cfg;
    const auto low =
        frost::pipeline::check_memory(small, source, true, 1024 * kGiB, tight);
    CHECK(low.lowered);
    CHECK(small.nsamps_gulp < cfg.nsamps_gulp);
    CHECK(low.host_estimate.total_bytes <= tight - (tight / 10));

    // Host memory never refuses a GPU run: an explicit gulp is kept and
    // reported for the caller to warn about.
    auto fixed = cfg;
    const auto over =
        frost::pipeline::check_memory(fixed, source, false, 1024 * kGiB, tight);
    CHECK(over.host_exceeded);
    CHECK_FALSE(over.lowered);
    CHECK(fixed.nsamps_gulp == cfg.nsamps_gulp);

    // A default gulp stops at its floor (max_delay + boxcar_max, rounded up
    // to 1024) when even that is over the host budget.
    auto floor             = cfg;
    const auto floor_check = frost::pipeline::check_memory(
        floor, source, true, 1024 * kGiB, 64 * kMiB);
    CHECK(floor_check.lowered);
    CHECK(floor_check.host_exceeded);
    CHECK(floor.nsamps_gulp % 1024 == 0);
    CHECK(floor.nsamps_gulp < small.nsamps_gulp);

    std::filesystem::remove_all(dir);
}

TEST_CASE("sub-band searches size the global capacity to every plane",
          "[memory][subband]") {
    using frost::pipeline::search_call_capacity;
    using frost::pipeline::subband_plane_count;
    CHECK(subband_plane_count(0) == 1);
    CHECK(subband_plane_count(1) == 4);
    CHECK(subband_plane_count(2) == 11);
    CHECK(subband_plane_count(3) == 26);
    CHECK(subband_plane_count(4) == 57);

    frost::config::SearchConfig search; // keep_brightest, 16 per DM
    REQUIRE(search.overflow_policy == dmt::OverflowPolicy::kKeepBrightest);
    const SizeType rows = 60'000; // DM rows over every plane
    // Full band: the configured capacity.
    CHECK(search_call_capacity(search, rows) == search.max_candidates);
    // Sub-bands: every plane may keep 16 per DM row.
    search.subband_levels = 4;
    CHECK(search_call_capacity(search, rows) == rows * 16);
    // Never below an explicit, larger capacity.
    search.max_candidates = 10'000'000;
    CHECK(search_call_capacity(search, rows) == 10'000'000);
    // drop_new has no per-DM bound to size from.
    search.max_candidates  = 131'072;
    search.overflow_policy = dmt::OverflowPolicy::kDropNew;
    CHECK(search_call_capacity(search, rows) == 131'072);
}

TEST_CASE("a default gulp of a sub-band search respects floor and baseline",
          "[memory][subband]") {
    const auto dir = frost::test::unique_temp_dir("subband_floor");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 256;
    spec.nsamps = 4096;
    PipelineConfig cfg; // default gulp 262144, baseline 2.0 s
    cfg.input.files           = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.dedisp.dm_max         = 200.0F;
    cfg.search.subband_levels = 4;
    auto source               = frost::pipeline::open_input(cfg.input);
    const SizeType floor      = frost::pipeline::floor_gulp(cfg, source);
    REQUIRE(floor < cfg.nsamps_gulp);
    CHECK(floor % 1024 == 0);

    // Ample pool (262144 <= 50% of pool): keeps the full default gulp so
    // RFI-heavy sub-band runs do not multiply per-gulp clustering work.
    auto roomy      = cfg;
    const auto keep = frost::pipeline::check_memory(roomy, source, true,
                                                    1024 * kGiB, 1024 * kGiB);
    CHECK_FALSE(keep.subband_floor);
    CHECK_FALSE(keep.lowered);
    CHECK(roomy.nsamps_gulp == cfg.nsamps_gulp);

    // When 262144 exceeds 50% of the pool, drop to max(floor, 4 * baseline)
    // (8.0 s / 1 ms = 8000 -> 8192 samples), never below baseline_length.
    const SizeType half_trigger = keep.estimate.total_bytes + (64 * kMiB);
    auto chosen                 = cfg;
    const auto check = frost::pipeline::check_memory(chosen, source, true,
                                                     half_trigger, 1024 * kGiB);
    CHECK(check.subband_floor);
    CHECK_FALSE(check.lowered);
    CHECK(chosen.nsamps_gulp == 8192);
    CHECK(chosen.nsamps_gulp >= floor);

    // When floor exceeds 4 calibration windows and 262144 exceeds 50% of the
    // pool, drop to floor_gulp itself.
    auto wide_delay            = cfg;
    wide_delay.baseline_length = 0.5F; // 4 windows = 2000 < floor
    const auto wide_check      = frost::pipeline::check_memory(
        wide_delay, source, true, half_trigger, 1024 * kGiB);
    CHECK(wide_check.subband_floor);
    CHECK_FALSE(wide_check.lowered);
    CHECK(wide_delay.nsamps_gulp == floor);

    // An explicit gulp is kept, and a full-band search keeps the default.
    auto explicit_gulp = cfg;
    CHECK_FALSE(frost::pipeline::check_memory(explicit_gulp, source, false,
                                              half_trigger, 1024 * kGiB)
                    .subband_floor);
    CHECK(explicit_gulp.nsamps_gulp == cfg.nsamps_gulp);
    auto full_band                  = cfg;
    full_band.search.subband_levels = 0;
    CHECK_FALSE(frost::pipeline::check_memory(full_band, source, true,
                                              half_trigger, 1024 * kGiB)
                    .subband_floor);
    CHECK(full_band.nsamps_gulp == cfg.nsamps_gulp);
    std::filesystem::remove_all(dir);
}

TEST_CASE("minimum_memory is the smallest limit that plans",
          "[memory][subband]") {
    const auto dir = frost::test::unique_temp_dir("minimum_memory");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 256;
    spec.nsamps = 4096;
    PipelineConfig cfg;
    cfg.input.files           = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.dedisp.dm_max         = 200.0F;
    cfg.search.subband_levels = 2;
    cfg.search.boxcar_max     = 64;
    auto source               = frost::pipeline::open_input(cfg.input);
    cfg.nsamps_gulp           = frost::pipeline::floor_gulp(cfg, source);
    const auto minimum        = frost::pipeline::minimum_memory(cfg, source);
    REQUIRE(minimum.memory_mib > 0);
    CHECK(minimum.engine_bytes > 0);
    CHECK(minimum.owned_bytes > 0);
    CHECK_FALSE(minimum.search_path.empty());
    // The pool frost hands out is 90% of the limit.
    const SizeType pool = minimum.memory_mib * kMiB;
    CHECK(pool - (pool / 10) >= minimum.owned_bytes + minimum.engine_bytes);

    auto at_minimum             = cfg;
    at_minimum.memory_limit_mib = minimum.memory_mib;
    const auto fits =
        frost::pipeline::check_memory(at_minimum, source, false, 1024 * kGiB);
    CHECK(fits.estimate.total_bytes <= pool);
    CHECK_FALSE(fits.search_path.empty());
    CHECK(fits.search_chunk > 0);

    auto below                 = cfg;
    below.memory_limit_mib     = minimum.memory_mib - 1;
    const std::string smallest = "the smallest --memory-mib for nsamps_gulp " +
                                 std::to_string(cfg.nsamps_gulp) + " is " +
                                 std::to_string(minimum.memory_mib);
    CHECK_THROWS_WITH(
        frost::pipeline::check_memory(below, source, false, 1024 * kGiB),
        ContainsSubstring(smallest));
    // A default gulp is refused at its floor with the same minimum.
    CHECK_THROWS_WITH(
        frost::pipeline::check_memory(below, source, true, 1024 * kGiB),
        ContainsSubstring(smallest));
    std::filesystem::remove_all(dir);
}

TEST_CASE("GPU raw PSRFITS host estimate budgets pinned chunk ring not whole "
          "float32 gulps",
          "[memory][psrfits]") {
    const auto dir = frost::test::unique_temp_dir("memory_psrfits_raw");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans        = 512;
    spec.nsamps        = 1024;
    const auto samples = frost::testing::fake_samples(spec, {});
    const auto sf      = frost::testing::write_fake_psrfits(
        (dir / "obs.sf").string(), spec, samples, 256, 0.0);

    PipelineConfig cfg;
    cfg.input.files       = {sf};
    cfg.dedisp.device     = dmt::Backend::kCUDA;
    cfg.dedisp.dm_max     = 20.0F;
    cfg.search.boxcar_max = 64;
    cfg.nsamps_gulp       = 262144; // 512 MiB float32 per gulp
    auto source           = frost::pipeline::open_input(cfg.input);

    const auto check = frost::pipeline::check_memory(cfg, source, false,
                                                     1024 * kGiB, 1024 * kGiB);
    // Two whole float32 gulps would be 1 GiB; the raw pinned chunk ring is
    // bounded by 2 * 64 MiB (+ 4 MiB calibration headroom).
    CHECK(check.host_estimate.input_bytes <= (132 * kMiB));
    CHECK(check.host_estimate.input_bytes <
          source.bytes_per_sample() * cfg.nsamps_gulp);
    std::filesystem::remove_all(dir);
}

TEST_CASE("a refused gulp is told a smaller one that fits",
          "[memory][robust]") {
    const auto dir = frost::test::unique_temp_dir("refused_gulp");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 512;
    spec.nsamps = 4096;
    PipelineConfig cfg;
    cfg.input.files       = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.dedisp.dm_max     = 50.0F;
    cfg.search.boxcar_max = 64;
    cfg.nsamps_gulp       = 65536;
    auto source           = frost::pipeline::open_input(cfg.input);
    const auto minimum    = frost::pipeline::minimum_memory(cfg, source);
    const std::string key = "largest nsamps_gulp that fits is about ";
    for (const SizeType less : {1U, 16U, 64U, 256U}) {
        const SizeType pool = (minimum.memory_mib - less) * kMiB;
        std::string what;
        try {
            auto trial = cfg;
            (void)check_host_memory(trial, source, false, pool);
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        INFO(what);
        const auto at = what.find(key);
        REQUIRE(at != std::string::npos);
        auto advised        = cfg;
        advised.nsamps_gulp = std::stoul(what.substr(at + key.size()));
        CHECK(advised.nsamps_gulp < cfg.nsamps_gulp);
        CHECK_NOTHROW(check_host_memory(advised, source, false, pool));
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("check_memory changes the gulp only when the run fits",
          "[memory][subband][robust]") {
    const auto dir = frost::test::unique_temp_dir("gulp_unchanged");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 256;
    spec.nsamps = 4096;
    PipelineConfig cfg; // default gulp 262144, 4 windows = 8192 samples
    cfg.input.files           = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.dedisp.dm_max         = 50.0F;
    cfg.search.boxcar_max     = 64;
    cfg.search.subband_levels = 1;
    auto source               = frost::pipeline::open_input(cfg.input);
    auto at_floor             = cfg;
    at_floor.nsamps_gulp      = frost::pipeline::floor_gulp(cfg, source);
    REQUIRE(at_floor.nsamps_gulp < 4096);
    const auto minimum = frost::pipeline::minimum_memory(at_floor, source);

    auto refused = cfg;
    CHECK_THROWS(check_host_memory(refused, source, true,
                                   (minimum.memory_mib - 1) * kMiB));
    CHECK(refused.nsamps_gulp == cfg.nsamps_gulp);

    // Too small even for the four windows: one reason is reported, not two.
    auto lowered     = cfg;
    const auto check = check_host_memory(lowered, source, true,
                                         (minimum.memory_mib + 1) * kMiB);
    CHECK(check.lowered);
    CHECK_FALSE(check.subband_floor);
    CHECK(check.gulp_used == lowered.nsamps_gulp);
    CHECK(lowered.nsamps_gulp < 8192);
    std::filesystem::remove_all(dir);
}

TEST_CASE("host memory shortens a raw PSRFITS gulp no more than it must",
          "[memory][psrfits]") {
    const auto dir = frost::test::unique_temp_dir("memory_raw_slope");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans        = 4096;
    spec.nsamps        = 256;
    spec.tsamp         = 1.0e-4;
    spec.fch1          = 1400.0;
    spec.foff          = -0.1;
    const auto samples = frost::testing::fake_samples(spec, {});
    PipelineConfig cfg; // default gulp 262144
    cfg.input.files       = {frost::testing::write_fake_psrfits(
        (dir / "obs.sf").string(), spec, samples, 256, 0.0)};
    cfg.dedisp.device     = dmt::Backend::kCUDA;
    cfg.dedisp.dm_max     = 1000.0F;
    cfg.search.boxcar_max = 64;
    auto source           = frost::pipeline::open_input(cfg.input);
    // The raw chunk ring is full (64 MiB a chunk) at every allowed gulp.
    REQUIRE(frost::pipeline::floor_gulp(cfg, source) > 16384);
    auto roomy    = cfg;
    const auto ok = frost::pipeline::check_memory(roomy, source, true,
                                                  1024 * kGiB, 1024 * kGiB);
    const SizeType room = ok.host_estimate.total_bytes - kMiB;
    auto tight          = cfg;
    const auto low      = frost::pipeline::check_memory(
        tight, source, true, 1024 * kGiB, (room / 9 * 10) + 10);
    CHECK(low.lowered);
    CHECK_FALSE(low.host_exceeded);
    CHECK(tight.nsamps_gulp > cfg.nsamps_gulp / 2);
    std::filesystem::remove_all(dir);
}

TEST_CASE("a GPU run's host estimate counts the channel statistics",
          "[memory]") {
    const auto dir = frost::test::unique_temp_dir("gpu_host_windows");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans = 512;
    spec.nsamps = 4096;
    PipelineConfig cfg;
    cfg.input.files       = {frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {})};
    cfg.dedisp.device     = dmt::Backend::kCUDA;
    cfg.dedisp.dm_max     = 50.0F;
    cfg.search.boxcar_max = 64;
    cfg.nsamps_gulp       = 65536;
    cfg.baseline_length   = 0.064F; // 64 samples: 1024 windows
    auto source           = frost::pipeline::open_input(cfg.input);
    const auto host_rfi   = [&](bool moments) {
        cfg.rfi.moments.enabled = moments;
        return frost::pipeline::check_memory(cfg, source, false, 1024 * kGiB,
                                             1024 * kGiB)
            .host_estimate.rfi_bytes;
    };
    // Nine doubles and a scale per window and channel.
    CHECK(host_rfi(true) >=
          host_rfi(false) + (1024 * spec.nchans * 9 * sizeof(double)));
    std::filesystem::remove_all(dir);
}
