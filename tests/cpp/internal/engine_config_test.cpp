// How frost's settings reach dmt, and the input helpers behind the pipeline.
#include "lib/internal/engine_config.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <psrio/block_source.hpp>
#include <psrio/formats/memory.hpp>

#include "lib/internal/prefetch.hpp"
#include "lib/internal/psrfits_raw.hpp"

#include "support/fake_filterbank.hpp"
#include "support/fake_psrfits.hpp"
#include "support/temp_dir.hpp"

using frost::SizeType;
using frost::pipeline::engine::boxcar_config;

TEST_CASE("the search keeps the brightest detections, split by width",
          "[config][overflow]") {
    CHECK(boxcar_config(frost::config::SearchConfig{}).overflow_policy ==
          dmt::OverflowPolicy::kKeepBrightestByWidth);
}

TEST_CASE("a GPU engine runs one host thread and the CPU its device 0",
          "[config]") {
    using namespace frost::pipeline::engine;
    frost::config::DedispConfig cfg;
    cfg.nthreads  = 4;
    cfg.device_id = 1;
    CHECK(effective_threads(cfg) == 4);
    CHECK(execution(cfg).nthreads == 4);
    CHECK(execution(cfg).device == 0);
    cfg.device = dmt::Backend::kCUDA;
    CHECK(effective_threads(cfg) == 1);
    CHECK(execution(cfg).nthreads == 1);
    CHECK(execution(cfg).device == 1);
    cfg.device   = dmt::Backend::kCPU;
    cfg.nthreads = 0;
    CHECK(effective_threads(cfg) == 1);
}

TEST_CASE("the FDMT kill mask runs low frequency first", "[rfi]") {
    using frost::pipeline::engine::fdmt_kill_mask;
    const std::vector<uint8_t> mask{0, 1, 1};
    const std::vector<uint8_t> clean{1, 1, 1};
    std::vector<uint8_t> out;
    CHECK(fdmt_kill_mask(mask, mask, true, out).empty());
    CHECK(std::ranges::equal(fdmt_kill_mask(mask, clean, false, out), mask));
    CHECK(std::ranges::equal(fdmt_kill_mask(mask, clean, true, out),
                             std::vector<uint8_t>{1, 1, 0}));
}

TEST_CASE("raw PSRFITS chunks are capped and count every row they touch",
          "[psrfits]") {
    using namespace frost::pipeline::detail;
    psrio::formats::psrfits::RawLayout layout;
    CHECK(psrfits_raw_chunk_samples(layout, 100) == 0); // no sample size
    layout.nchan        = 4096;
    layout.npol         = 2;
    layout.sample_bytes = 8192;
    CHECK(psrfits_raw_chunk_samples(layout, 0) == 0);
    CHECK(psrfits_raw_chunk_samples(layout, 100) == 100);
    CHECK(psrfits_raw_chunk_samples(layout, 1 << 20) == 8192);
    CHECK(psrfits_raw_chunk_bytes(layout, 1 << 20) == kPsrfitsRawChunkBytes);
    // A sample larger than the cap still makes progress.
    auto wide         = layout;
    wide.sample_bytes = 2 * kPsrfitsRawChunkBytes;
    CHECK(psrfits_raw_chunk_samples(wide, 100) == 1);

    const auto dir = frost::test::unique_temp_dir("raw_chunk");
    frost::testing::FakeFilterbankSpec spec;
    spec.nsamps = 1024;
    const psrio::BlockSource source(psrio::formats::psrfits::SearchStream(
        std::vector<std::filesystem::path>{frost::testing::write_fake_psrfits(
            (dir / "obs.sf").string(), spec,
            frost::testing::fake_samples(spec, {}), 256)}));
    CHECK(psrfits_raw_calibration_bytes(source, layout, 300) == 0);
    layout.calibrated = true;
    // 300 samples of 256-sample rows span two, plus one partial at each end.
    CHECK(psrfits_raw_calibration_bytes(source, layout, 300) ==
          4 * ((5 * 4096 * sizeof(float)) +
               sizeof(psrio::formats::psrfits::RawSegment)));
}

namespace {
// Fails on its second read.
struct FailingBlock : psrio::MemoryBlock {
    using psrio::MemoryBlock::MemoryBlock;
    int reads = 0;
    std::uint64_t read_block(std::uint64_t count, std::span<std::byte> out) {
        if (++reads == 2)
            throw std::runtime_error("disk gone");
        return psrio::MemoryBlock::read_block(count, out);
    }
};
} // namespace

TEST_CASE("a read error reaches the caller of the prefetcher", "[input]") {
    for (const bool async : {false, true}) {
        INFO("async " << async);
        psrio::MemoryInfo info;
        info.nchans = 4;
        info.nbits  = 8;
        info.tsamp  = 0.001;
        info.fch1   = 1400.0;
        info.foff   = -1.0;
        psrio::BlockSource source(
            FailingBlock(info, std::vector<std::byte>(4 * 64)));
        frost::pipeline::GulpPrefetch reader(source, 16, 4, async, 1);
        CHECK(reader.next().nread == 16);
        CHECK_THROWS_WITH(reader.next(), "disk gone");
    }
}

TEST_CASE("the memory limit is capped by what is available", "[memory]") {
    using frost::pipeline::engine::memory_pool_bytes;
    constexpr frost::SizeType kMiB = 1048576;
    frost::config::PipelineConfig cfg;
    CHECK(memory_pool_bytes(cfg, 100 * kMiB) == 100 * kMiB);
    cfg.memory_limit_mib = 40;
    CHECK(memory_pool_bytes(cfg, 100 * kMiB) == 40 * kMiB);
    cfg.memory_limit_mib = 400;
    CHECK(memory_pool_bytes(cfg, 100 * kMiB) == 100 * kMiB);
}

namespace {

constexpr SizeType kGiB = SizeType{1} << 30U;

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
    using frost::pipeline::engine::available_host_memory;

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
}

TEST_CASE("sub-band searches size the global capacity to every plane",
          "[memory][subband]") {
    using frost::pipeline::engine::search_call_capacity;
    frost::config::SearchConfig search; // 16 per DM
    const SizeType rows = 60'000;       // DM rows over every plane
    // Full band: the configured capacity.
    CHECK(search_call_capacity(search, rows) == search.max_candidates);
    // Sub-bands: every plane may keep 16 per DM row.
    search.subband_levels = 4;
    CHECK(search_call_capacity(search, rows) == rows * 16);
    // Never below an explicit, larger capacity.
    search.max_candidates = 10'000'000;
    CHECK(search_call_capacity(search, rows) == 10'000'000);
}
