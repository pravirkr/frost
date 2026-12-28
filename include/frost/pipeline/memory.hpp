#pragma once

#include <string>

#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/common/policies.hpp>

namespace frost::pipeline {

/** Conservative component estimate for the selected memory pool. Host planning
 * covers raw input, float RFI work and
 * normalized waterfall, FDMT state/history, boxcar carry and candidates.
 * No DM-time output plane or per-thread post-FDMT search slots are allocated.
 * Component bounds include transient work; these are not allocator/RSS
 * measurements. */
struct MemoryEstimate {
    SizeType per_sample_bytes  = 0; // grows with nsamps_gulp
    SizeType fixed_bytes       = 0;
    SizeType input_bytes       = 0;
    SizeType rfi_bytes         = 0;
    SizeType fdmt_bytes        = 0;
    SizeType postprocess_bytes = 0;
    SizeType reserve_bytes     = 0;
    SizeType total_bytes       = 0; // at the configured nsamps_gulp
};

/** Bytes this process can still allocate: `MemAvailable`, further limited
 * by the memory limit of this process's own cgroup and its ancestors (v2,
 * else v1, found through /proc/self/cgroup), less the cgroup's
 * non-reclaimable usage (page cache in `inactive_file` is not counted).
 * macOS uses free/inactive pages. 0 when availability cannot be determined. */
SizeType available_host_memory();

struct MemoryCheck {
    MemoryEstimate estimate;      // the selected backend's pool
    SizeType available_bytes = 0; // 0: unknown, nothing was enforced
    // GPU runs only: host memory of the run (raw input, host RFI, plan
    // tables, candidates) and the host memory available (0: unknown).
    MemoryEstimate host_estimate;
    SizeType host_available_bytes = 0;
    // GPU runs only: host_estimate exceeds 90% of host_available_bytes at
    // gulp_used (an explicit gulp, or a default one already at its floor).
    // Host memory never refuses a GPU run; the caller should warn.
    bool host_exceeded      = false;
    SizeType gulp_requested = 0;
    SizeType gulp_used      = 0;
    bool lowered            = false;
    bool device_memory      = false;
    // A default gulp of a sub-band search was shortened from 262144 because
    // it is heavy for the memory pool (over half of it, or over host memory):
    // to max(floor, 4 * baseline_length), where the floor is max_delay +
    // boxcar_max rounded up to 1024.
    bool subband_floor = false;
    // FDMTBoxcar's plan at gulp_used and its budget, from
    // FDMTBoxcar::estimate_memory(): the transform path ("tree" for the
    // tree path), the chunk, and the search latency (samples a sample
    // waits before every row has searched it; drain() searches the last
    // ones at end of input). Empty/0 when FDMTBoxcar did not fit.
    std::string search_path;
    SizeType search_chunk   = 0;
    SizeType search_latency = 0;
};

/** The smallest memory limit for one configuration at its nsamps_gulp. */
struct MinimumMemory {
    // Smallest --memory-mib (MiB, rounded up) that plans: frost's own
    // buffers in the selected pool plus FDMTBoxcar's minimum, over the
    // 90% that frost hands out.
    SizeType memory_mib   = 0;
    SizeType owned_bytes  = 0; // frost's buffers, with their headroom
    SizeType engine_bytes = 0; // FDMTBoxcar's smallest max_memory_bytes
    std::string search_path;   // FDMTBoxcar's path at that budget
    SizeType search_chunk = 0;
};

/**
 * The smallest memory limit (`memory_limit_mib`) at which `cfg` plans at
 * cfg.nsamps_gulp on its selected backend, from
 * `FDMTBoxcar::estimate_minimum_memory()` (a few seconds on wide bands:
 * call it once per configuration). It ignores what the machine has.
 * Throws as `check_memory()` would for anything but the budget.
 */
MinimumMemory minimum_memory(const config::PipelineConfig& cfg,
                             const psrio::BlockSource& source);

/** The smallest gulp `cfg` accepts: the plan's max_delay (with the
 * coherent causal delay) plus boxcar_max, rounded up to 1024 samples. */
SizeType floor_gulp(const config::PipelineConfig& cfg,
                    const psrio::BlockSource& source);

/** Plans large buffers before allocating them. The selected backend's pool
 * (host RAM on CPU, device memory on GPU) is checked against
 * memory_limit_mib, or available memory when it is 0 (nothing is enforced
 * when that is unknown); an explicit limit is also capped by availability.
 *
 * When the plan does not fit in 90% of the pool, a default gulp
 * (`gulp_is_default`) is lowered in `cfg` to the largest multiple of 1024
 * samples that does, never below `floor_gulp()`; `lowered` is set and the
 * caller should warn. Otherwise this throws `std::runtime_error` naming the
 * estimate, the pool and the largest gulp that fits.
 *
 * A GPU run is also checked against available host memory
 * (`available_host_bytes`, 0 queries `available_host_memory()`), which
 * memory_limit_mib does not change. When only that does not fit, a default
 * gulp is lowered as far as its floor; otherwise `host_exceeded` is set and
 * nothing throws. Plan metadata is constructed, but no FDMT
 * engine/workspace is allocated. */
MemoryCheck check_memory(config::PipelineConfig& cfg,
                         const psrio::BlockSource& source,
                         bool gulp_is_default,
                         SizeType available_bytes      = 0,
                         SizeType available_host_bytes = 0);

/** `max_memory_bytes` for FDMTBoxcar: the selected pool (`available_bytes`,
 * 0 queries it; capped by memory_limit_mib) less 10% headroom and frost's
 * own buffers in that pool at cfg.nsamps_gulp (input, RFI work and, on the
 * CPU, post-processing). dmt picks its fastest path inside it. dmt's default
 * (10 GiB) when availability is unknown and no limit is set. Throws
 * `std::runtime_error` when frost's buffers alone fill the pool. */
SizeType engine_memory_budget(const config::PipelineConfig& cfg,
                              const psrio::BlockSource& source,
                              SizeType available_bytes = 0);

SizeType available_device_memory(dmt::Exec exec);

} // namespace frost::pipeline
