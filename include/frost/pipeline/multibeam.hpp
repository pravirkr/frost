#pragma once

#include <memory>
#include <span>
#include <vector>

#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/pipeline.hpp>

namespace frost::pipeline {

/** Per-beam configurations of a multi-beam search and their memory checks. */
struct MultiBeamPlan {
    std::vector<config::PipelineConfig> configs;
    std::vector<MemoryCheck> checks;
    // Memory pool of the run (bytes) and its per-beam share (pool / nbeams).
    SizeType pool_bytes  = 0;
    SizeType share_bytes = 0;
    // Shared FDMTBoxcar budget and per-beam BeamState payload (bytes; 0 when
    // nbeams == 1 or engines are not shared).
    SizeType engine_budget_bytes = 0;
    SizeType beam_state_bytes    = 0;
    // Host threads each beam's search runs with: `dedisp.nthreads` on the CPU,
    // 1 on a GPU.
    int beam_threads = 1;
};

/**
 * Splits `cfg` into one configuration per beam of `sources` (one entry per
 * beam, in output order). Every source must have the same channel count,
 * sampling time and frequency axis as the first. When `sources.size() > 1`,
 * beams share one `FDMTBoxcar` engine inside the selected memory pool
 * (`cfg.memory_limit_mib`, or the backend's available memory, read once) with
 * per-beam `dmt::BeamState` storage and one common `nsamps_gulp`. Beam `k`
 * (1-based) writes to `<output_dir>/beam<k>`. `cfg.input` is left as given;
 * the caller opened the sources.
 */
MultiBeamPlan plan_multibeam(const config::PipelineConfig& cfg,
                             std::span<psrio::BlockSource* const> sources,
                             bool gulp_is_default);

/** Several beams of one observation searched by one process: one shared
 * `FDMTBoxcar` engine with per-beam `dmt::BeamState` when beams share their
 * search configuration (or independent engines otherwise), advanced in turn
 * one gulp at a time. Each beam's output is that of a single-beam run with
 * its configuration. */
class MultiBeamPipeline {
public:
    /** `configs[k]` searches `*sources[k]`; the sources must outlive this
     * object. Use `plan_multibeam` for the configurations. */
    MultiBeamPipeline(std::span<const config::PipelineConfig> configs,
                      std::span<psrio::BlockSource* const> sources);
    MultiBeamPipeline(const MultiBeamPipeline&)            = delete;
    MultiBeamPipeline& operator=(const MultiBeamPipeline&) = delete;
    MultiBeamPipeline(MultiBeamPipeline&&) noexcept;
    MultiBeamPipeline& operator=(MultiBeamPipeline&&) noexcept;
    ~MultiBeamPipeline();

    /** One gulp on every beam that still has data. Returns the new samples
     * read over all beams (0 once every beam is exhausted). An error in a
     * beam is rethrown: at once when the beams run in turn, after all beams
     * finish the gulp when they run in parallel. */
    SizeType execute();

    SizeType nbeams() const;
    const Pipeline& beam(SizeType index) const;

    /** Wall time, in seconds, of every gulp cycle that read data, in order. */
    std::span<const double> cycle_seconds() const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline
