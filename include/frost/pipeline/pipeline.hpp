#pragma once

#include <memory>
#include <string>

#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/profile.hpp>
#include <frost/prepare/rfi.hpp>

namespace frost::pipeline {

/** Drives RFI calibration, streaming FDMTBoxcar detection and candidate
 * clustering/output. Contiguous peaks can span gulps; execute() flushes
 * pending peaks at EOF. Async input overlaps the next read with search.
 * With `cutout.enabled` it also cuts out the candidates
 * (output/cutout.hpp). */
class Pipeline {
public:
    Pipeline(const config::PipelineConfig& cfg,
             psrio::BlockSource& data_source);
    /** One beam of several that share `cutouts`, recorded as `beam`. The
     * caller calls `cut_out()` on one beam at a time after each
     * `execute()`, and finishes `cutouts` after the last one. */
    Pipeline(const config::PipelineConfig& cfg,
             psrio::BlockSource& data_source,
             std::shared_ptr<output::CutoutPlan> cutouts,
             int beam);
    Pipeline(const Pipeline&)            = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&&) noexcept;
    Pipeline& operator=(Pipeline&&) noexcept;
    ~Pipeline();

    /** Reads and processes one gulp. Returns the number of new samples
     * read from the data source (0 once it is exhausted). */
    SizeType execute();

    /** Cuts out the candidates written since the last call. Needed only with
     * a shared plan; otherwise `execute()` does it. */
    void cut_out();

    /** Samples fully searched so far. */
    SizeType nsamps_processed() const;

    /** Stage times and counts for the run so far. */
    const RunProfile& profile() const;

private:
    friend struct PipelineAccess;
    class Impl;
    explicit Pipeline(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> m_impl;
};

/** The coherent dedispersion DM the search models: `coherent_dm` when set,
 * otherwise (`auto`) the input's reference DM (PSRFITS CHAN_DM, sigproc
 * refdm), or 0 when it records none. */
double resolve_coherent_dm(const config::DedispConfig& cfg,
                           const psrio::BlockSource& data_source);

/** Builds the dedispersion plan for `cfg` against `data_source`'s
 * observing setup (nchans, sampling time, frequency axis, coherent DM as in
 * `resolve_coherent_dm`). */
DedispPlanConfig make_dedisp_plan_config(const config::PipelineConfig& cfg,
                                         const psrio::BlockSource& data_source);

/** Planes a sub-band search of depth `levels` covers: every depth k <= levels
 * with 2^k tree bands and 2^k - 1 staggered ones (1, 4, 11, 26, 57, ...). */
SizeType subband_plane_count(SizeType levels);

/** Raises cfg.search.max_candidates to what one search call can emit without
 * dropping any plane's brightest detections, for the plan `cfg` builds against
 * `data_source`; returns the value. Idempotent. */
SizeType resolve_search_capacity(config::PipelineConfig& cfg,
                                 const psrio::BlockSource& data_source);

/** Shape and frequency axis of the blocks the RFI stage will see. */
prepare::rfi::BlockLayout
rfi_block_layout(const psrio::BlockSource& data_source, SizeType capacity);

/**
 * Result of the frozen `--benchmark` observation. `text` is the
 * workload description plus `format_run_profile`. Only the device, its
 * threads, async I/O and verbosity are taken from the configuration; every
 * other setting is fixed.
 */
struct BenchmarkReport {
    RunProfile profile;
    std::string text;
};

BenchmarkReport run_benchmark(const config::PipelineConfig& user);

} // namespace frost::pipeline
