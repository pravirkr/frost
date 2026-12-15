#pragma once

#include <memory>

#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/dedisp.hpp>
#include <frost/pipeline/profile.hpp>
#include <frost/prepare/rfi.hpp>

namespace frost::pipeline {

/** Drives RFI calibration, streaming FDMTBoxcar detection and candidate
 * clustering/output. Contiguous peaks can span gulps; execute() flushes
 * pending peaks at EOF. Async input overlaps the next read with search. */
class Pipeline {
public:
    Pipeline(const config::PipelineConfig& cfg,
             psrio::BlockSource& data_source);
    Pipeline(const Pipeline&)            = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&&) noexcept;
    Pipeline& operator=(Pipeline&&) noexcept;
    ~Pipeline();

    /** Reads and processes one gulp. Returns the number of new samples
     * read from the data source (0 once it is exhausted). */
    SizeType execute();

    /** Samples fully searched so far. */
    SizeType nsamps_processed() const;

    /** Stage times and counts for the run so far. */
    const RunProfile& profile() const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/** Centre frequency of data channel 0 and the step to the next channel, in
 * MHz, in the order the reader hands channels over. With `fswap` the reader
 * reverses the channels, so this is the header's axis mirrored; every stage
 * that maps a channel index to a frequency (RFI `zap_freqs`, the FDMT
 * dispersion model, candidate band edges) must use it, not `fch1`/`foff`. */
struct FrequencyAxis {
    double f0 = 0.0;
    double df = 0.0;
};

FrequencyAxis data_frequency_axis(const psrio::BlockSource& data_source);

/** The coherent dedispersion DM the search models: `coherent_dm` when set,
 * otherwise (`auto`) the input's reference DM (PSRFITS CHAN_DM, sigproc
 * refdm), or 0 when it records none. */
double resolve_coherent_dm(const config::DedispConfig& cfg,
                           const psrio::BlockSource& data_source);

/** Builds the dedispersion plan for `cfg` against `data_source`'s
 * observing setup (nchans, sampling time, frequency axis as in
 * `data_frequency_axis`, coherent DM as in `resolve_coherent_dm`). */
DedispPlanConfig make_dedisp_plan_config(const config::PipelineConfig& cfg,
                                         const psrio::BlockSource& data_source);

/** Planes a sub-band search of depth `levels` covers: every depth k <= levels
 * with 2^k tree bands and 2^k - 1 staggered ones (1, 4, 11, 26, 57, ...). */
SizeType subband_plane_count(SizeType levels);

/** Global per-call candidate capacity for a search scoring `rows` DM rows
 * over all its planes. With keep_brightest, a sub-band search keeps at most
 * max_cands_per_dm per row of every plane, so the global limit is raised to
 * that bound (rows x max_cands_per_dm): no plane's brightest detections are
 * dropped globally. Never below max_candidates. */
SizeType search_call_capacity(const config::SearchConfig& cfg, SizeType rows);

/** Sets cfg.search.max_candidates to `search_call_capacity` for the rows of
 * the plan `cfg` builds against `data_source` (each sub-band's own trials);
 * returns the value. Idempotent. */
SizeType resolve_search_capacity(config::PipelineConfig& cfg,
                                 const psrio::BlockSource& data_source);

/** Shape and frequency axis of the blocks the RFI stage will see. With
 * `fswap` the reader hands over channels in reverse order, so channel 0 holds
 * the last header channel: the axis is mirrored so that `zap_freqs` in MHz
 * select the channels that actually carry those frequencies. */
prepare::rfi::BlockLayout
rfi_block_layout(const psrio::BlockSource& data_source, SizeType capacity);

} // namespace frost::pipeline
