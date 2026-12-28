#pragma once

#include <memory>

#include <dmt/common/plans.hpp>
#include <psrio/baseband.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/profile.hpp>

namespace frost::pipeline {

/**
 * Coherent search of a baseband stream (`frost baseband`): psrio reads raw
 * voltages into a host ring, every subband of a search block is taken from
 * its own dispersion offset, dmt's CohFDMTBoxcar dedisperses and searches
 * the block (on the device, from one upload, on a GPU backend), and the
 * candidates go through the same clustering and `.cand` output as an
 * intensity search. The last, short block is searched with
 * `execute_tail()`.
 */
class BasebandPipeline {
public:
    BasebandPipeline(const config::PipelineConfig& cfg,
                     psrio::BasebandSource& source);
    BasebandPipeline(const BasebandPipeline&)            = delete;
    BasebandPipeline& operator=(const BasebandPipeline&) = delete;
    BasebandPipeline(BasebandPipeline&&) noexcept;
    BasebandPipeline& operator=(BasebandPipeline&&) noexcept;
    ~BasebandPipeline();

    /** Searches the next block. Returns the raw samples per subband read
     * for it (the last block may read none). Does nothing once finished(). */
    SizeType execute();

    /** True once the stream is exhausted and its last block searched. */
    bool finished() const;

    /** Output samples (at the plan's tsamp) searched so far. */
    SizeType nsamps_processed() const;

    /** Stage times and counts for the run so far (samples read are raw
     * samples; `tsamp` is the raw sampling interval). */
    const RunProfile& profile() const;

    /** The search plan: time resolution, channels, DM trials, block, stride
     * and subband read offsets. */
    const dmt::plans::CohFDMTPlan& plan() const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace frost::pipeline
