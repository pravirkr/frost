#pragma once

// Internal factory for MultiBeamPipeline to construct one shared FDMTBoxcar
// engine and attach per-beam Pipelines using dmt::BeamState, without exposing
// dmt::algorithms::FDMTBoxcar in public headers.

#include <memory>

#include <dmt/algorithms/fdmt_boxcar.hpp>
#include <dmt/common/backend.hpp>
#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/pipeline.hpp>

namespace frost::pipeline {

struct PipelineAccess {
    static std::shared_ptr<dmt::algorithms::FDMTBoxcar>
    make_shared_engine(const config::PipelineConfig& cfg,
                       const psrio::BlockSource& source,
                       dmt::Exec exec,
                       SizeType max_memory_bytes);

    static Pipeline
    make_with_engine(const config::PipelineConfig& cfg,
                     psrio::BlockSource& source,
                     std::shared_ptr<dmt::algorithms::FDMTBoxcar> engine,
                     std::shared_ptr<output::CutoutPlan> cutouts,
                     int beam);
};

} // namespace frost::pipeline
