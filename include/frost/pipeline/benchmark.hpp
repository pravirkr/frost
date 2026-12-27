#pragma once

#include <string>

#include <frost/common/config.hpp>
#include <frost/pipeline/profile.hpp>

namespace frost::pipeline {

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
