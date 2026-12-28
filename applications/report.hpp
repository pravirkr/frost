#pragma once

// What `frost` reports about a run: the plan, a log line per gulp and the
// result at the end.

#include <span>
#include <string>

#include <psrio/baseband.hpp>
#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/baseband.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>
#include <frost/pipeline/profile.hpp>

namespace frost::app {

/** One timestamped log format: warnings, plus information at -v and debug
 * messages at -vv. */
void setup_logging(int verbosity);

/** What a run reads, for messages: its files or its PSRDADA key. */
std::string input_label(const config::InputConfig& input);

/** Warns when the default gulp was shortened to fit, or host memory may run
 * out. `share` names what each figure covers in a multi-beam search. */
void warn_memory(const pipeline::MemoryCheck& memory,
                 const std::string& share = {});

/** The plan of an intensity search. */
void log_plan(const config::PipelineConfig& cfg,
              const psrio::BlockSource& source,
              const pipeline::MemoryCheck& memory,
              const pipeline::RunProfile& profile);

/** The plan of a multi-beam search; `inputs` has one entry per beam. */
void log_plan(const pipeline::MultiBeamPlan& plan,
              std::span<const config::InputConfig> inputs,
              const psrio::BlockSource& source,
              const pipeline::RunProfile& profile);

/** The plan of a baseband search. */
void log_plan(const config::PipelineConfig& cfg,
              const psrio::BasebandSource& source,
              const pipeline::BasebandPipeline& pipeline);

/** What a run has done so far. */
struct Totals {
    double data_s       = 0.0; // seconds of input read
    SizeType detections = 0;   // peaks above threshold, before clustering
    SizeType candidates = 0;   // written after clustering
    double wall_s       = 0.0;
};

Totals totals(const pipeline::RunProfile& profile);

/** One log line per gulp (or block) as the run advances. */
class Progress {
public:
    explicit Progress(const char* unit) : m_unit(unit) {}

    void log(const Totals& totals);

private:
    const char* m_unit;
    SizeType m_count = 0;
    double m_wall    = 0.0;
};

/** Samples, dropped detections and memory of the run (-vv). */
void log_usage(const pipeline::RunProfile& profile);

/** Candidates written, where, and the strongest one. `prefix` names the beam
 * of a multi-beam search. */
void print_result(const pipeline::RunProfile& profile,
                  const config::OutputConfig& output,
                  const std::string& prefix = {});

} // namespace frost::app
