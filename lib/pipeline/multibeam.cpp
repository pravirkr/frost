#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>

#include <dmt/algorithms/fdmt_boxcar.hpp>
#include <fmt/format.h>

#include <frost/output/cutout.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>

#include "lib/internal/engine_config.hpp"
#include "lib/internal/pipeline_access.hpp"

namespace frost::pipeline {

namespace {

constexpr SizeType kMiB = 1048576;

void require_same_setup(const psrio::BlockSource& first,
                        const psrio::BlockSource& other,
                        SizeType beam) {
    if (other.nchans() != first.nchans() || other.tsamp() != first.tsamp() ||
        other.fch1() != first.fch1() || other.foff() != first.foff()) {
        throw std::invalid_argument(fmt::format(
            "frost: beam {} has a different observing setup (channels, "
            "sampling time or frequency axis) than beam 1",
            beam));
    }
}

// Whether every beam produces an identical FDMTPlan, BoxcarConfig, execution
// target and constructor kill mask so all beams can share one FDMTBoxcar
// engine with per-beam dmt::BeamState storage.
bool can_share_engine(std::span<const config::PipelineConfig> configs,
                      std::span<psrio::BlockSource* const> sources) {
    if (sources.size() <= 1) {
        return false;
    }
    const auto& c0    = configs[0];
    const double cdm0 = resolve_coherent_dm(c0.dedisp, *sources[0]);
    for (SizeType k = 1; k < configs.size(); ++k) {
        const auto& c = configs[k];
        if (c.nsamps_gulp != c0.nsamps_gulp ||
            c.dedisp.device != c0.dedisp.device ||
            c.dedisp.device_id != c0.dedisp.device_id ||
            c.dedisp.dm_min != c0.dedisp.dm_min ||
            c.dedisp.dm_max != c0.dedisp.dm_max ||
            c.dedisp.dm_max_snr_loss != c0.dedisp.dm_max_snr_loss ||
            c.dedisp.dm_pulse_width != c0.dedisp.dm_pulse_width ||
            c.dedisp.subband_max_snr_loss != c0.dedisp.subband_max_snr_loss ||
            resolve_coherent_dm(c.dedisp, *sources[k]) != cdm0 ||
            c.search.boxcar_max != c0.search.boxcar_max ||
            c.search.wtsp != c0.search.wtsp ||
            c.search.use_trapezoid != c0.search.use_trapezoid ||
            c.search.detect_thresh != c0.search.detect_thresh ||
            c.search.peak_mode != c0.search.peak_mode ||
            c.search.max_candidates != c0.search.max_candidates ||
            c.search.max_cands_per_dm != c0.search.max_cands_per_dm ||
            c.search.subband_levels != c0.search.subband_levels ||
            c.search.waterfall_nbits != c0.search.waterfall_nbits ||
            c.rfi.zap_chans != c0.rfi.zap_chans ||
            c.rfi.zap_freqs != c0.rfi.zap_freqs) {
            return false;
        }
    }
    return true;
}

} // namespace

MultiBeamPlan plan_multibeam(const config::PipelineConfig& cfg,
                             std::span<psrio::BlockSource* const> sources,
                             bool gulp_is_default) {
    if (sources.empty()) {
        throw std::invalid_argument("frost: a multi-beam search needs beams");
    }
    for (SizeType k = 1; k < sources.size(); ++k) {
        require_same_setup(*sources[0], *sources[k], k + 1);
    }
    cfg.validate();
    const auto nbeams = static_cast<SizeType>(sources.size());
    const bool device = cfg.dedisp.device != dmt::Backend::kCPU;
    // Read the pool once, before any beam allocates.
    const SizeType pool = engine::memory_pool_bytes(cfg);
    if (pool == 0) {
        throw std::runtime_error(
            "frost: available memory unknown; set --memory-mib for a "
            "multi-beam search");
    }
    const SizeType host = device ? available_host_memory() : 0;

    MultiBeamPlan out;
    out.pool_bytes  = pool;
    out.share_bytes = pool / nbeams;
    auto base       = cfg;
    engine::clamp_gpu_threads(base.dedisp);
    out.beam_threads = engine::effective_threads(base.dedisp);

    out.configs.reserve(nbeams);
    for (SizeType k = 0; k < nbeams; ++k) {
        auto beam_cfg = base;
        // The beam's Pipeline raises max_candidates the same way: plan for it.
        (void)resolve_search_capacity(beam_cfg, *sources[k]);
        beam_cfg.output.output_dir =
            (std::filesystem::path(cfg.output.output_dir) /
             fmt::format("beam{}", k + 1))
                .string();
        if (beam_cfg.cutout.output_dir.empty()) {
            // The beams' cutouts go to the same files.
            beam_cfg.cutout.output_dir = cfg.output.output_dir;
        }
        out.configs.push_back(std::move(beam_cfg));
    }

    if (nbeams == 1 || !can_share_engine(out.configs, sources)) {
        const SizeType share_mib = out.share_bytes / kMiB;
        if (share_mib == 0) {
            throw std::runtime_error(fmt::format(
                "frost: memory pool too small for {} beams", nbeams));
        }
        out.checks.reserve(nbeams);
        SizeType gulp     = 0;
        SizeType shortest = 0;
        for (SizeType k = 0; k < nbeams; ++k) {
            if (nbeams == 1) {
                out.configs[k].memory_limit_mib = share_mib;
            }
            out.checks.push_back(check_memory(out.configs[k], *sources[k],
                                              gulp_is_default, share_mib * kMiB,
                                              host / nbeams));
            if (k == 0 || out.configs[k].nsamps_gulp < gulp) {
                gulp     = out.configs[k].nsamps_gulp;
                shortest = k;
            }
        }
        for (SizeType k = 0; k < nbeams; ++k) {
            if (out.configs[k].nsamps_gulp != gulp) {
                out.configs[k].nsamps_gulp = gulp;
                auto& check                = out.checks[k];
                check = check_memory(out.configs[k], *sources[k], false,
                                     share_mib * kMiB, host / nbeams);
                const auto& cause    = out.checks[shortest];
                check.gulp_requested = cause.gulp_requested;
                check.lowered        = cause.lowered;
                check.subband_floor  = cause.subband_floor;
            }
        }
        return out;
    }

    // Shared FDMTBoxcar across all beams with per-beam dmt::BeamState.
    const auto shared = engine::check_shared_multibeam_memory(
        base, out.configs, sources, gulp_is_default, pool, host);
    out.checks              = shared.checks;
    out.engine_budget_bytes = shared.engine_budget;
    out.beam_state_bytes    = shared.beam_state_bytes;
    for (SizeType k = 0; k < nbeams; ++k) {
        out.configs[k].nsamps_gulp = shared.gulp_used;
    }
    return out;
}

class MultiBeamPipeline::Impl {
public:
    Impl(std::span<const config::PipelineConfig> configs,
         std::span<psrio::BlockSource* const> sources) {
        if (configs.empty() || configs.size() != sources.size()) {
            throw std::invalid_argument(
                "frost: a multi-beam search needs one configuration per beam");
        }
        int max_requested = 1;
        for (SizeType k = 0; k < configs.size(); ++k) {
            if (configs[k].dedisp.nthreads < 1) {
                throw std::invalid_argument("frost: nthreads must be >= 1");
            }
            max_requested = std::max(max_requested, configs[k].dedisp.nthreads);
        }
        for (SizeType k = 1; k < sources.size(); ++k) {
            require_same_setup(*sources[0], *sources[k], k + 1);
            if (configs[k].nsamps_gulp != configs[0].nsamps_gulp) {
                throw std::invalid_argument(
                    "frost: every beam must use the same nsamps_gulp");
            }
            if (configs[k].dedisp.device != configs[0].dedisp.device) {
                throw std::invalid_argument(
                    "frost: every beam must use the same device backend");
            }
        }
        auto dedisp     = configs[0].dedisp;
        dedisp.nthreads = max_requested;
        engine::clamp_gpu_threads(dedisp);
        m_beam_threads = engine::effective_threads(dedisp);
        std::vector<config::PipelineConfig> resolved;
        resolved.reserve(sources.size());
        for (SizeType k = 0; k < sources.size(); ++k) {
            std::filesystem::create_directories(configs[k].output.output_dir);
            auto beam_cfg            = configs[k];
            beam_cfg.dedisp.nthreads = m_beam_threads;
            (void)resolve_search_capacity(beam_cfg, *sources[k]);
            resolved.push_back(std::move(beam_cfg));
        }

        // Read the pool before anything is allocated: the budget below already
        // charges for the cutout buffers.
        const bool share = can_share_engine(resolved, sources);
        SizeType budget  = 0;
        if (share) {
            budget = engine::shared_engine_budget(
                resolved, sources, engine::memory_pool_bytes(resolved[0]));
        } else if (resolved.size() > 1) {
            // Independent engines: split each memory pool evenly between the
            // beams that use it. Beams on different GPUs share no pool; on the
            // CPU all beams share host memory.
            for (SizeType k = 0; k < resolved.size(); ++k) {
                auto& beam_cfg        = resolved[k];
                const SizeType nbeams = engine::beams_in_pool(resolved, k);
                const SizeType pool   = engine::memory_pool_bytes(beam_cfg);
                if (pool > 0) {
                    const SizeType share_mib = (pool / nbeams) / kMiB;
                    if (share_mib == 0) {
                        throw std::runtime_error(fmt::format(
                            "frost: memory pool too small for {} beams",
                            nbeams));
                    }
                    beam_cfg.memory_limit_mib = share_mib;
                }
            }
        }
        if (configs[0].cutout.enabled) {
            m_cutouts = make_cutouts(configs, sources);
        }
        if (share) {
            m_shared_engine = PipelineAccess::make_shared_engine(
                resolved[0], *sources[0], engine::execution(resolved[0].dedisp),
                budget);
        }
        m_beams.reserve(sources.size());
        for (SizeType k = 0; k < sources.size(); ++k) {
            if (m_shared_engine) {
                m_beams.push_back(PipelineAccess::make_with_engine(
                    resolved[k], *sources[k], m_shared_engine, m_cutouts,
                    static_cast<int>(k + 1)));
            } else {
                m_beams.emplace_back(std::move(resolved[k]), *sources[k],
                                     m_cutouts, static_cast<int>(k + 1));
            }
        }
        m_done.assign(sources.size(), 0);
    }

    SizeType execute() {
        const auto n = static_cast<SizeType>(m_beams.size());
        std::vector<SizeType> read(n, 0);
        const auto start = std::chrono::steady_clock::now();
        for (SizeType k = 0; k < n; ++k) {
            if (m_done[k] != 0) {
                continue;
            }
            read[k] = m_beams[k].execute();
            if (read[k] == 0) {
                m_done[k] = 1;
            }
        }
        SizeType total = 0;
        for (const auto r : read) {
            total += r;
        }
        cut_out(total == 0);
        if (total != 0) {
            m_cycles.push_back(std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
        }
        return total;
    }

private:
    static std::shared_ptr<output::CutoutPlan>
    make_cutouts(std::span<const config::PipelineConfig> configs,
                 std::span<psrio::BlockSource* const> sources) {
        const auto& cfg = configs[0];
        auto obs        = output::make_cutout_observation(*sources[0], cfg);
        obs.beams.clear();
        for (SizeType k = 0; k < sources.size(); ++k) {
            auto own = output::make_cutout_observation(*sources[k], configs[k]);
            own.beams.front().id = static_cast<int>(k + 1);
            obs.beams.push_back(std::move(own.beams.front()));
            obs.hdf5_input = obs.hdf5_input || own.hdf5_input;
        }
        obs.nbeams = std::max(obs.nbeams, static_cast<int>(sources.size()));
        auto cut   = cfg.cutout;
        if (cut.output_dir.empty()) {
            cut.output_dir = cfg.output.output_dir;
        }
        auto dedisp = cfg.dedisp;
        engine::clamp_gpu_threads(dedisp);
        return std::make_shared<output::CutoutPlan>(
            cut, obs, "candidates", engine::execution(dedisp), cfg.async_io);
    }

    // One beam after the other, each with every thread.
    void cut_out(bool finished) {
        if (!m_cutouts || m_cutouts_finished) {
            return;
        }
        for (auto& beam : m_beams) {
            beam.cut_out();
        }
        if (finished) {
            (void)m_cutouts->finish();
            m_cutouts_finished = true;
            for (auto& beam : m_beams) {
                beam.cut_out(); // the final counts
            }
        }
    }

public:
    int m_beam_threads = 1;
    std::shared_ptr<dmt::algorithms::FDMTBoxcar> m_shared_engine;
    std::shared_ptr<output::CutoutPlan> m_cutouts; // of all beams
    bool m_cutouts_finished = false;
    std::vector<Pipeline> m_beams;
    std::vector<char> m_done;
    std::vector<double> m_cycles;
};

MultiBeamPipeline::MultiBeamPipeline(
    std::span<const config::PipelineConfig> configs,
    std::span<psrio::BlockSource* const> sources)
    : m_impl(std::make_unique<Impl>(configs, sources)) {}

MultiBeamPipeline::MultiBeamPipeline(MultiBeamPipeline&&) noexcept = default;
MultiBeamPipeline&
MultiBeamPipeline::operator=(MultiBeamPipeline&&) noexcept = default;
MultiBeamPipeline::~MultiBeamPipeline()                    = default;

SizeType MultiBeamPipeline::execute() { return m_impl->execute(); }

SizeType MultiBeamPipeline::nbeams() const { return m_impl->m_beams.size(); }

const Pipeline& MultiBeamPipeline::beam(SizeType index) const {
    return m_impl->m_beams.at(index);
}

std::span<const double> MultiBeamPipeline::cycle_seconds() const {
    return m_impl->m_cycles;
}

} // namespace frost::pipeline
