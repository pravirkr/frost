#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <omp.h>

#include <frost/output/cutout.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>

#include "lib/internal/engine_config.hpp"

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

// On a GPU backend (or CPU with nthreads == 1), beams run in turn on one
// host thread so a GPU job needs only one CPU core. On multi-core CPU runs,
// `outer` beams run in parallel with `inner` threads each, without exceeding
// `nthreads`.
struct ThreadSplit {
    int outer = 1;
    int inner = 1;
};

ThreadSplit split_threads(const config::DedispConfig& cfg, SizeType nbeams) {
    const int total = engine::effective_threads(cfg);
    const int outer = cfg.device == dmt::Backend::kCPU
                          ? std::min(static_cast<int>(nbeams), total)
                          : 1;
    return {.outer = outer, .inner = std::max(1, total / outer)};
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
    out.pool_bytes           = pool;
    out.share_bytes          = pool / nbeams;
    out.beam_threads         = split_threads(cfg.dedisp, nbeams).inner;
    const SizeType share_mib = out.share_bytes / kMiB;
    if (share_mib == 0) {
        throw std::runtime_error(
            fmt::format("frost: memory pool too small for {} beams", nbeams));
    }
    out.configs.reserve(nbeams);
    out.checks.reserve(nbeams);
    auto base = cfg;
    engine::clamp_gpu_threads(base.dedisp);
    SizeType gulp     = 0;
    SizeType shortest = 0; // the beam that sets the gulp
    for (SizeType k = 0; k < nbeams; ++k) {
        auto beam_cfg             = base;
        beam_cfg.memory_limit_mib = share_mib;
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
        out.checks.push_back(check_memory(beam_cfg, *sources[k],
                                          gulp_is_default, share_mib * kMiB,
                                          host / nbeams));
        if (k == 0 || beam_cfg.nsamps_gulp < gulp) {
            gulp     = beam_cfg.nsamps_gulp;
            shortest = k;
        }
        out.configs.push_back(std::move(beam_cfg));
    }
    // One gulp for every beam: re-check any beam planned at a longer one.
    for (SizeType k = 0; k < nbeams; ++k) {
        if (out.configs[k].nsamps_gulp != gulp) {
            out.configs[k].nsamps_gulp = gulp;
            auto& check                = out.checks[k];
            check = check_memory(out.configs[k], *sources[k], false,
                                 share_mib * kMiB, host / nbeams);
            // Shortened for the beam that needed it, not chosen by the user.
            const auto& cause    = out.checks[shortest];
            check.gulp_requested = cause.gulp_requested;
            check.lowered        = cause.lowered;
            check.subband_floor  = cause.subband_floor;
        }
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
        const auto split = split_threads(configs[0].dedisp, sources.size());
        m_outer_threads  = split.outer;
        m_inner_threads  = split.inner;
        if (configs[0].cutout.enabled) {
            m_cutouts = make_cutouts(configs, sources);
        }
        m_beams.reserve(sources.size());
        for (SizeType k = 0; k < sources.size(); ++k) {
            std::filesystem::create_directories(configs[k].output.output_dir);
            auto beam_cfg            = configs[k];
            beam_cfg.dedisp.nthreads = m_inner_threads;
            m_beams.emplace_back(std::move(beam_cfg), *sources[k], m_cutouts,
                                 static_cast<int>(k + 1));
        }
        m_done.assign(sources.size(), 0);
    }

    SizeType execute() {
        const auto n = static_cast<int>(m_beams.size());
        std::vector<SizeType> read(m_beams.size(), 0);
        const auto start = std::chrono::steady_clock::now();
        if (m_outer_threads <= 1) {
            for (int k = 0; k < n; ++k) {
                const auto idx = static_cast<std::size_t>(k);
                if (m_done[idx] != 0) {
                    continue;
                }
                read[idx] = m_beams[idx].execute();
                if (read[idx] == 0) {
                    m_done[idx] = 1;
                }
            }
        } else {
            std::vector<std::exception_ptr> errors(m_beams.size());
            // Beams in parallel, each with its share of the CPU threads.
            const int levels = omp_get_max_active_levels();
            if (m_inner_threads > 1) {
                omp_set_max_active_levels(std::max(levels, 2));
            }
#pragma omp parallel for num_threads(m_outer_threads) schedule(static, 1)
            for (int k = 0; k < n; ++k) {
                const auto idx = static_cast<std::size_t>(k);
                if (m_done[idx] != 0) {
                    continue;
                }
                try {
                    read[idx] = m_beams[idx].execute();
                    if (read[idx] == 0) {
                        m_done[idx] = 1;
                    }
                } catch (...) {
                    errors[idx] = std::current_exception();
                    m_done[idx] = 1;
                }
            }
            if (m_inner_threads > 1) {
                omp_set_max_active_levels(levels);
            }
            for (const auto& e : errors) {
                if (e) {
                    std::rethrow_exception(e);
                }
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
    int m_outer_threads = 1;
    int m_inner_threads = 1;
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
