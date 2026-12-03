#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include <omp.h>
#include <spdlog/spdlog.h>

#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>

#include "lib/pipeline/engine_config.hpp"

namespace frost::pipeline {

namespace {

constexpr SizeType kMiB = 1048576;

void require_same_setup(const psrio::BlockSource& first,
                        const psrio::BlockSource& other,
                        SizeType beam) {
    const auto a = data_frequency_axis(first);
    const auto b = data_frequency_axis(other);
    if (other.nchans() != first.nchans() || other.tsamp() != first.tsamp() ||
        a.f0 != b.f0 || a.df != b.df) {
        throw std::invalid_argument(
            "frost: beam " + std::to_string(beam) +
            " has a different observing setup (channels, sampling time or "
            "frequency axis) than beam 1");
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
    SizeType pool =
        device ? available_device_memory({.backend = cfg.dedisp.device,
                                          .device  = cfg.dedisp.device_id})
               : available_host_memory();
    const SizeType limit = cfg.memory_limit_mib * kMiB;
    if (limit != 0) {
        pool = pool != 0 ? std::min(pool, limit) : limit;
    }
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
        throw std::runtime_error("frost: memory pool too small for " +
                                 std::to_string(nbeams) + " beams");
    }
    out.configs.reserve(nbeams);
    out.checks.reserve(nbeams);
    SizeType gulp = 0;
    for (SizeType k = 0; k < nbeams; ++k) {
        auto beam_cfg             = cfg;
        beam_cfg.dedisp.nthreads  = engine::effective_threads(cfg.dedisp);
        beam_cfg.memory_limit_mib = share_mib;
        beam_cfg.output.output_dir =
            (std::filesystem::path(cfg.output.output_dir) /
             ("beam" + std::to_string(k + 1)))
                .string();
        out.checks.push_back(check_memory(beam_cfg, *sources[k],
                                          gulp_is_default, share_mib * kMiB,
                                          host / nbeams));
        gulp = k == 0 ? beam_cfg.nsamps_gulp
                      : std::min(gulp, beam_cfg.nsamps_gulp);
        out.configs.push_back(std::move(beam_cfg));
    }
    // One gulp for every beam: re-check any beam planned at a longer one.
    for (SizeType k = 0; k < nbeams; ++k) {
        if (out.configs[k].nsamps_gulp != gulp) {
            out.configs[k].nsamps_gulp = gulp;
            out.checks[k] = check_memory(out.configs[k], *sources[k], false,
                                         share_mib * kMiB, host / nbeams);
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
        if (configs[0].dedisp.device != dmt::Backend::kCPU &&
            max_requested > 1) {
            spdlog::warn("Backend {} ignores nthreads ({}); using 1 host "
                         "thread",
                         dmt::to_string(configs[0].dedisp.device),
                         max_requested);
        }
        const auto split = split_threads(configs[0].dedisp, sources.size());
        m_outer_threads  = split.outer;
        m_inner_threads  = split.inner;
        m_beams.reserve(sources.size());
        for (SizeType k = 0; k < sources.size(); ++k) {
            std::filesystem::create_directories(configs[k].output.output_dir);
            auto beam_cfg            = configs[k];
            beam_cfg.dedisp.nthreads = m_inner_threads;
            m_beams.emplace_back(std::move(beam_cfg), *sources[k]);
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
        if (total != 0) {
            m_cycles.push_back(std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
        }
        return total;
    }

    int m_outer_threads = 1;
    int m_inner_threads = 1;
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
