#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include <omp.h>

#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/multibeam.hpp>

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

// Threads for each beam: the caller's OpenMP threads split evenly, at least
// one per beam.
int threads_per_beam(SizeType nbeams) {
    const int total = std::max(omp_get_max_threads(), 1);
    return std::max(1, total / static_cast<int>(std::max<SizeType>(nbeams, 1)));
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
         std::span<psrio::BlockSource* const> sources)
        : m_threads(threads_per_beam(sources.size())) {
        if (configs.empty() || configs.size() != sources.size()) {
            throw std::invalid_argument(
                "frost: a multi-beam search needs one configuration per beam");
        }
        for (SizeType k = 1; k < sources.size(); ++k) {
            require_same_setup(*sources[0], *sources[k], k + 1);
            if (configs[k].nsamps_gulp != configs[0].nsamps_gulp) {
                throw std::invalid_argument(
                    "frost: every beam must use the same nsamps_gulp");
            }
        }
        // Each engine reads the thread count when it is built (on the CPU
        // backend it is dmt's OpenMP thread count), so build each beam with
        // its share; restore the caller's count afterwards.
        const int caller = omp_get_max_threads();
        m_beams.reserve(sources.size());
        try {
            for (SizeType k = 0; k < sources.size(); ++k) {
                std::filesystem::create_directories(
                    configs[k].output.output_dir);
                omp_set_num_threads(m_threads);
                m_beams.emplace_back(configs[k], *sources[k]);
            }
        } catch (...) {
            omp_set_num_threads(caller);
            throw;
        }
        omp_set_num_threads(caller);
        m_done.assign(sources.size(), 0);
    }

    SizeType execute() {
        const auto n = static_cast<int>(m_beams.size());
        std::vector<SizeType> read(m_beams.size(), 0);
        std::vector<std::exception_ptr> errors(m_beams.size());
        const auto start = std::chrono::steady_clock::now();
        // Beams in parallel, each with its share of the threads for the
        // OpenMP regions inside it (nested one level).
        const int levels = omp_get_max_active_levels();
        omp_set_max_active_levels(std::max(levels, 2));
#pragma omp parallel for num_threads(n) schedule(static, 1)
        for (int k = 0; k < n; ++k) {
            const auto idx = static_cast<std::size_t>(k);
            if (m_done[idx] != 0) {
                continue;
            }
            omp_set_num_threads(m_threads);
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
        omp_set_max_active_levels(levels);
        for (const auto& e : errors) {
            if (e) {
                std::rethrow_exception(e);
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

    int m_threads = 1;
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
