#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <dmt/algorithms/cfdmt_boxcar.hpp>
#include <dmt/common/backend.hpp>
#include <dmt/common/types.hpp>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <frost/output/cand_writer.hpp>
#include <frost/pipeline/baseband.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/search/candidate.hpp>
#include <frost/search/postprocess.hpp>

#include "lib/pipeline/baseband_rfi.hpp"
#include "lib/pipeline/engine_config.hpp"
#ifdef FROST_ENABLE_GPU
#include "lib/pipeline/baseband_device.hpp"
#include "lib/prepare/device_rfi.hpp" // WaterfallBuffer: the explicit stream
#endif

namespace frost::pipeline {

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
double mib(SizeType bytes) { return static_cast<double>(bytes) / 1048576.0; }
double gib(SizeType bytes) { return static_cast<double>(bytes) / 1073741824.0; }

// Recorded channel and band order: dmt reads descending subbands directly,
// so nothing is reversed on the host.
constexpr psrio::VoltageRead kRecorded{
    .order               = psrio::VoltageOrder::kFreqMajor,
    .frequency_ascending = false,
};

// Bytes of one time sample of one subband: two polarisations, complex.
SizeType subband_sample_bytes(const psrio::BasebandSource& source) {
    const auto bits = static_cast<SizeType>(source.npol()) *
                      static_cast<SizeType>(source.ndim()) *
                      static_cast<SizeType>(source.nbit());
    if (bits % 8 != 0) {
        throw std::invalid_argument(
            "frost baseband: a subband sample is not a whole number of bytes");
    }
    return bits / 8;
}

// Without a limit or a measurable pool, dmt's own default budget.
constexpr SizeType kUnknownPoolBytes = SizeType{10} << 30U;

SizeType pool_bytes(const config::PipelineConfig& cfg, const dmt::Exec& exec) {
    if (cfg.memory_limit_mib > 0)
        return cfg.memory_limit_mib << 20U;
    const auto available = exec.backend == dmt::Backend::kCPU
                               ? available_host_memory()
                               : available_device_memory(exec);
    return available > 0 ? available : kUnknownPoolBytes;
}

// Double-buffered baseband chunk reader: when `async` is true, one reader
// thread fills the idle buffer while the caller analyses RFI and searches.
class BasebandPrefetch {
public:
    BasebandPrefetch(psrio::BasebandSource& source,
                     std::span<const std::uint64_t> groups,
                     SizeType chunk,
                     SizeType slot_bytes,
                     bool async)
        : m_source(&source),
          m_chunk(chunk),
          m_async(async) {
        const std::size_t nslots = async ? 2 : 1;
        for (std::size_t s = 0; s < nslots; ++s) {
            m_bufs[s].resize(groups.size());
            m_spans[s].resize(groups.size());
            for (std::size_t g = 0; g < groups.size(); ++g) {
                const auto nbytes =
                    static_cast<SizeType>(groups[g]) * chunk * slot_bytes;
                m_bufs[s][g].resize(nbytes);
                m_spans[s][g] = m_bufs[s][g];
                m_total_bytes += nbytes;
            }
        }
    }

    BasebandPrefetch(const BasebandPrefetch&)            = delete;
    BasebandPrefetch& operator=(const BasebandPrefetch&) = delete;
    ~BasebandPrefetch() { shutdown(); }

    struct Chunk {
        std::span<const std::vector<std::byte>> groups;
        SizeType nread = 0;
    };

    Chunk next() {
        if (!m_async) {
            const auto start = Clock::now();
            const auto got =
                m_source->read_groups(m_chunk, kRecorded, m_spans[0]);
            m_read_s += seconds_since(start);
            return {m_bufs[0], got};
        }
        ensure_thread();
        if (!m_have_current) {
            request(0);
            m_current      = 0;
            m_have_current = true;
        }
        wait_ready(m_current);
        rethrow();
        const int done = m_current;
        const auto got = m_nread[static_cast<std::size_t>(done)];
        if (got == m_chunk) {
            const int other = 1 - done;
            request(other);
            m_current = other;
        }
        return {m_bufs[static_cast<std::size_t>(done)], got};
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(m_mu);
            m_stop = true;
            m_cv.notify_all();
        }
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

    double read_seconds() const {
        std::lock_guard<std::mutex> lock(m_mu);
        return m_read_s;
    }

    SizeType bytes() const noexcept { return m_total_bytes; }

private:
    void ensure_thread() {
        if (!m_thread.joinable()) {
            m_thread = std::thread([this] { run(); });
        }
    }

    void request(int slot) {
        std::lock_guard<std::mutex> lock(m_mu);
        m_ready[static_cast<std::size_t>(slot)] = false;
        m_requested                             = slot;
        m_cv.notify_all();
    }

    void wait_ready(int slot) {
        std::unique_lock<std::mutex> lock(m_mu);
        m_cv.wait(lock, [&] {
            return m_ready[static_cast<std::size_t>(slot)] || m_eptr;
        });
    }

    void rethrow() {
        std::exception_ptr eptr;
        {
            std::lock_guard<std::mutex> lock(m_mu);
            eptr = m_eptr;
        }
        if (eptr) {
            std::rethrow_exception(eptr);
        }
    }

    void run() {
        while (true) {
            int slot = -1;
            {
                std::unique_lock<std::mutex> lock(m_mu);
                m_cv.wait(lock, [&] { return m_stop || m_requested >= 0; });
                if (m_stop) {
                    return;
                }
                slot        = m_requested;
                m_requested = -1;
            }
            SizeType got   = 0;
            double seconds = 0.0;
            std::exception_ptr eptr;
            try {
                const auto start = Clock::now();
                got              = m_source->read_groups(
                    m_chunk, kRecorded,
                    m_spans[static_cast<std::size_t>(slot)]);
                seconds = seconds_since(start);
            } catch (...) {
                eptr = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(m_mu);
                if (eptr) {
                    m_eptr = eptr;
                    m_cv.notify_all();
                    return;
                }
                m_nread[static_cast<std::size_t>(slot)] = got;
                m_read_s += seconds;
                m_ready[static_cast<std::size_t>(slot)] = true;
                m_cv.notify_all();
            }
        }
    }

    psrio::BasebandSource* m_source;
    SizeType m_chunk;
    bool m_async;
    SizeType m_total_bytes = 0;
    std::array<std::vector<std::vector<std::byte>>, 2> m_bufs;
    std::array<std::vector<std::span<std::byte>>, 2> m_spans;
    std::array<SizeType, 2> m_nread{};
    std::array<bool, 2> m_ready{};
    mutable std::mutex m_mu;
    std::condition_variable m_cv;
    std::thread m_thread;
    int m_requested     = -1;
    int m_current       = 0;
    bool m_have_current = false;
    bool m_stop         = false;
    double m_read_s     = 0.0;
    std::exception_ptr m_eptr;
};

} // namespace

dmt::BasebandFormat baseband_format(const psrio::BasebandSource& source,
                                    config::Sideband sideband) {
    if (sideband == config::Sideband::kUnset) {
        throw std::invalid_argument(
            "frost baseband: the sideband (upper or lower) must be given");
    }
    dmt::BasebandFormat format;
    format.order          = "FTPRI";
    format.nbits          = static_cast<SizeType>(source.nbit());
    format.is_signed      = source.samples_signed();
    format.msb_first      = source.msb_first();
    format.descending     = source.foff() < 0.0;
    format.lower_sideband = sideband == config::Sideband::kLower;
    return format;
}

dmt::CohFDMTBoxcarConfig
make_cohfdmt_config(const config::PipelineConfig& cfg,
                    const psrio::BasebandSource& source,
                    SizeType max_memory_bytes) {
    dmt::CohFDMTBoxcarConfig out;
    auto& c            = out.cfdmt;
    c.f_center         = static_cast<float>(source.center_frequency());
    c.bw_sub           = static_cast<float>(std::abs(source.foff()));
    c.nsub             = static_cast<SizeType>(source.nchan());
    c.t_p              = cfg.baseband.tsamp * 1.0E-6F;
    c.dm_min           = cfg.dedisp.dm_min;
    c.dm_max           = cfg.dedisp.dm_max;
    c.normalize        = true;
    c.skewed_input     = true;
    c.max_memory_bytes = max_memory_bytes;
    c.format           = baseband_format(source, cfg.baseband.sideband);
    const auto groups  = source.group_nchans(kRecorded);
    if (groups.size() > 1) {
        c.subband_groups.assign(groups.begin(), groups.end());
    }
    auto& b            = out.boxcar;
    b.max_boxcar       = cfg.search.boxcar_max;
    b.wtsp             = cfg.search.wtsp;
    b.detect_thresh    = cfg.search.detect_thresh;
    b.peak_mode        = cfg.search.peak_mode;
    b.max_candidates   = cfg.search.max_candidates;
    b.max_cands_per_dm = cfg.search.max_cands_per_dm;
    b.overflow_policy = engine::dmt_overflow_policy(cfg.search.overflow_policy);
    return out;
}

class BasebandPipeline::Impl {
public:
    Impl(const config::PipelineConfig& cfg, psrio::BasebandSource& source)
        : m_cfg(validated(cfg)),
          m_source(source),
          m_exec(engine::execution(m_cfg.dedisp)),
          m_slot(subband_sample_bytes(source)),
          m_groups(source.group_nchans(kRecorded)),
          m_engine(build_engine()),
          m_postprocess(m_cfg.search, postprocess_layout()) {
        const auto& plan = m_engine.get_plan();
        m_offsets        = plan.get_subband_read_offsets();
        m_block          = m_engine.get_block_nsamps();
        m_stride         = m_engine.get_stride_nsamps();
        m_max_offset = *std::max_element(m_offsets.begin(), m_offsets.end());
        allocate_buffers();
        m_rfi.emplace(m_cfg, m_source, plan, m_exec, m_groups, m_stride);
        // The ring keeps every sample a block reads, from the block start to
        // its latest subband's end, one analysis block and one read of a
        // stride.
        m_capacity = m_max_offset + m_block + m_stride + m_rfi->view().block;
        allocate_ring();
        build_notches();
        if (!m_cfg.output.per_gulp_files) {
            m_writer.emplace(std::filesystem::path(m_cfg.output.output_dir) /
                                 "candidates.cand",
                             static_cast<double>(plan.get_tsamp()),
                             output::CandWriter::OpenMode::kTruncate,
                             plan.get_output_time_offset());
        }
        log_plan();
        const auto usage                     = m_engine.get_memory_usage();
        m_profile.engine_reported_bytes      = usage.total();
        m_profile.input_reserved_bytes       = host_buffer_bytes();
        m_profile.rfi_reserved_bytes         = m_rfi->memory().host;
        m_profile.device_rfi_reserved_bytes  = m_rfi->memory().device;
        m_profile.postprocess_reserved_bytes = m_postprocess.memory_usage();
        m_profile.threads                    = m_exec.nthreads;
        m_profile.tsamp     = static_cast<float>(plan.get_tbin());
        m_profile.dm_trials = m_trial_dms.size();
        m_profile.planes.push_back(
            {.f_low_mhz = plan.get_f_min(), .f_high_mhz = plan.get_f_max()});
    }

    SizeType execute() {
        if (m_done)
            return 0;
        const engine::ThreadScope scope(m_exec.nthreads);
        const auto start  = Clock::now();
        const auto before = m_read_end;
        const auto need   = m_position + m_max_offset + m_block;
        clean_to(need);
        if (m_clean_end >= need) {
            search_block(m_block + m_max_offset);
            m_position += m_stride;
        } else {
            // End of the stream: the rest is shorter than a block.
            const auto valid = m_clean_end - m_position;
            search_tail(valid);
            m_done = true;
            finish();
        }
        ++m_profile.gulps;
        m_profile.wall_s += seconds_since(start);
        return m_read_end - before;
    }

    bool finished() const { return m_done; }
    SizeType nsamps_processed() const { return m_profile.samples_searched; }
    const RunProfile& profile() const { return m_profile; }
    const dmt::plans::CohFDMTPlan& plan() const { return m_engine.get_plan(); }

private:
    static config::PipelineConfig validated(const config::PipelineConfig& c) {
        c.validate_baseband();
        auto out = c;
        if (out.dedisp.device != dmt::Backend::kCPU)
            out.dedisp.nthreads = 1;
        return out;
    }

    // At least this fraction of a block is new output, the rest the overlap
    // the next block reads again. 0.5 balances device/ring memory, I/O copies
    // and candidate capacity per block; where the memory budget cannot hold
    // that, 0.25 is tried.
    static constexpr std::array<float, 2> kUsefulFractions{0.5F, 0.25F};

    dmt::algorithms::CohFDMTBoxcar build_engine() {
        for (std::size_t i = 0; i + 1 < kUsefulFractions.size(); ++i) {
            bool host_limited = false;
            try {
                if (auto config =
                        plan_engine(kUsefulFractions[i], false, host_limited))
                    return dmt::algorithms::CohFDMTBoxcar(*config, m_exec);
            } catch (const dmt::MemoryBudgetError&) {
                // dmt: that fraction's block is over the budget.
            }
            if (host_limited) {
                spdlog::warn("Blocks with {:.0f}% useful output exceed "
                             "available host memory; trying {:.0f}% with more "
                             "overlap",
                             kUsefulFractions[i] * 100.0F,
                             kUsefulFractions[i + 1] * 100.0F);
            } else {
                spdlog::warn("Blocks with {:.0f}% useful output do not fit in "
                             "the memory budget; trying {:.0f}% with more "
                             "overlap (raise --memory-mib to avoid)",
                             kUsefulFractions[i] * 100.0F,
                             kUsefulFractions[i + 1] * 100.0F);
            }
        }
        try {
            bool host_limited = false;
            return dmt::algorithms::CohFDMTBoxcar(
                *plan_engine(kUsefulFractions.back(), true, host_limited),
                m_exec);
        } catch (const dmt::MemoryBudgetError& e) {
            throw std::runtime_error(fmt::format(
                "frost baseband: CohFDMTBoxcar needs at least {:.1f} MiB of {} "
                "memory but only {:.1f} MiB is available for the engine; "
                "narrow the DM range, raise --tsamp or --memory-mib",
                mib(e.required_bytes()),
                m_exec.backend == dmt::Backend::kCPU ? "host" : "device",
                mib(e.budget_bytes())));
        }
    }

    // Plans the engine within the backend's pool (10% headroom) less frost's
    // own buffers in that pool, which grow with the block the engine chooses:
    // the budget shrinks by the overshoot until both fit, without allocating
    // engine buffers. On a GPU run, also checks available host memory (cgroup
    // aware), shortening to the next rung before warning. Returns nothing (or
    // throws, when `last`) if the backend pool cannot hold it.
    std::optional<dmt::CohFDMTBoxcarConfig>
    plan_engine(float useful, bool last, bool& host_limited) {
        host_limited      = false;
        const auto pool   = pool_bytes(m_cfg, m_exec);
        const auto target = pool - (pool / 10);
        const auto postproc =
            search::CandidatePostprocessPlan::estimate_memory(m_cfg.search);
        auto budget = target;
        for (int attempt = 0; attempt < 4; ++attempt) {
            auto config = make_cohfdmt_config(m_cfg, m_source, budget);
            config.cfdmt.min_useful_fraction = useful;
            const auto est =
                dmt::algorithms::CohFDMTBoxcar::estimate_plan(config, m_exec);
            const auto block   = est.plan.get_block_nsamps();
            const auto stride  = est.plan.get_stride_nsamps();
            const auto& offs   = est.plan.get_subband_read_offsets();
            const auto max_off = *std::max_element(offs.begin(), offs.end());
            const auto nsub    = static_cast<SizeType>(m_source.nchan());
            const auto n_p     = est.plan.get_n_p();
            const auto rfi     = baseband::BasebandRfi::estimate_memory(
                m_cfg, m_source, m_exec, m_groups, n_p, stride);
            const auto rfi_block =
                baseband::BasebandRfi::geometry(m_source, n_p, stride).block;
            const SizeType read_bufs = m_cfg.async_io ? 2U : 1U;
            const auto ring_and_io   = nsub * m_slot *
                                       ((max_off + block + stride + rfi_block) +
                                        (read_bufs * stride) + block);
            // In the backend's pool: the device copy of a block and the RFI
            // view on a GPU; on the CPU the ring, read chunk, staging, RFI
            // view and candidate post-processing.
            const auto own  = m_exec.backend == dmt::Backend::kCPU
                                  ? ring_and_io + rfi.host + postproc
                                  : (nsub * m_slot * block) + rfi.device;
            const auto used = est.memory.budgeted() + own;
            if (used <= target) {
                if (m_exec.backend != dmt::Backend::kCPU) {
                    const auto host_used =
                        ring_and_io + rfi.host + est.memory.host + postproc;
                    const auto host_avail = available_host_memory();
                    const auto host_room  = host_avail - (host_avail / 10);
                    if (host_avail > 0 && host_used > host_room) {
                        if (!last) {
                            host_limited = true;
                            return std::nullopt;
                        }
                        spdlog::warn(
                            "frost baseband: estimated host memory ({:.1f} "
                            "MiB) exceeds 90% of available host memory "
                            "({:.1f} MiB)",
                            mib(host_used), mib(host_room));
                    }
                }
                return config;
            }
            const auto over = used - target;
            if (own >= target || over >= budget) {
                if (!last)
                    return std::nullopt;
                throw std::runtime_error(fmt::format(
                    "frost baseband: the search needs {:.1f} MiB of {} memory "
                    "({:.1f} MiB frost buffers) but {:.1f} MiB is available; "
                    "narrow the DM range, raise --tsamp or --memory-mib",
                    mib(used),
                    m_exec.backend == dmt::Backend::kCPU ? "host" : "device",
                    mib(own), mib(target)));
            }
            budget -= over;
        }
        if (!last)
            return std::nullopt;
        throw std::runtime_error(
            "frost baseband: could not fit the search in the memory budget");
    }

    search::CandidatePostprocessLayout postprocess_layout() {
        const auto& plan = m_engine.get_plan();
        // A DM that two coarse trials compute is owned by one; the others'
        // rows are dropped and the rest numbered without gaps, so trial
        // adjacency in clustering spans the coarse seams.
        const auto owned = plan.get_row_owned();
        const auto nfine = plan.get_ndm_fine();
        m_dense_row.assign(owned.size(), kUnowned);
        m_trial_dms.clear();
        for (SizeType row = 0; row < owned.size(); ++row) {
            if (owned[row] == 0)
                continue;
            m_dense_row[row] = static_cast<std::uint32_t>(m_trial_dms.size());
            m_trial_dms.push_back(plan.get_dm(row / nfine, row % nfine));
        }
        search::CandidatePostprocessLayout layout;
        layout.nchans         = plan.get_nchans();
        layout.tsamp          = static_cast<double>(plan.get_tsamp());
        layout.frequency_step = static_cast<double>(plan.get_bw_chan());
        layout.f_bottom_mhz   = static_cast<double>(plan.get_f_min());
        layout.trial_dms      = m_trial_dms;
        return layout;
    }

    void allocate_buffers() {
        const auto ngroups = m_groups.size();
        m_ring.resize(ngroups);
        m_prefetch.emplace(m_source, m_groups, m_stride, m_slot,
                           m_cfg.async_io);
        std::vector<SizeType> block_bytes(ngroups);
        for (std::size_t g = 0; g < ngroups; ++g) {
            const auto nchan = static_cast<SizeType>(m_groups[g]);
            block_bytes[g]   = nchan * m_block * m_slot;
        }
        // Subband s in recorded order: its group and channel in the group.
        for (std::size_t g = 0; g < ngroups; ++g) {
            for (SizeType c = 0; c < m_groups[g]; ++c)
                m_subband.push_back({g, c});
        }
        if (m_subband.size() != m_offsets.size()) {
            throw std::logic_error("frost baseband: subband count mismatch");
        }
#ifdef FROST_ENABLE_GPU
        if (m_exec.backend != dmt::Backend::kCPU) {
            m_queue.emplace(m_exec.backend, m_exec.device);
            m_upload.emplace(m_exec.backend, m_exec.device, block_bytes);
            m_profile.device_upload_reserved_bytes = m_upload->device_bytes();
            return;
        }
#endif
        m_staging.resize(ngroups);
        m_staging_spans.resize(ngroups);
        for (std::size_t g = 0; g < ngroups; ++g) {
            m_staging[g].resize(block_bytes[g]);
            m_staging_spans[g] = m_staging[g];
        }
    }

    void allocate_ring() {
        for (std::size_t g = 0; g < m_groups.size(); ++g) {
            m_ring[g].resize(static_cast<SizeType>(m_groups[g]) * m_capacity *
                             m_slot);
        }
    }

    SizeType host_buffer_bytes() const {
        SizeType total = 0;
        for (const auto& r : m_ring)
            total += r.size();
        if (m_prefetch)
            total += m_prefetch->bytes();
        for (const auto& s : m_staging)
            total += s.size();
#ifdef FROST_ENABLE_GPU
        if (m_upload)
            total += m_upload->device_bytes(); // pinned staging
#endif
        return total;
    }

    // Static --zap-freqs become sky-frequency notches on every block: the
    // notched bins are removed before the channel statistics, so the noise
    // tables do not change.
    void build_notches() {
        for (const auto& range : m_cfg.rfi.zap_freqs)
            m_notches.push_back({range.lo, range.hi});
    }

    // Reads up to one stride of samples and appends them to the ring.
    void read_chunk() {
        const auto chunk = m_prefetch->next();
        m_profile.read_s = m_prefetch->read_seconds() + m_extract_s;
        const auto got   = chunk.nread;
        if (got < m_stride)
            m_eof = true;
        if (got == 0)
            return;
        for (std::size_t g = 0; g < m_groups.size(); ++g) {
            for (SizeType c = 0; c < m_groups[g]; ++c) {
                const auto* src =
                    chunk.groups[g].data() + (c * m_stride * m_slot);
                ring_write(g, c, m_read_end, src, got);
            }
        }
        m_read_end += got;
        m_profile.samples_read += got;
    }

    // Reads and analyses until the ring is clean up to stream sample
    // `need`, or to the end of the stream. An analysis block runs once it
    // has been read whole; it is final up to the next block's start, where
    // the view's overlapping frames end.
    void clean_to(SizeType need) {
        const auto& view = m_rfi->view();
        while (m_clean_end < need) {
            if (m_read_end >= m_rfi_pos + view.block) {
                analyse(view.block);
                m_rfi_pos += view.stride;
                m_clean_end = m_rfi_pos;
                continue;
            }
            if (m_eof) {
                if (m_read_end > m_rfi_pos)
                    analyse(m_read_end - m_rfi_pos);
                m_rfi_pos   = m_read_end;
                m_clean_end = m_read_end;
                return;
            }
            read_chunk();
        }
    }

    // Copies the analysis block at m_rfi_pos (of which `valid` samples are
    // data) from the ring, analyses it and writes noise over the spans it
    // flags.
    void analyse(SizeType valid) {
        const auto t     = Clock::now();
        const auto& view = m_rfi->view();
        for (std::size_t g = 0; g < m_groups.size(); ++g) {
            auto* base = reinterpret_cast<std::byte*>(m_rfi->staging(g).data());
            for (SizeType c = 0; c < m_groups[g]; ++c) {
                auto* dst = base + (c * view.block * m_slot);
                ring_read(g, c, m_rfi_pos, dst, valid);
                if (valid < view.block) {
                    std::memset(dst + (valid * m_slot), 0,
                                (view.block - valid) * m_slot);
                }
            }
        }
        m_rfi_copy_s += seconds_since(t);
        const auto gaps = m_source.gap_spans(m_rfi_pos, valid);
#ifdef FROST_ENABLE_GPU
        const auto stream = m_queue ? m_queue->stream() : dmt::Stream{};
#else
        const auto stream = dmt::Stream{};
#endif
        const auto spans = m_rfi->analyse(m_rfi_pos, valid, gaps, stream);
        const auto tf    = Clock::now();
        for (const auto& span : spans) {
            for (std::size_t s = 0; s < m_subband.size(); ++s) {
                const auto [g, c] = m_subband[s];
                ring_fill(g, c, s, span.start, span.count);
            }
        }
        m_rfi_fill_s += seconds_since(tf);
        const auto& totals = m_rfi->totals();
        m_profile.rfi_s += seconds_since(t);
        m_profile.rfi_bandpass_s += totals.last.t_bandpass;
        m_profile.rfi_moments_s += totals.last.t_moments;
        m_profile.rfi_scan_s += totals.last.t_scan;
        m_profile.rfi_flags_s += totals.last.t_flags;
        log_analysis(totals, valid);
    }

    void log_analysis(const baseband::RfiTotals& totals, SizeType valid) {
        const auto& r = totals.last;
        spdlog::debug("RFI view at sample {}: rows flagged {} (broad {}, "
                      "dropout {}, kadane {}); channels masked {} (zapped "
                      "{}, dead {}, moments {}, iqrm {}, grown {})",
                      m_rfi_pos, r.samps_flagged, r.samps_broad,
                      r.samps_dropout, r.samps_kadane, r.chans_masked,
                      r.chans_zapped, r.chans_dead, r.chans_moments,
                      r.chans_iqrm, r.chans_grown);
        if (!m_rfi_flag_warned && r.nsamps > 0 &&
            r.samps_flagged * 20 > r.nsamps) {
            spdlog::warn("RFI excision replaced {:.1f}% of the voltages of "
                         "{:.3f} s from sample {} with noise ({} rows "
                         "broad-band); pulses crossing them lose that signal",
                         100.0 * static_cast<double>(r.samps_flagged) /
                             static_cast<double>(r.nsamps),
                         static_cast<double>(valid) * m_source.tsamp(),
                         m_rfi_pos, r.samps_broad);
            m_rfi_flag_warned = true;
        }
    }

    std::byte* ring_at(std::size_t g, SizeType c, SizeType sample) {
        return m_ring[g].data() +
               (((c * m_capacity) + (sample % m_capacity)) * m_slot);
    }

    void ring_write(std::size_t g,
                    SizeType c,
                    SizeType sample,
                    const std::byte* src,
                    SizeType n) {
        const auto first = std::min(n, m_capacity - (sample % m_capacity));
        std::memcpy(ring_at(g, c, sample), src, first * m_slot);
        if (first < n) {
            std::memcpy(ring_at(g, c, sample + first), src + (first * m_slot),
                        (n - first) * m_slot);
        }
    }

    void ring_read(std::size_t g,
                   SizeType c,
                   SizeType sample,
                   std::byte* dst,
                   SizeType n) {
        const auto first = std::min(n, m_capacity - (sample % m_capacity));
        std::memcpy(dst, ring_at(g, c, sample), first * m_slot);
        if (first < n) {
            std::memcpy(dst + (first * m_slot), ring_at(g, c, sample + first),
                        (n - first) * m_slot);
        }
    }

    // Noise over `n` samples of recorded subband `s` from stream `sample`.
    void ring_fill(
        std::size_t g, SizeType c, SizeType s, SizeType sample, SizeType n) {
        const auto first = std::min(n, m_capacity - (sample % m_capacity));
        m_rfi->fill(s, sample, ring_at(g, c, sample), first);
        if (first < n)
            m_rfi->fill(s, sample + first, ring_at(g, c, sample + first),
                        n - first);
    }

    // Fills the block staging: subband s from its own offset, `valid`
    // samples from the block start onwards being data (zero past them).
    void extract(std::span<std::span<std::uint8_t>> staging, SizeType valid) {
        for (std::size_t s = 0; s < m_subband.size(); ++s) {
            const auto [g, c] = m_subband[s];
            auto* dst        = reinterpret_cast<std::byte*>(staging[g].data()) +
                               (c * m_block * m_slot);
            const auto start = m_position + m_offsets[s];
            const auto n     = valid > m_offsets[s]
                                   ? std::min(valid - m_offsets[s], m_block)
                                   : SizeType{0};
            if (n > 0) {
                if (start + m_capacity < m_read_end || start + n > m_clean_end)
                    throw std::logic_error("frost baseband: ring underrun");
                ring_read(g, c, start, dst, n);
            }
            if (n < m_block) {
                std::memset(dst + (n * m_slot), 0, (m_block - n) * m_slot);
            }
        }
    }

    dmt::CohFDMTMask block_mask() {
        const auto channel = m_rfi->plan_mask(m_position, m_offsets, m_block);
        // dmt rebuilds its noise tables whenever the mask changes.
        if (!std::equal(channel.begin(), channel.end(), m_last_mask.begin(),
                        m_last_mask.end())) {
            ++m_mask_changes;
            if (spdlog::should_log(spdlog::level::debug)) {
                const auto killed = [](std::span<const std::uint8_t> m,
                                       SizeType c) {
                    return c < m.size() && m[c] == 0;
                };
                SizeType masked  = 0;
                SizeType changed = 0;
                const auto n     = std::max(channel.size(), m_last_mask.size());
                for (SizeType c = 0; c < n; ++c) {
                    const bool now    = killed(channel, c);
                    const bool before = killed(m_last_mask, c);
                    masked += now ? 1 : 0;
                    changed += now != before ? 1 : 0;
                }
                spdlog::debug("Channel mask at sample {}: {} channels masked, "
                              "{} changed",
                              m_position, masked, changed);
            }
            m_last_mask.assign(channel.begin(), channel.end());
        }
        if (!channel.empty())
            ++m_masked_blocks;
        return {.channel = channel, .notch = m_notches};
    }

    // A full block: every subband's samples are in the ring.
    void search_block(SizeType valid) {
        auto view = run_engine(valid, false);
        publish(view, false);
    }

    // The last block, of which the first `valid` raw samples (from the
    // block start, before subband offsets) are data.
    void search_tail(SizeType valid) {
        if (valid == 0) {
            publish(dmt::CandidateResultView{}, true);
            return;
        }
        auto view = run_engine(valid, true);
        publish(view, true);
    }

    dmt::CandidateResultView run_engine(SizeType valid, bool tail) {
        const auto mask = block_mask();
        auto t          = Clock::now();
#ifdef FROST_ENABLE_GPU
        if (m_upload) {
            std::vector<std::span<std::uint8_t>> spans(m_groups.size());
            for (std::size_t g = 0; g < m_groups.size(); ++g)
                spans[g] = m_upload->host(g);
            extract(spans, valid);
            m_extract_s += seconds_since(t);
            m_profile.read_s  = m_prefetch->read_seconds() + m_extract_s;
            t                 = Clock::now();
            const auto stream = m_queue->stream();
            const auto groups = m_upload->upload(stream);
            const auto view =
                tail ? m_engine.execute_tail(groups, valid, mask, stream)
                     : m_engine.execute(groups, mask, stream);
            m_profile.dedisp_s += seconds_since(t);
            return view;
        }
#endif
        extract(m_staging_spans, valid);
        m_extract_s += seconds_since(t);
        m_profile.read_s = m_prefetch->read_seconds() + m_extract_s;
        t                = Clock::now();
        std::vector<std::span<const std::uint8_t>> groups(m_groups.size());
        for (std::size_t g = 0; g < m_groups.size(); ++g)
            groups[g] = m_staging[g];
        const std::span<const std::span<const std::uint8_t>> in(groups);
        const auto view = tail ? m_engine.execute_tail(in, valid, mask)
                               : m_engine.execute(in, mask);
        m_profile.dedisp_s += seconds_since(t);
        return view;
    }

    void publish(const dmt::CandidateResultView& view, bool final) {
        m_profile.dropped_global += view.dropped_global;
        m_profile.dropped_per_dm += view.dropped_per_dm;
        if (!m_profile.planes.empty()) {
            auto& p = m_profile.planes.front();
            p.detected += view.total_detected;
            p.emitted += view.emitted_count;
            p.dropped_global += view.dropped_global;
            p.dropped_per_dm += view.dropped_per_dm;
        }
        if (view.overflowed() && !m_overflow_warned) {
            spdlog::warn("CohFDMTBoxcar candidate capacity exceeded: dropped "
                         "{} per DM and {} globally",
                         view.dropped_per_dm, view.dropped_global);
            m_overflow_warned = true;
        }
        // Rows of DMs another coarse trial owns are dropped; the rest get
        // their dense trial index (DM in double from the plan).
        m_filtered.clear();
        for (auto raw : view.candidates) {
            if (raw.dm_idx >= m_dense_row.size() ||
                m_dense_row[raw.dm_idx] == kUnowned)
                continue;
            raw.dm_idx = m_dense_row[raw.dm_idx];
            m_filtered.push_back(raw);
        }
        dmt::CandidateResultView owned = view;
        owned.candidates               = m_filtered;
        // The engine counts output samples over the stream; a later block
        // never reports a peak before what it has searched.
        const auto searched =
            static_cast<SizeType>(m_engine.get_searched_nsamps());
        m_profile.samples_searched = searched;
        const auto processed       = postprocess(owned, searched, final);
        m_profile.cluster_s += processed.cluster_s;
        m_profile.dedup_s += processed.dedup_s;
        m_profile.peak_pending_candidates = std::max(
            m_profile.peak_pending_candidates, processed.pending_candidates);
        const auto t = Clock::now();
        if (m_writer)
            m_writer->write(processed.candidates);
        m_profile.write_s += seconds_since(t);
        m_profile.candidates += processed.candidates.size();
        for (const auto& giant : processed.candidates) {
            if (search::giant_boxcar_width(giant) >= kWideBoxcarSamples)
                ++m_profile.wide_boxcars;
        }
    }

    // The shared overflow message names intensity remedies (gulp length);
    // a baseband run has none, so its remedies replace them.
    search::CandidatePostprocessResult postprocess(
        const dmt::CandidateResultView& owned, SizeType searched, bool final) {
        try {
            // No channel mask: baseband searches only the full band
            // (validate_baseband() rejects subband_levels), and the sub-band
            // sliver skip never applies to level 0.
            return m_postprocess.execute(owned, searched, owned.input_nsamps,
                                         final, searched);
        } catch (const std::runtime_error& e) {
            constexpr std::string_view kOverflow =
                "Pending candidate capacity exceeded";
            if (!std::string_view(e.what()).starts_with(kOverflow))
                throw;
            throw std::runtime_error(
                "Pending candidate capacity exceeded; increase "
                "--max-pending-candidates or reduce candidate production (a "
                "higher --detect-thresh, a smaller --boxcar-max or a "
                "narrower DM range); --max-pending-candidates 0 means "
                "--max-candidates, at most 1048576");
        }
    }

    void finish() {
        if (m_prefetch)
            m_prefetch->shutdown();
        const auto& totals = m_rfi->totals();
        spdlog::info(
            "RFI: {} of {} view rows flagged; {} raw samples per subband "
            "replaced with noise ({} lost by the recorder); channel mask on "
            "{} of {} blocks, changed {} times",
            totals.rows_flagged, totals.rows, totals.samples_noise,
            totals.samples_gap, m_masked_blocks, m_profile.gulps + 1,
            m_mask_changes);
        spdlog::info("Read seconds: disk {:.2f}, extract {:.2f}; RFI seconds: "
                     "copy {:.2f}, view {:.2f}, clean {:.2f}, noise "
                     "statistics {:.2f}, noise fill {:.2f}",
                     m_prefetch ? m_prefetch->read_seconds() : 0.0, m_extract_s,
                     m_rfi_copy_s, totals.view_s, totals.clean_s,
                     totals.stats_s, m_rfi_fill_s);
        const auto lost = m_source.dropped_samples();
        if (lost > 0) {
            spdlog::warn("{} raw samples were lost by the recorder and read "
                         "as zeros ({:.3f} s)",
                         lost, static_cast<double>(lost) * m_source.tsamp());
        }
    }

    void log_plan() const {
        const auto& plan = m_engine.get_plan();
        const auto tbin  = plan.get_tbin();
        spdlog::info(
            "Baseband: {} subbands in {} group(s), {:.4f}-{:.4f} MHz, {:.4g} "
            "MHz each, {} sideband, {} bits",
            plan.get_nsub(), m_groups.size(), plan.get_f_min(),
            plan.get_f_max(), plan.get_bw_sub(),
            config::to_string(m_cfg.baseband.sideband), m_source.nbit());
        spdlog::info("CohFDMT plan: n_p {}, tsamp {:.4g} us, {} channels; DM "
                     "{}-{}: {} coherent x {} fine trials ({} owned)",
                     plan.get_n_p(), plan.get_tsamp() * 1.0E6,
                     plan.get_nchans(), plan.get_dm_min(), plan.get_dm_max(),
                     plan.get_ndm_coh(), plan.get_ndm_fine(),
                     m_trial_dms.size());
        spdlog::info(
            "Blocks of {} raw samples ({:.3f} s), stride {} ({:.3f} s); "
            "subband offsets up to {} ({:.3f} s); host ring {:.2f} GiB",
            m_block, static_cast<double>(m_block) * tbin, m_stride,
            static_cast<double>(m_stride) * tbin, m_max_offset,
            static_cast<double>(m_max_offset) * tbin, gib(host_buffer_bytes()));
        const auto& view = m_rfi->view();
        const auto rfi   = m_rfi->memory();
        spdlog::info("RFI view: {} channels per subband, {:.4g} ms rows, {} "
                     "rows per analysis ({:.3f} s); one channel mask per "
                     "block; {:.1f} MiB host, {:.1f} MiB device",
                     view.n_v,
                     static_cast<double>(view.tscrunch * view.hop) * tbin *
                         1.0E3,
                     view.rows, static_cast<double>(view.stride) * tbin,
                     mib(rfi.host), mib(rfi.device));
        const auto usage = m_engine.get_memory_usage();
        spdlog::info("device {}; nthreads {}; CohFDMTBoxcar {:.1f} MiB of {} "
                     "memory ({:.1f} MiB more on the host)",
                     dmt::to_string(m_exec.backend), m_exec.nthreads,
                     mib(usage.budgeted()),
                     m_exec.backend == dmt::Backend::kCPU ? "host" : "device",
                     mib(usage.host));
    }

    static constexpr std::uint32_t kUnowned =
        std::numeric_limits<std::uint32_t>::max();

    struct SubbandSlot {
        std::size_t group = 0;
        SizeType channel  = 0;
    };

    config::PipelineConfig m_cfg;
    psrio::BasebandSource& m_source;
    dmt::Exec m_exec;
    SizeType m_slot = 0;
    std::vector<std::uint64_t> m_groups;
    std::vector<std::uint32_t> m_dense_row;
    std::vector<double> m_trial_dms;
    dmt::algorithms::CohFDMTBoxcar m_engine;
    search::CandidatePostprocessPlan m_postprocess;
    std::vector<SizeType> m_offsets;
    SizeType m_block      = 0;
    SizeType m_stride     = 0;
    SizeType m_max_offset = 0;
    SizeType m_capacity   = 0;
    std::vector<SubbandSlot> m_subband;
    std::vector<std::vector<std::byte>> m_ring;
    std::optional<BasebandPrefetch> m_prefetch;
    std::vector<std::vector<std::uint8_t>> m_staging;
    std::vector<std::span<std::uint8_t>> m_staging_spans;
#ifdef FROST_ENABLE_GPU
    std::optional<device::WaterfallBuffer> m_queue;
    std::optional<device::BasebandUpload> m_upload;
#endif
    std::optional<baseband::BasebandRfi> m_rfi;
    std::vector<dmt::FreqRange> m_notches;
    std::vector<dmt::RawCandidate> m_filtered;
    std::optional<output::CandWriter> m_writer;
    RunProfile m_profile;
    SizeType m_read_end    = 0; // stream samples read into the ring
    SizeType m_position    = 0; // stream sample of the next block's start
    SizeType m_rfi_pos     = 0; // stream sample of the next RFI analysis
    SizeType m_clean_end   = 0; // ring samples final (RFI replaced)
    bool m_eof             = false;
    bool m_done            = false;
    bool m_overflow_warned = false;
    bool m_rfi_flag_warned = false;
    std::vector<std::uint8_t> m_last_mask;
    SizeType m_mask_changes  = 0;
    SizeType m_masked_blocks = 0;
    double m_extract_s       = 0.0;
    double m_rfi_copy_s      = 0.0;
    double m_rfi_fill_s      = 0.0;
};

BasebandPipeline::BasebandPipeline(const config::PipelineConfig& cfg,
                                   psrio::BasebandSource& source)
    : m_impl(std::make_unique<Impl>(cfg, source)) {}
BasebandPipeline::BasebandPipeline(BasebandPipeline&&) noexcept = default;
BasebandPipeline&
BasebandPipeline::operator=(BasebandPipeline&&) noexcept = default;
BasebandPipeline::~BasebandPipeline()                    = default;

SizeType BasebandPipeline::execute() { return m_impl->execute(); }
bool BasebandPipeline::finished() const { return m_impl->finished(); }
SizeType BasebandPipeline::nsamps_processed() const {
    return m_impl->nsamps_processed();
}
const RunProfile& BasebandPipeline::profile() const {
    return m_impl->profile();
}
const dmt::plans::CohFDMTPlan& BasebandPipeline::plan() const {
    return m_impl->plan();
}

} // namespace frost::pipeline
