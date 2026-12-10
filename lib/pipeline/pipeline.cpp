#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <dmt/algorithms/fdmt_boxcar.hpp>
#include <dmt/common/backend.hpp>
#include <fmt/format.h>
#include <omp.h>
#include <spdlog/spdlog.h>

#include <frost/output/cand_writer.hpp>
#include <frost/pipeline/memory.hpp>
#include <frost/pipeline/pipeline.hpp>
#include <frost/prepare/rfi.hpp>
#include <frost/search/candidate.hpp>
#include <frost/search/postprocess.hpp>

#include "lib/output/file_ledger.hpp"
#include "lib/pipeline/engine_config.hpp"
#include "lib/prepare/device_psrfits.hpp"
#include "lib/prepare/device_rfi.hpp"
#include "lib/prepare/psrfits_raw.hpp"
#include "lib/prepare/waterfall_codes.hpp"

namespace frost::pipeline {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

SizeType giant_width(const search::Giant& giant) {
    return search::giant_boxcar_width(giant);
}

void set_log_level(int verbosity) {
    if (verbosity <= 0) {
        spdlog::set_level(spdlog::level::warn);
    } else if (verbosity == 1) {
        spdlog::set_level(spdlog::level::info);
    } else {
        spdlog::set_level(spdlog::level::debug);
    }
}

SizeType read_block(psrio::BlockSource& source,
                    std::span<uint8_t> dest,
                    SizeType nsamps) {
    const auto nread = source.read_block(
        nsamps, std::span<std::byte>(reinterpret_cast<std::byte*>(dest.data()),
                                     dest.size()));
    return static_cast<SizeType>(nread);
}

SizeType resolve_beam(const config::OutputConfig& out,
                      const psrio::BlockSource& ds) {
    if (out.beam > 0) {
        return out.beam;
    }
    return ds.beam() > 0 ? static_cast<SizeType>(ds.beam()) : 1;
}

// open_input checks this for files and rings. Memory sources skip that path.
void require_searchable(const psrio::BlockSource& source) {
    if (source.nifs() != 1) {
        throw std::invalid_argument(fmt::format(
            "frost: search reads one IF; this input has {}", source.nifs()));
    }
    if (source.nchans() == 0 || source.bytes_per_sample() == 0) {
        throw std::invalid_argument("frost: input has no frequency channels");
    }
    (void)to_data_type(source.sample_type());
}

void log_rfi_report(const prepare::rfi::RfiReport& r) {
    spdlog::debug("RFI: channels masked {} (zapped {}, dead {}, moments {}, "
                  "iqrm {}, grown {}); samples flagged {} (broad {}, dropout "
                  "{}, kadane {}); cells narrow {}, kadane_spectrum {}, "
                  "kadane_channel {}; fill fallbacks {}",
                  r.chans_masked, r.chans_zapped, r.chans_dead, r.chans_moments,
                  r.chans_iqrm, r.chans_grown, r.samps_flagged, r.samps_broad,
                  r.samps_dropout, r.samps_kadane, r.cells_narrow,
                  r.cells_kadane_spectrum, r.cells_kadane_channel,
                  r.fill_fallbacks);
    spdlog::debug("RFI timing (s): bandpass {:.3f}, moments {:.3f}, scan "
                  "{:.3f}, flags {:.3f}, apply {:.3f}",
                  r.t_bandpass, r.t_moments, r.t_scan, r.t_flags, r.t_apply);
}

// The calibrated waterfall as 8-bit codes (lib/prepare/waterfall_codes.hpp).
void quantise_waterfall(std::span<const float> waterfall,
                        std::vector<uint8_t>& codes) {
    codes.resize(waterfall.size());
    const auto n = static_cast<std::ptrdiff_t>(waterfall.size());
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        codes[static_cast<std::size_t>(i)] =
            prepare::codes::quantise(waterfall[static_cast<std::size_t>(i)]);
    }
}

} // namespace

// One beam, one raw buffer (two with prefetch). The reader thread fills the
// idle buffer while the caller searches the other. FDMT history stays on the
// caller.
class GulpPrefetch {
public:
    GulpPrefetch(psrio::BlockSource& source,
                 SizeType block,
                 SizeType stride,
                 bool async,
                 int threads)
        : m_source(&source),
          m_block(block),
          m_async(async),
          m_threads(std::max(threads, 1)),
          m_bufs{std::vector<uint8_t>(block * stride),
                 std::vector<uint8_t>(async ? block * stride : 0)} {}

    GulpPrefetch(const GulpPrefetch&)            = delete;
    GulpPrefetch& operator=(const GulpPrefetch&) = delete;

    ~GulpPrefetch() { shutdown(); }

    struct Gulp {
        uint8_t* data  = nullptr;
        SizeType nread = 0;
    };

    Gulp next() {
        if (!m_async) {
            return read_sync();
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
        Gulp gulp{m_bufs[static_cast<std::size_t>(done)].data(), m_nread[done]};
        if (gulp.nread == m_block) {
            const int other = 1 - done;
            request(other);
            m_current = other;
        }
        return gulp;
    }

    double read_seconds() const {
        std::lock_guard<std::mutex> lock(m_mu);
        return m_read_s;
    }

private:
    void ensure_thread() {
        if (!m_thread.joinable()) {
            m_thread = std::thread([this] { run(); });
        }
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

    void request(int slot) {
        std::lock_guard<std::mutex> lock(m_mu);
        m_ready[slot] = false;
        m_requested   = slot;
        m_cv.notify_all();
    }

    void wait_ready(int slot) {
        std::unique_lock<std::mutex> lock(m_mu);
        m_cv.wait(lock, [&] { return m_ready[slot] || m_eptr; });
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

    Gulp read_sync() {
        const auto start     = Clock::now();
        const SizeType nread = read_block(*m_source, m_bufs[0], m_block);
        {
            std::lock_guard<std::mutex> lock(m_mu);
            m_read_s += seconds_since(start);
        }
        return {m_bufs[0].data(), nread};
    }

    void run() {
        // The reader decodes with the OpenMP threads its owner was built
        // with (a multi-beam search gives each beam a share).
        omp_set_num_threads(m_threads);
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
            SizeType nread = 0;
            double seconds = 0.0;
            std::exception_ptr eptr;
            try {
                const auto start = Clock::now();
                nread            = read_block(
                    *m_source, m_bufs[static_cast<std::size_t>(slot)], m_block);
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
                m_nread[slot] = nread;
                m_read_s += seconds;
                m_ready[slot] = true;
                m_cv.notify_all();
            }
        }
    }

    psrio::BlockSource* m_source = nullptr;
    SizeType m_block             = 0;
    bool m_async                 = false;
    int m_threads                = 1;
    std::vector<uint8_t> m_bufs[2];
    SizeType m_nread[2] = {0, 0};
    bool m_ready[2]     = {false, false};
    int m_current       = 0;
    bool m_have_current = false;
    int m_requested     = -1;
    bool m_stop         = false;
    double m_read_s     = 0.0;
    std::exception_ptr m_eptr;
    mutable std::mutex m_mu;
    std::condition_variable m_cv;
    std::thread m_thread;
};

#ifdef FROST_ENABLE_GPU
// Streams raw 8- or 16-bit search-mode PSRFITS chunks through a small pinned
// host ring straight into DeviceRfi's float32 device input buffer. With
// `async == true`, a single reader thread overlaps disk reads, H2D transfers
// and GPU decode of gulp N+1 with FDMTBoxcar and host clustering of gulp N.
class RawPsrfitsPrefetch {
public:
    RawPsrfitsPrefetch(psrio::BlockSource& source,
                       dmt::Backend backend,
                       int device_id,
                       const psrio::formats::psrfits::RawLayout& layout,
                       bool fswap,
                       SizeType block,
                       dmt::DeviceSpan<float> dest,
                       bool async)
        : m_source(&source),
          m_block(block),
          m_chunk_samples(detail::psrfits_raw_chunk_samples(layout, block)),
          m_dest(dest),
          m_async(async),
          m_decoder(backend, device_id, layout, fswap, m_chunk_samples, async) {
    }

    RawPsrfitsPrefetch(const RawPsrfitsPrefetch&)            = delete;
    RawPsrfitsPrefetch& operator=(const RawPsrfitsPrefetch&) = delete;

    ~RawPsrfitsPrefetch() { shutdown(); }

    SizeType take(dmt::Stream compute_stream) {
        if (!m_async) {
            return read_sync(compute_stream);
        }
        ensure_thread();
        if (!m_started) {
            trigger(false);
            m_started = true;
        }
        wait_ready();
        rethrow();
        SizeType nread = 0;
        {
            std::lock_guard<std::mutex> lock(m_mu);
            nread   = m_nread;
            m_ready = false;
        }
        if (nread > 0) {
            m_decoder.wait_decode_on_stream(compute_stream);
        }
        return nread;
    }

    void prefetch_next(dmt::Stream compute_stream) {
        if (!m_async) {
            return;
        }
        ensure_thread();
        m_decoder.record_rfi_done(compute_stream);
        trigger(true);
    }

    [[nodiscard]] double read_seconds() const {
        std::lock_guard<std::mutex> lock(m_mu);
        return m_read_s;
    }

    [[nodiscard]] SizeType device_bytes() const noexcept {
        return m_decoder.device_bytes();
    }

    [[nodiscard]] SizeType host_pinned_bytes() const noexcept {
        return m_decoder.host_pinned_bytes();
    }

private:
    void ensure_thread() {
        if (!m_thread.joinable()) {
            m_thread = std::thread([this] { run(); });
        }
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
        // Called from the destructor, possibly while an exception unwinds:
        // a device error here must not reach std::terminate.
        try {
            m_decoder.synchronize_decode_stream();
        } catch (...) {
        }
    }

    void trigger(bool wait_rfi) {
        std::lock_guard<std::mutex> lock(m_mu);
        m_ready     = false;
        m_wait_rfi  = wait_rfi;
        m_requested = true;
        m_cv.notify_all();
    }

    void wait_ready() {
        std::unique_lock<std::mutex> lock(m_mu);
        m_cv.wait(lock, [&] { return m_ready || m_eptr; });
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

    SizeType read_sync(dmt::Stream compute_stream) {
        SizeType total = 0;
        double read_s  = 0.0;
        while (total < m_block) {
            const SizeType want = std::min(m_chunk_samples, m_block - total);
            m_decoder.wait_slot(0);
            const auto t0      = Clock::now();
            const SizeType got = detail::read_psrfits_raw(
                *m_source, want, m_decoder.pinned_host(0), m_sync_cal);
            read_s += seconds_since(t0);
            if (got == 0) {
                break;
            }
            m_decoder.decode_chunk(0, got, m_sync_cal, m_dest, total,
                                   compute_stream);
            total += got;
            if (got < want) {
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lock(m_mu);
            m_read_s += read_s;
        }
        return total;
    }

    void run() {
        // Keep PSRFITS disk reads on 1 OpenMP thread (docs/decisions.md,
        // "RFI and calibration").
        omp_set_num_threads(1);
        try {
            m_decoder.bind_device();
        } catch (...) {
            std::lock_guard<std::mutex> lock(m_mu);
            m_eptr = std::current_exception();
            m_cv.notify_all();
            return;
        }
        psrio::formats::psrfits::RawCalibration cals[2];
        while (true) {
            bool wait_rfi = false;
            {
                std::unique_lock<std::mutex> lock(m_mu);
                m_cv.wait(lock, [&] { return m_stop || m_requested; });
                if (m_stop) {
                    return;
                }
                wait_rfi    = m_wait_rfi;
                m_requested = false;
            }
            SizeType total = 0;
            double read_s  = 0.0;
            std::exception_ptr eptr;
            try {
                if (wait_rfi) {
                    m_decoder.wait_rfi_on_decode_stream();
                }
                int slot = 0;
                while (total < m_block) {
                    const SizeType want =
                        std::min(m_chunk_samples, m_block - total);
                    m_decoder.wait_slot(slot);
                    const auto t0      = Clock::now();
                    const SizeType got = detail::read_psrfits_raw(
                        *m_source, want, m_decoder.pinned_host(slot),
                        cals[slot]);
                    read_s += seconds_since(t0);
                    if (got == 0) {
                        break;
                    }
                    m_decoder.decode_chunk(slot, got, cals[slot], m_dest,
                                           total);
                    total += got;
                    slot = 1 - slot;
                    if (got < want) {
                        break;
                    }
                }
                if (total > 0) {
                    m_decoder.record_decode_done();
                }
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
                m_nread = total;
                m_read_s += read_s;
                m_ready = true;
                m_cv.notify_all();
            }
        }
    }

    psrio::BlockSource* m_source = nullptr;
    SizeType m_block             = 0;
    SizeType m_chunk_samples     = 0;
    dmt::DeviceSpan<float> m_dest;
    bool m_async   = false;
    bool m_started = false;
    device::DevicePsrfitsDecoder m_decoder;
    psrio::formats::psrfits::RawCalibration m_sync_cal;
    SizeType m_nread = 0;
    bool m_ready     = false;
    bool m_requested = false;
    bool m_wait_rfi  = false;
    bool m_stop      = false;
    double m_read_s  = 0.0;
    std::exception_ptr m_eptr;
    mutable std::mutex m_mu;
    std::condition_variable m_cv;
    std::thread m_thread;
};
#endif

FrequencyAxis data_frequency_axis(const psrio::BlockSource& ds) {
    FrequencyAxis axis{.f0 = ds.fch1(), .df = ds.foff()};
    const auto nchans = static_cast<SizeType>(ds.nchans());
    if (ds.fswap_enabled() && nchans > 0) {
        axis.f0 += static_cast<double>(nchans - 1) * axis.df;
        axis.df = -axis.df;
    }
    return axis;
}

// Lower edge of the lowest channel: no candidate's band starts below it.
double band_bottom_mhz(const psrio::BlockSource& ds) {
    const auto axis   = data_frequency_axis(ds);
    const auto nchans = static_cast<double>(ds.nchans());
    const double last = axis.f0 + ((nchans - 1.0) * axis.df);
    return std::min(axis.f0, last) - (0.5 * std::abs(axis.df));
}

prepare::rfi::BlockLayout rfi_block_layout(const psrio::BlockSource& ds,
                                           SizeType capacity) {
    prepare::rfi::BlockLayout layout;
    layout.nchans     = static_cast<SizeType>(ds.nchans());
    layout.max_nsamps = capacity;
    layout.dtype      = to_data_type(ds.sample_type());
    layout.tsamp      = ds.tsamp();
    const auto axis   = data_frequency_axis(ds);
    layout.f0         = axis.f0;
    layout.df         = axis.df;
    return layout;
}

double resolve_coherent_dm(const config::DedispConfig& cfg,
                           const psrio::BlockSource& data_source) {
    if (cfg.coherent_dm)
        return *cfg.coherent_dm;
    return data_source.refdm().value_or(0.0);
}

SizeType subband_plane_count(SizeType levels) {
    SizeType planes = 0;
    for (SizeType k = 0; k <= levels; ++k) {
        planes += (SizeType{2} << k) - 1;
    }
    return planes;
}

SizeType search_call_capacity(const config::SearchConfig& cfg, SizeType rows) {
    if (cfg.subband_levels == 0 ||
        cfg.overflow_policy != dmt::OverflowPolicy::kKeepBrightest) {
        return cfg.max_candidates;
    }
    return std::max(cfg.max_candidates, rows * cfg.max_cands_per_dm);
}

SizeType resolve_search_capacity(config::PipelineConfig& cfg,
                                 const psrio::BlockSource& data_source) {
    if (cfg.search.subband_levels == 0 ||
        cfg.search.overflow_policy != dmt::OverflowPolicy::kKeepBrightest)
        return cfg.search.max_candidates;
    const auto plan =
        dedisp::make_dmt_fdmt_plan(make_dedisp_plan_config(cfg, data_source));
    cfg.search.max_candidates =
        search_call_capacity(cfg.search, engine::searched_rows(plan));
    return cfg.search.max_candidates;
}

dedisp::DedispPlanConfig
make_dedisp_plan_config(const config::PipelineConfig& cfg,
                        const psrio::BlockSource& data_source) {
    dedisp::DedispPlanConfig dd;
    dd.nchans               = static_cast<SizeType>(data_source.nchans());
    dd.dt                   = static_cast<float>(data_source.tsamp());
    const auto axis         = data_frequency_axis(data_source);
    dd.f0                   = static_cast<float>(axis.f0);
    dd.df                   = static_cast<float>(axis.df);
    dd.dm_min               = cfg.dedisp.dm_min;
    dd.dm_max               = cfg.dedisp.dm_max;
    dd.dm_tol               = cfg.dedisp.dm_tol;
    dd.dm_pulse_width       = cfg.dedisp.dm_pulse_width;
    dd.dm_max_snr_loss      = cfg.dedisp.dm_max_snr_loss;
    dd.chan_dm              = resolve_coherent_dm(cfg.dedisp, data_source);
    dd.subband_max_snr_loss = cfg.dedisp.subband_max_snr_loss;
    dd.dm_dtype             = cfg.dedisp.dm_dtype;
    dd.block_nsamps         = cfg.nsamps_gulp;
    dd.subband_depth        = cfg.search.subband_levels;
    return dd;
}

// Validate before constructing the engine and allocating gulp storage.
config::PipelineConfig validated(config::PipelineConfig cfg,
                                 const psrio::BlockSource& source) {
    cfg.validate();
    (void)resolve_search_capacity(cfg, source);
    if (cfg.memory_limit_mib)
        (void)check_memory(cfg, source, false);
    return cfg;
}

namespace {
using engine::boxcar_config;
using engine::execution;
using engine::fdmt_kill_mask;

dmt::algorithms::FDMTBoxcar make_search(const config::PipelineConfig& cfg,
                                        const psrio::BlockSource& source,
                                        dmt::Exec exec,
                                        std::span<const uint8_t> kill_mask) {
    auto plan =
        dedisp::make_dmt_fdmt_plan(make_dedisp_plan_config(cfg, source));
    const auto delay = engine::plan_lag(plan);
    if (cfg.nsamps_gulp <= delay + cfg.search.boxcar_max)
        throw std::invalid_argument(
            "nsamps_gulp must exceed the dedispersion max_delay (" +
            std::to_string(delay) + ") plus boxcar_max (" +
            std::to_string(cfg.search.boxcar_max) + ")");
    // The selected pool less frost's own buffers in it; dmt takes its
    // fastest path inside that.
    const SizeType budget = engine_memory_budget(cfg, source);
    spdlog::debug("FDMTBoxcar memory budget {:.1f} MiB",
                  static_cast<double>(budget) / 1048576.0);
    return dmt::algorithms::FDMTBoxcar(
        std::move(plan), boxcar_config(cfg.search), true, exec, 1,
        dmt::algorithms::kFDMTAutoFuse, 0, budget, kill_mask);
}

void log_dm_grid(const config::DedispConfig& cfg,
                 const psrio::BlockSource& source,
                 const dmt::plans::FDMTPlan& plan) {
    const auto& dms      = plan.get_dm_grid_final();
    const double chan_dm = plan.get_chan_dm();
    const auto refdm     = source.refdm();
    spdlog::info("{} DM trials from {:.3f} to {:.3f} ({}); coherent DM {:g}{}",
                 dms.size(), dms.empty() ? 0.0F : dms.front(),
                 dms.empty() ? 0.0F : dms.back(),
                 cfg.dm_max_snr_loss > 0.0F
                     ? fmt::format("S/N loss {:g}", cfg.dm_max_snr_loss)
                     : fmt::format("dm_tol {:g}", cfg.dm_tol),
                 chan_dm, cfg.coherent_dm ? "" : " (auto)");
    if (chan_dm != 0.0 && cfg.dm_max_snr_loss == 0.0F) {
        spdlog::warn("dm_tol spacing ignores coherent dedispersion and is "
                     "too coarse near DM {:g}; set --dm-max-snr-loss to "
                     "space trials for it",
                     chan_dm);
    }
    if (cfg.coherent_dm && *cfg.coherent_dm == 0.0F && refdm && *refdm != 0.0) {
        spdlog::info("The input was coherently dedispersed to DM {:g}; "
                     "--coherent-dm auto models it",
                     *refdm);
    }
}

// Warn when a wide zero-DM broad-band boxcar spans a large fraction of the
// minimum-DM dispersion sweep across the active band: on high-frequency or
// narrow bands, bright astrophysical bursts can look zero-DM and be
// self-zapped.
void warn_wide_broad_boxcar(const config::PipelineConfig& cfg,
                            const psrio::BlockSource& source,
                            std::span<const uint8_t> static_mask) {
    if (!cfg.rfi.broad.enabled || cfg.rfi.broad.boxcar_max <= 1 ||
        !(cfg.dedisp.dm_min > 0.0F) || !(source.tsamp() > 0.0)) {
        return;
    }
    const auto axis   = data_frequency_axis(source);
    const auto nchans = static_cast<SizeType>(source.nchans());
    // Not infinity: -ffast-math assumes no infinities (docs/architecture.md,
    // "Numerics"). With every channel masked, f_hi > f_lo fails below.
    double f_lo = std::numeric_limits<double>::max();
    double f_hi = 0.0;
    for (SizeType c = 0; c < nchans; ++c) {
        if (!static_mask.empty() && static_mask[c] == 0) {
            continue;
        }
        const double f = axis.f0 + (static_cast<double>(c) * axis.df);
        f_lo           = std::min(f_lo, f);
        f_hi           = std::max(f_hi, f);
    }
    if (!(f_lo > 0.0) || !(f_hi > f_lo)) {
        return;
    }
    const double sweep_s     = static_cast<double>(dmt::kDispConst) *
                               static_cast<double>(cfg.dedisp.dm_min) *
                               ((1.0 / (f_lo * f_lo)) - (1.0 / (f_hi * f_hi)));
    const double sweep_samps = sweep_s / source.tsamp();
    if (sweep_samps > 0.0 &&
        static_cast<double>(cfg.rfi.broad.boxcar_max) > 0.25 * sweep_samps) {
        spdlog::warn(
            "rfi.broad.boxcar_max ({} samples, {:.2f} ms) exceeds 25% of the "
            "minimum-DM dispersion sweep across the active band ({:.2f} ms / "
            "{:.0f} samples at DM {:g}); bright bursts can be self-zapped "
            "(consider --rfi-broad-boxcar-max 1)",
            cfg.rfi.broad.boxcar_max,
            static_cast<double>(cfg.rfi.broad.boxcar_max) * source.tsamp() *
                1.0e3,
            sweep_s * 1.0e3, sweep_samps, cfg.dedisp.dm_min);
    }
}

} // namespace

class Pipeline::Impl {
public:
    Impl(config::PipelineConfig cfg, psrio::BlockSource& source)
        : m_cfg(validated(std::move(cfg), source)),
          m_source(source),
          m_nchans(source.nchans()),
          m_stride(source.bytes_per_sample()),
          m_block(m_cfg.nsamps_gulp),
          m_dt(source.tsamp()),
          m_df(data_frequency_axis(source).df),
          m_dtype(to_data_type(source.sample_type())),
          m_exec(execution(m_cfg.dedisp)),
          m_rfi(m_cfg.rfi,
                rfi_block_layout(source, m_block),
                m_cfg.baseline_length),
          m_static_mask(m_rfi.channel_mask().begin(),
                        m_rfi.channel_mask().end()),
          m_engine(
              make_search(m_cfg,
                          source,
                          m_exec,
                          fdmt_kill_mask(m_static_mask,
                                         std::vector<uint8_t>(m_nchans, 1U),
                                         m_df < 0.0,
                                         m_fdmt_mask))),
          m_postprocess(m_cfg.search,
                        {m_nchans, m_dt, m_df, band_bottom_mhz(source)}) {
        require_searchable(source);
        set_log_level(m_cfg.verbosity);
        if (m_cfg.dedisp.device != dmt::Backend::kCPU &&
            m_cfg.dedisp.nthreads > 1) {
            spdlog::warn("Backend {} ignores nthreads ({}); using 1 host "
                         "thread",
                         dmt::to_string(m_cfg.dedisp.device),
                         m_cfg.dedisp.nthreads);
            m_cfg.dedisp.nthreads = 1;
        }
        m_max_delay = engine::plan_lag(m_engine.get_plan());
#ifdef FROST_ENABLE_GPU
        if (m_exec.backend != dmt::Backend::kCPU) {
            m_device_buffer.emplace(m_exec.backend, m_exec.device);
            // On a GPU every block is cleaned on the device and never
            // returns to the host (docs/decisions.md).
            m_device_rfi.emplace(m_exec.backend, m_exec.device, m_cfg.rfi,
                                 rfi_block_layout(source, m_block),
                                 m_cfg.baseline_length,
                                 m_cfg.search.waterfall_nbits == 8);
            if (const auto raw = detail::psrfits_raw_layout(source)) {
                auto dev_in = m_device_rfi->input_float_buffer(m_block);
                m_raw_prefetch.emplace(source, m_exec.backend, m_exec.device,
                                       *raw, source.fswap_enabled(), m_block,
                                       dev_in, m_cfg.async_io);
            }
        }
        if (!m_raw_prefetch)
#endif
        {
            // Keep PSRFITS host reads at 1 OpenMP thread (docs/decisions.md,
            // "RFI and calibration": multi-thread pread regresses on KVM
            // nodes while 1 thread saturates I/O).
            const int io_threads =
                detail::is_psrfits_source(source) ? 1 : m_exec.nthreads;
            m_prefetch.emplace(source, m_block, m_stride, m_cfg.async_io,
                               io_threads);
        }
        spdlog::info("device {}; nthreads {}; FDMTBoxcar search; rfi={}{}",
                     dmt::to_string(m_exec.backend), m_exec.nthreads,
#ifdef FROST_ENABLE_GPU
                     m_device_rfi ? "device" : "host",
                     m_raw_prefetch ? "; psrfits=gpu-raw" : ""
#else
                     "host", ""
#endif
        );
        log_dm_grid(m_cfg.dedisp, source, m_engine.get_plan());
        warn_wide_broad_boxcar(m_cfg, source, m_static_mask);
        m_active_fdmt_mask = m_static_mask;
        if (m_df < 0.0) {
            std::ranges::reverse(m_active_fdmt_mask);
        }
        if (!m_cfg.output.per_gulp_files) {
            m_writer.emplace(std::filesystem::path(m_cfg.output.output_dir) /
                                 "candidates.cand",
                             m_dt);
        }
#ifdef FROST_ENABLE_GPU
        if (m_raw_prefetch) {
            m_profile.input_reserved_bytes =
                m_raw_prefetch->host_pinned_bytes();
        } else
#endif
        {
            m_profile.input_reserved_bytes =
                m_block * m_stride * (m_cfg.async_io ? 2 : 1);
        }
        const auto engine_memory        = m_engine.get_memory_usage();
        m_profile.engine_reported_bytes = engine_memory.total();
        spdlog::info("FDMTBoxcar allocated {:.1f} MiB of {} memory ({:.1f} "
                     "MiB more on the host), chunk {} samples, search "
                     "latency {} samples",
                     static_cast<double>(engine_memory.budgeted()) / 1048576.0,
                     m_exec.backend == dmt::Backend::kCPU ? "host" : "device",
                     static_cast<double>(engine_memory.host) / 1048576.0,
                     m_engine.get_chunk_nsamps(),
                     m_engine.get_search_latency());
        for (const auto& plane : m_engine.get_search_plans()) {
            m_profile.planes.push_back({.subband_level = plane.subband_level,
                                        .subband_idx   = plane.subband_idx,
                                        .staggered     = plane.staggered,
                                        .f_low_mhz     = plane.f_low_mhz,
                                        .f_high_mhz    = plane.f_high_mhz});
        }
        m_profile.postprocess_reserved_bytes = m_postprocess.memory_usage();
        m_profile.threads                    = m_exec.nthreads;
        m_profile.dm_trials = m_engine.get_plan().get_dm_grid_final().size();
        m_profile.tsamp     = static_cast<float>(m_dt);
    }

    SizeType execute() {
        const engine::ThreadScope scope(m_exec.nthreads);
        const auto start = Clock::now();
        const auto nread = execute_block();
        m_profile.wall_s += seconds_since(start);
        return nread;
    }
    SizeType nsamps_processed() const { return m_profile.samples_searched; }
    const RunProfile& profile() const { return m_profile; }

private:
    void write_candidates(std::span<const search::Giant> candidates) {
        if (m_writer) {
            m_writer->write(candidates);
            return;
        }
        // Carried peaks belong to the gulp containing the peak, including
        // when the engine closes them during a later call or EOF flush.
        std::map<SizeType, std::vector<search::Giant>> gulps;
        for (const auto& giant : candidates)
            gulps[(giant.samp_idx / m_block) * m_block].push_back(giant);
        for (const auto& [origin, rows] : gulps) {
            const auto offset = static_cast<std::time_t>(
                std::floor(static_cast<double>(origin) * m_dt));
            const auto path =
                std::filesystem::path(m_cfg.output.output_dir) /
                output::cand_filename(m_source.utc_start() + offset,
                                      resolve_beam(m_cfg.output, m_source));
            if (!m_file_ledger)
                m_file_ledger.emplace();
            const bool seen = m_file_ledger->seen_before(path);
            output::CandWriter writer(
                path, m_dt,
                seen ? output::CandWriter::OpenMode::kAppend
                     : output::CandWriter::OpenMode::kTruncate);
            writer.write(rows);
        }
    }

    void publish(const dmt::CandidateResultView& result,
                 SizeType duration_samples,
                 bool final = false) {
        m_profile.dropped_global += result.dropped_global;
        m_profile.dropped_per_dm += result.dropped_per_dm;
        if (result.plane_counts.size() == m_profile.planes.size()) {
            for (std::size_t i = 0; i < result.plane_counts.size(); ++i) {
                const auto& c = result.plane_counts[i];
                auto& p       = m_profile.planes[i];
                p.detected += c.total_detected;
                p.emitted += c.emitted_count;
                p.dropped_global += c.dropped_global;
                p.dropped_per_dm += c.dropped_per_dm;
            }
        }
        if (result.overflowed() && !m_overflow_warned) {
            spdlog::warn(
                "FDMTBoxcar candidate capacity exceeded: dropped {} per DM "
                "and {} globally{}",
                result.dropped_per_dm, result.dropped_global,
                m_cfg.search.overflow_policy == dmt::OverflowPolicy::kDropNew
                    ? " (the first detections were kept; "
                      "--overflow-policy keep_brightest keeps the brightest)"
                    : " (the brightest of the narrow and of the wide widths "
                      "were kept)");
            m_overflow_warned = true;
        }
        // Host results are synchronous; device results were copied back
        // (stream synchronized) before publish, so the frontier is current.
        const auto frontier =
            static_cast<SizeType>(m_engine.get_candidate_frontier());
        const auto processed = m_postprocess.execute(
            result, m_profile.samples_read, duration_samples, final, frontier,
            m_active_fdmt_mask);
        spdlog::debug("Candidates: {} from FDMTBoxcar (dropped {} per DM, {} "
                      "globally), frontier {}, {} pending after "
                      "post-processing",
                      result.candidates.size(), result.dropped_per_dm,
                      result.dropped_global, frontier,
                      processed.pending_candidates);
        m_profile.cluster_s += processed.cluster_s;
        m_profile.dedup_s += processed.dedup_s;
        m_profile.peak_pending_candidates = std::max(
            m_profile.peak_pending_candidates, processed.pending_candidates);
        const auto all = processed.candidates;
        const auto t   = Clock::now();
        write_candidates(all);
        m_profile.write_s += seconds_since(t);
        m_profile.candidates += all.size();
        for (const auto& giant : all) {
            if (giant_width(giant) >= kWideBoxcarSamples)
                ++m_profile.wide_boxcars;
        }
    }

    // Planes that lost detections to the capacity, so a starved sub-band
    // plane shows in -v output.
    void log_plane_drops() const {
        if (m_profile.planes.size() < 2)
            return;
        for (const auto& p : m_profile.planes) {
            if (p.dropped_global == 0 && p.dropped_per_dm == 0)
                continue;
            spdlog::info("Plane {}.{}{} ({:.2f}-{:.2f} MHz): {} of {} "
                         "detections dropped ({} per DM, {} globally)",
                         p.subband_level, p.subband_idx,
                         p.staggered ? " staggered" : "", p.f_low_mhz,
                         p.f_high_mhz, p.dropped_global + p.dropped_per_dm,
                         p.detected, p.dropped_per_dm, p.dropped_global);
        }
    }

    void flush() {
        if (m_flushed)
            return;
        const auto t = Clock::now();
        // drain() also searches the samples still behind the skewed-window
        // search latency; flush() would leave them unsearched. It is a host
        // call: every device execute was followed by a synchronizing
        // copy_result().
        const auto result = m_engine.drain();
        m_profile.dedisp_s += seconds_since(t);
        publish(result, m_last_nread, true);
        m_flushed = true;
        log_plane_drops();
        if (m_profile.samples_read > 0 && m_profile.samples_searched == 0 &&
            m_profile.candidates == 0) {
            spdlog::warn("Cold prefix of {} samples left nothing to search: "
                         "read {} sample(s), searched 0",
                         m_max_delay, m_profile.samples_read);
        }
    }

    SizeType execute_block() {
        if (m_eof) {
            flush();
            return 0;
        }
        SizeType nread = 0;
        GulpPrefetch::Gulp gulp;
#ifdef FROST_ENABLE_GPU
        if (m_raw_prefetch) {
            nread            = m_raw_prefetch->take(m_device_buffer->stream());
            m_profile.read_s = m_raw_prefetch->read_seconds();
        } else
#endif
        {
            gulp             = m_prefetch->next();
            m_profile.read_s = m_prefetch->read_seconds();
            nread            = gulp.nread;
        }
        m_eof = nread < m_block;
        if (nread == 0) {
            flush();
            return 0;
        }
        m_profile.samples_read += nread;
        ++m_profile.gulps;
        m_last_nread = nread;
        auto t       = Clock::now();
        prepare::rfi::RfiReport report;
        std::span<const float> waterfall;
        // Effective channel mask of this gulp, in input channel order.
        std::span<const uint8_t> mask;
        const bool codes = m_cfg.search.waterfall_nbits == 8;
#ifdef FROST_ENABLE_GPU
        dmt::DeviceSpan<const float> device_waterfall;
        dmt::DeviceSpan<const uint8_t> device_codes;
        if (m_device_rfi) {
            const auto cleaned =
                m_raw_prefetch
                    ? m_device_rfi->execute_device(nread, m_block,
                                                   m_device_buffer->stream())
                    : m_device_rfi->execute({gulp.data, nread * m_stride},
                                            m_stride, nread, m_block,
                                            m_device_buffer->stream());
            report      = cleaned.report;
            m_gulp_mask = cleaned.channel_mask;
            mask        = m_gulp_mask;
            if (codes)
                device_codes = m_device_rfi->codes_to_fdmt(
                    m_nchans, m_block, nread, m_df < 0.0,
                    m_device_buffer->stream(), report);
            else
                device_waterfall = m_device_rfi->normalize_to_fdmt(
                    m_nchans, m_block, nread, m_df < 0.0,
                    m_device_buffer->stream());
            // Sample the decoder's device buffers before the reader thread
            // wakes and may resize them.
            if (m_raw_prefetch) {
                m_raw_decode_bytes = std::max(m_raw_decode_bytes,
                                              m_raw_prefetch->device_bytes());
            }
            // DeviceRfi is done reading its raw input buffer; overlap disk
            // reads and GPU decode of the next gulp with FDMT and clustering.
            if (m_raw_prefetch && !m_eof) {
                m_raw_prefetch->prefetch_next(m_device_buffer->stream());
            }
        } else
#endif
        {
            // Only real samples contribute to robust window statistics.
            // The normalized buffer has the full stride and a zero tail.
            waterfall = m_rfi.execute_normalized(
                {gulp.data, m_block * m_stride}, nread);
            report = m_rfi.report();
            mask   = m_rfi.channel_mask();
            if (codes)
                quantise_waterfall(waterfall, m_codes);
        }
        m_profile.rfi_reserved_bytes =
            std::max(m_profile.rfi_reserved_bytes, m_rfi.memory_usage());
#ifdef FROST_ENABLE_GPU
        if (m_device_rfi) {
            const SizeType dev_rfi_bytes =
                m_device_rfi->memory_usage() + m_raw_decode_bytes;
            m_profile.device_rfi_reserved_bytes =
                std::max(m_profile.device_rfi_reserved_bytes, dev_rfi_bytes);
        }
#endif
        log_rfi_report(report);
        // Replaced time samples carry data from elsewhere in every channel,
        // so a pulse crossing them loses that part of its signal.
        if (!m_rfi_flag_warned && nread > 0 &&
            report.samps_flagged * 20 > nread) {
            spdlog::warn("RFI excision replaced {:.1f}% of the time samples "
                         "of a gulp ({} broad-band); pulses crossing them "
                         "lose that signal. Check --rfi-broad-boxcar-max "
                         "and --rfi-tol",
                         100.0 * static_cast<double>(report.samps_flagged) /
                             static_cast<double>(nread),
                         report.samps_broad);
            m_rfi_flag_warned = true;
        }
        m_profile.rfi_s += seconds_since(t);
        m_profile.rfi_bandpass_s += report.t_bandpass;
        m_profile.rfi_moments_s += report.t_moments;
        m_profile.rfi_scan_s += report.t_scan;
        m_profile.rfi_flags_s += report.t_flags;
        m_profile.rfi_apply_s += report.t_apply;
        t = Clock::now();
        // dmt leaves killed channels out of every row's noise model, so the
        // calibrated input needs no global sqrt(nchans / good) rescaling.
        const auto kill_mask =
            fdmt_kill_mask(mask, m_static_mask, m_df < 0.0, m_fdmt_mask);
        m_active_fdmt_mask.assign(mask.begin(), mask.end());
        if (m_df < 0.0) {
            std::ranges::reverse(m_active_fdmt_mask);
        }
        dmt::CandidateResultView result;
#ifdef FROST_ENABLE_GPU
        if (m_device_buffer) {
            if (codes)
                (void)m_engine.execute(device_codes, kill_mask,
                                       m_device_buffer->stream());
            else
                (void)m_engine.execute(device_waterfall, kill_mask,
                                       m_device_buffer->stream());
            result = m_engine.copy_result(m_device_buffer->stream());
        } else
#endif
            if (codes)
            result =
                m_engine.execute(std::span<const uint8_t>(m_codes), kill_mask);
        else
            result = m_engine.execute(waterfall, kill_mask);
        m_profile.dedisp_s += seconds_since(t);
        const SizeType previous = m_profile.samples_read - nread;
        m_profile.samples_searched +=
            m_profile.samples_read > m_max_delay
                ? m_profile.samples_read - std::max(previous, m_max_delay)
                : 0;
        publish(result, nread);
        if (m_eof)
            flush();
        return nread;
    }

    config::PipelineConfig m_cfg;
    psrio::BlockSource& m_source;
    SizeType m_nchans, m_stride, m_block;
    double m_dt, m_df;
    DataType m_dtype;
    dmt::Exec m_exec;
    prepare::rfi::RFICleaner m_rfi;
    // Static zaps in input order: the engine's constructor mask. Per-gulp
    // masks equal to it are passed as empty spans.
    std::vector<uint8_t> m_static_mask, m_fdmt_mask, m_gulp_mask,
        m_active_fdmt_mask;
    // Host 8-bit codes of the waterfall (--waterfall-nbits 8 on the CPU).
    std::vector<uint8_t> m_codes;
    dmt::algorithms::FDMTBoxcar m_engine;
    search::CandidatePostprocessPlan m_postprocess;
#ifdef FROST_ENABLE_GPU
    std::optional<device::WaterfallBuffer> m_device_buffer;
    std::optional<device::DeviceRfi> m_device_rfi;
#endif
    std::optional<output::CandWriter> m_writer;
    std::optional<output::FileLedger> m_file_ledger;
    RunProfile m_profile;
    SizeType m_max_delay = 0, m_last_nread = 0;
    bool m_eof = false, m_flushed = false, m_overflow_warned = false,
         m_rfi_flag_warned = false;
    std::optional<GulpPrefetch> m_prefetch;
#ifdef FROST_ENABLE_GPU
    // Destroyed before m_device_rfi so the reader thread finishes and
    // synchronises its decode stream before DeviceRfi frees its input buffer.
    std::optional<RawPsrfitsPrefetch> m_raw_prefetch;
    SizeType m_raw_decode_bytes = 0;
#endif
};

Pipeline::Pipeline(const config::PipelineConfig& cfg,
                   psrio::BlockSource& source)
    : m_impl(std::make_unique<Impl>(cfg, source)) {}

Pipeline::~Pipeline()                              = default;
Pipeline::Pipeline(Pipeline&&) noexcept            = default;
Pipeline& Pipeline::operator=(Pipeline&&) noexcept = default;

SizeType Pipeline::execute() { return m_impl->execute(); }
SizeType Pipeline::nsamps_processed() const {
    return m_impl->nsamps_processed();
}
const RunProfile& Pipeline::profile() const { return m_impl->profile(); }

} // namespace frost::pipeline
