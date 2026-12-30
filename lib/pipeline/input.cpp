#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <omp.h>
#include <psrio/formats/fbh5.hpp>
#include <psrio/formats/guppi/reader.hpp>
#include <psrio/formats/psrfits.hpp>
#include <psrio/open.hpp>
#ifdef FROST_ENABLE_PSRDADA
#include <psrio/formats/psrdada.hpp>
#endif
#include <spdlog/spdlog.h>

#include <frost/pipeline/input.hpp>

#include "lib/internal/hdf5_lock.hpp"
#include "lib/internal/prefetch.hpp"
#include "lib/internal/psrfits_raw.hpp"

namespace frost::pipeline {

void require_searchable(const psrio::BlockSource& source) {
    if (source.nifs() != 1) {
        throw std::invalid_argument(fmt::format(
            "frost: search reads one IF; this input has {}", source.nifs()));
    }
    if (source.nchans() == 0 || source.bytes_per_sample() == 0) {
        throw std::invalid_argument("frost: input has no frequency channels");
    }
    if (source.fswap_enabled()) {
        throw std::invalid_argument(
            "frost: read the input in its stored channel order (fswap is on)");
    }
    (void)to_data_type(source.sample_type());
}

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Two-slot synchronous or background-thread reader. `read_fn(slot)` fills slot
// 0 or 1 and returns the number of samples read; when `async` is true and a
// full chunk of `chunk_size` samples is read, the other slot is prefetched in
// the background.
class DoubleBufferPrefetch {
public:
    using ReadFn = std::function<SizeType(std::size_t)>;

    struct Ready {
        std::size_t slot = 0;
        SizeType nread   = 0;
    };

    DoubleBufferPrefetch(SizeType chunk_size,
                         bool async,
                         ReadFn read_fn,
                         int omp_threads = 0)
        : m_chunk(chunk_size),
          m_async(async),
          m_omp_threads(omp_threads),
          m_read(std::move(read_fn)) {}

    DoubleBufferPrefetch(const DoubleBufferPrefetch&)            = delete;
    DoubleBufferPrefetch& operator=(const DoubleBufferPrefetch&) = delete;
    DoubleBufferPrefetch(DoubleBufferPrefetch&&)                 = delete;
    DoubleBufferPrefetch& operator=(DoubleBufferPrefetch&&)      = delete;
    ~DoubleBufferPrefetch() { shutdown(); }

    Ready next() {
        if (!m_async) {
            const auto start     = Clock::now();
            const SizeType nread = m_read(0);
            {
                std::scoped_lock const lock(m_mu);
                m_read_s += seconds_since(start);
            }
            return {0, nread};
        }
        ensure_thread();
        if (!m_have_current) {
            request(0);
            m_current      = 0;
            m_have_current = true;
        }
        wait_ready(m_current);
        rethrow();
        const int done       = m_current;
        const SizeType nread = m_nread[static_cast<std::size_t>(done)];
        if (nread == m_chunk) {
            const int other = 1 - done;
            request(other);
            m_current = other;
        }
        return {static_cast<std::size_t>(done), nread};
    }

    void shutdown() {
        {
            std::scoped_lock const lock(m_mu);
            m_stop = true;
            m_cv.notify_all();
        }
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

    [[nodiscard]] double read_seconds() const {
        std::scoped_lock const lock(m_mu);
        return m_read_s;
    }

private:
    void ensure_thread() {
        if (!m_thread.joinable()) {
            m_thread = std::thread([this] { run(); });
        }
    }

    void request(int slot) {
        std::scoped_lock const lock(m_mu);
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
            std::scoped_lock const lock(m_mu);
            eptr = m_eptr;
        }
        if (eptr) {
            std::rethrow_exception(eptr);
        }
    }

    void run() {
        if (m_omp_threads > 0) {
            omp_set_num_threads(m_omp_threads);
        }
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
                nread            = m_read(static_cast<std::size_t>(slot));
                seconds          = seconds_since(start);
            } catch (...) {
                eptr = std::current_exception();
            }
            {
                std::scoped_lock const lock(m_mu);
                if (eptr) {
                    m_eptr = std::move(eptr);
                    m_cv.notify_all();
                    return;
                }
                m_nread[static_cast<std::size_t>(slot)] = nread;
                m_read_s += seconds;
                m_ready[static_cast<std::size_t>(slot)] = true;
                m_cv.notify_all();
            }
        }
    }

    SizeType m_chunk;
    bool m_async;
    int m_omp_threads;
    ReadFn m_read;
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

// A search-mode file whose NSTOT ends rows before its last sub-integration
// (some backends write the planned or first-block count): psrio reads only
// NSTOT samples, so the rest would go unsearched without a word.
void warn_short_nstot(const psrio::formats::psrfits::SearchStream& stream) {
    for (std::size_t i = 0; i < stream.nfiles(); ++i) {
        const auto& file = stream.file(i);
        const auto rows  = file.nrows();
        const auto nsblk = file.subint_samples();
        if (rows < 2 || file.nsamples() >= (rows - 1) * nsblk) {
            continue;
        }
        spdlog::warn("{}: NSTOT is {} samples but the file holds {} "
                     "sub-integrations of {} ({} samples); only the first "
                     "{} ({:.1f} s) are read and searched. Fix NSTOT in the "
                     "file to search the rest",
                     file.path().string(), file.nsamples(), rows, nsblk,
                     rows * nsblk, file.nsamples(),
                     static_cast<double>(file.nsamples()) * file.tsamp());
    }
}

// What CohFDMT reads: complex, dual-polarisation voltages of one antenna in
// integer codes.
void require_coherent_searchable(const psrio::BasebandSource& source) {
    if (source.nants() != 1 || source.npol() != 2 || source.ndim() != 2) {
        throw std::invalid_argument(fmt::format(
            "frost baseband: needs complex dual-polarisation voltages from "
            "one antenna; this input has {} antenna(s), {} polarisation(s), "
            "{} component(s)",
            source.nants(), source.npol(), source.ndim()));
    }
    const int nbit = source.nbit();
    if (nbit != 2 && nbit != 4 && nbit != 8) {
        throw std::invalid_argument(fmt::format(
            "frost baseband: needs 2, 4 or 8-bit samples; this input has {}",
            nbit));
    }
    if (source.nchan() == 0 || !(source.tsamp() > 0.0) ||
        source.foff() == 0.0) {
        throw std::invalid_argument(
            "frost baseband: input has no subbands, sampling time or "
            "subband width");
    }
}

} // namespace

psrio::BasebandSource
open_baseband_input(const config::InputConfig& input,
                    const config::BasebandConfig& baseband) {
    if (input.files.empty()) {
        throw std::invalid_argument("frost baseband: pass input files");
    }
    std::vector<std::filesystem::path> paths(input.files.begin(),
                                             input.files.end());
    psrio::BasebandOpenOptions options;
    if (baseband.freq_range) {
        options.freq_range_mhz =
            std::pair{baseband.freq_range->lo, baseband.freq_range->hi};
    }
    auto set = psrio::formats::guppi::GuppiSet::open(paths, options);
    // A GuppiSet is a BasebandSource; move it as one rather than wrapping it.
    psrio::BasebandSource source(static_cast<psrio::BasebandSource&&>(set));
    require_coherent_searchable(source);
    return source;
}

namespace {
psrio::BlockSource open_reader(const config::InputConfig& input) {
    const bool have_file = !input.files.empty();
    const bool have_dada = !input.dada_key.empty();
    if (have_file == have_dada) {
        throw std::invalid_argument(
            "frost: pass input files or a PSRDADA key, not both or neither");
    }

    if (have_dada) {
        const auto key = config::parse_dada_key(input.dada_key);
#ifdef FROST_ENABLE_PSRDADA
        return psrio::BlockSource(psrio::formats::psrdada::RingReader(key));
#else
        (void)key;
        throw std::runtime_error(
            "frost: built without PSRDADA support (FROST_WITH_PSRDADA=OFF)");
#endif
    }

    const std::vector<std::filesystem::path> paths(input.files.begin(),
                                                   input.files.end());
    const auto is_hdf5 = [&] {
        const std::scoped_lock lock(internal::hdf5_mutex());
        return psrio::formats::fbh5::is_hdf5_filterbank(paths.front());
    }();
    if (is_hdf5) {
        if (paths.size() != 1) {
            throw std::invalid_argument(
                "frost: an HDF5 filterbank is searched on its own, not "
                "joined with other files");
        }
        const std::scoped_lock lock(internal::hdf5_mutex());
        return psrio::BlockSource(
            psrio::formats::fbh5::FilterbankFile(paths.front(), input.beam));
    }

    if (psrio::formats::psrfits::is_search_path(paths.front())) {
        // Calibrated, weighted float32 Stokes I (the reader's default
        // decoding). On CUDA/HIP, Pipeline streams raw 1-, 2-, 4-, 8-, or
        // 16-bit stored samples directly to the GPU via read_raw() and decodes
        // on device.
        psrio::formats::psrfits::SearchStream stream(paths);
        warn_short_nstot(stream);
        return psrio::BlockSource(std::move(stream));
    }

    // One sigproc file, or contiguous ones joined in start-time order.
    return psrio::open_block_source(paths);
}
} // namespace

psrio::BlockSource open_input(const config::InputConfig& input) {
    auto source = open_reader(input);
    require_searchable(source);
    return source;
}

double start_mjd(const psrio::BlockSource& source) {
    constexpr double kUnixEpochMjd = 40587.0;
    constexpr double kDaySeconds   = 86400.0;
    const double header            = source.tstart();
    if (header > 0.0 || source.utc_start() <= 0) {
        return header;
    }
    return kUnixEpochMjd +
           (static_cast<double>(source.utc_start()) / kDaySeconds);
}

psrio::formats::sigproc::FilterbankHeader
observation_header(const psrio::BlockSource& source) {
    auto out = psrio::sigproc_header_of(source);
    if (const auto* file =
            source.target<psrio::formats::fbh5::FilterbankFile>()) {
        const auto& h     = file->header();
        out.machine_id    = h.machine_id;
        out.telescope_id  = h.telescope_id;
        out.az_start      = h.az_start;
        out.za_start      = h.za_start;
        out.barycentric   = h.barycentric;
        out.pulsarcentric = h.pulsarcentric;
        out.ibeam         = h.ibeam;
        out.nbeams        = static_cast<std::int32_t>(h.nbeams);
    }
    out.tstart = start_mjd(source);
    return out;
}

bool detail::is_hdf5_source(const psrio::BlockSource& source) noexcept {
    return source.target<psrio::formats::fbh5::FilterbankFile>() != nullptr;
}

namespace {
// The start samples a reader visits: every block in turn, or the listed ones.
class GulpSchedule {
public:
    explicit GulpSchedule(std::vector<SizeType> starts)
        : m_starts(std::move(starts)) {}

    // Moves `source` to the next block; false when the list is finished.
    bool advance(psrio::BlockSource& source) {
        if (m_starts.empty()) {
            return true;
        }
        if (m_next == m_starts.size()) {
            return false;
        }
        const auto start = m_starts[m_next++];
        if (source.tell() != start) {
            source.seek(start);
        }
        return true;
    }

private:
    std::vector<SizeType> m_starts;
    std::size_t m_next = 0;
};
} // namespace

class GulpPrefetch::Impl {
public:
    Impl(psrio::BlockSource& source,
         SizeType block,
         SizeType stride,
         bool async,
         int threads,
         std::vector<SizeType> starts)
        : m_source(&source),
          m_block(block),
          m_stride(stride),
          m_piece(detail::host_read_samples(source, block)),
          m_schedule(std::move(starts)),
          m_hdf5(detail::is_hdf5_source(source)),
          m_bufs{std::vector<uint8_t>(block * stride),
                 std::vector<uint8_t>(async ? block * stride : 0)},
          m_driver(
              block,
              async,
              [this](std::size_t slot) { return read(slot); },
              std::max(threads, 1)) {}

    Gulp next() {
        const auto ready = m_driver.next();
        return {m_bufs[ready.slot].data(), ready.nread};
    }

    [[nodiscard]] double read_seconds() const {
        return m_driver.read_seconds();
    }

private:
    SizeType read(std::size_t slot) {
        // Another beam's reader or the cutout writer may be in libhdf5.
        std::unique_lock<std::recursive_mutex> lock(internal::hdf5_mutex(),
                                                    std::defer_lock);
        if (m_hdf5) {
            lock.lock();
        }
        if (!m_schedule.advance(*m_source)) {
            return 0;
        }
        const auto out = std::as_writable_bytes(std::span(m_bufs[slot]));
        SizeType done  = 0;
        while (done < m_block) {
            const SizeType want = std::min(m_piece, m_block - done);
            const auto got      = static_cast<SizeType>(m_source->read_block(
                want, out.subspan(done * m_stride, want * m_stride)));
            done += got;
            if (got < want) {
                break; // the end of the data
            }
        }
        return done;
    }

    psrio::BlockSource* m_source = nullptr;
    SizeType m_block             = 0;
    SizeType m_stride            = 0;
    SizeType m_piece             = 0; // samples per read_block()
    GulpSchedule m_schedule;
    bool m_hdf5 = false;
    std::array<std::vector<uint8_t>, 2> m_bufs;
    // Destroyed first so the reader thread joins before m_bufs is freed.
    DoubleBufferPrefetch m_driver;
};

GulpPrefetch::GulpPrefetch(psrio::BlockSource& source,
                           SizeType block,
                           SizeType stride,
                           bool async,
                           int threads,
                           std::vector<SizeType> starts)
    : m_impl(std::make_unique<Impl>(
          source, block, stride, async, threads, std::move(starts))) {}

GulpPrefetch::~GulpPrefetch()                                  = default;
GulpPrefetch::GulpPrefetch(GulpPrefetch&&) noexcept            = default;
GulpPrefetch& GulpPrefetch::operator=(GulpPrefetch&&) noexcept = default;
GulpPrefetch::Gulp GulpPrefetch::next() { return m_impl->next(); }
double GulpPrefetch::read_seconds() const { return m_impl->read_seconds(); }

class BasebandPrefetch::Impl {
public:
    Impl(psrio::BasebandSource& source,
         std::span<const std::uint64_t> groups,
         SizeType chunk,
         SizeType slot_bytes,
         bool async)
        : m_source(&source),
          m_chunk(chunk),
          m_driver(chunk, async, [this](std::size_t slot) {
              return m_source->read_groups(m_chunk, kRecorded, m_spans[slot]);
          }) {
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

    Chunk next() {
        const auto ready = m_driver.next();
        return {m_bufs[ready.slot], ready.nread};
    }

    void shutdown() { m_driver.shutdown(); }
    [[nodiscard]] double read_seconds() const {
        return m_driver.read_seconds();
    }
    [[nodiscard]] SizeType bytes() const noexcept { return m_total_bytes; }

private:
    psrio::BasebandSource* m_source;
    SizeType m_chunk;
    SizeType m_total_bytes = 0;
    std::array<std::vector<std::vector<std::byte>>, 2> m_bufs;
    std::array<std::vector<std::span<std::byte>>, 2> m_spans;
    // Destroyed first so the reader thread joins before m_bufs/m_spans are
    // freed.
    DoubleBufferPrefetch m_driver;
};

BasebandPrefetch::BasebandPrefetch(psrio::BasebandSource& source,
                                   std::span<const std::uint64_t> groups,
                                   SizeType chunk,
                                   SizeType slot_bytes,
                                   bool async)
    : m_impl(std::make_unique<Impl>(source, groups, chunk, slot_bytes, async)) {
}

BasebandPrefetch::~BasebandPrefetch()                           = default;
BasebandPrefetch::BasebandPrefetch(BasebandPrefetch&&) noexcept = default;
BasebandPrefetch&
BasebandPrefetch::operator=(BasebandPrefetch&&) noexcept = default;
BasebandPrefetch::Chunk BasebandPrefetch::next() { return m_impl->next(); }
void BasebandPrefetch::shutdown() { m_impl->shutdown(); }
double BasebandPrefetch::read_seconds() const { return m_impl->read_seconds(); }
SizeType BasebandPrefetch::bytes() const noexcept { return m_impl->bytes(); }

#ifdef FROST_ENABLE_GPU
class RawPsrfitsPrefetch::Impl {
public:
    Impl(psrio::BlockSource& source,
         dmt::Backend backend,
         int device_id,
         const psrio::formats::psrfits::RawLayout& layout,
         SizeType block,
         dmt::DeviceSpan<float> dest,
         bool async,
         std::vector<SizeType> starts)
        : m_source(&source),
          m_block(block),
          m_schedule(std::move(starts)),
          m_chunk_samples(detail::psrfits_raw_chunk_samples(layout, block)),
          m_dest(dest),
          m_async(async),
          m_decoder(backend, device_id, layout, m_chunk_samples, async) {}

    ~Impl() { shutdown(); }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;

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
            const std::scoped_lock lock(m_mu);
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
        const std::scoped_lock lock(m_mu);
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
            const std::scoped_lock lock(m_mu);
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
        const std::scoped_lock lock(m_mu);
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
            const std::scoped_lock lock(m_mu);
            eptr = m_eptr;
        }
        if (eptr) {
            std::rethrow_exception(eptr);
        }
    }

    SizeType
    decode_block(std::span<psrio::formats::psrfits::RawCalibration> cals,
                 dmt::Stream stream,
                 double& read_s) {
        SizeType total = 0;
        if (!m_schedule.advance(*m_source)) {
            return total;
        }
        int slot         = 0;
        const int nslots = static_cast<int>(cals.size());
        while (total < m_block) {
            const SizeType want = std::min(m_chunk_samples, m_block - total);
            m_decoder.wait_slot(slot);
            const auto t0      = Clock::now();
            const auto slot_i  = static_cast<std::size_t>(slot);
            const SizeType got = detail::read_psrfits_raw(
                *m_source, want, m_decoder.pinned_host(slot), cals[slot_i]);
            read_s += seconds_since(t0);
            if (got == 0) {
                break;
            }
            m_decoder.decode_chunk(slot, got, cals[slot_i], m_dest, total,
                                   stream);
            total += got;
            slot = (slot + 1) % nslots;
            if (got < want) {
                break;
            }
        }
        return total;
    }

    SizeType read_sync(dmt::Stream compute_stream) {
        double read_s = 0.0;
        const SizeType total =
            decode_block(std::span(&m_sync_cal, 1), compute_stream, read_s);
        {
            const std::scoped_lock lock(m_mu);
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
            const std::scoped_lock lock(m_mu);
            m_eptr = std::current_exception();
            m_cv.notify_all();
            return;
        }
        std::array<psrio::formats::psrfits::RawCalibration, 2> cals;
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
                total = decode_block(std::span(cals), {}, read_s);
                if (total > 0) {
                    m_decoder.record_decode_done();
                }
            } catch (...) {
                eptr = std::current_exception();
            }
            {
                const std::scoped_lock lock(m_mu);
                if (eptr) {
                    m_eptr = std::move(eptr);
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
    GulpSchedule m_schedule;
    SizeType m_chunk_samples = 0;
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

RawPsrfitsPrefetch::RawPsrfitsPrefetch(
    psrio::BlockSource& source,
    dmt::Backend backend,
    int device_id,
    const psrio::formats::psrfits::RawLayout& layout,
    SizeType block,
    dmt::DeviceSpan<float> dest,
    bool async,
    std::vector<SizeType> starts)
    : m_impl(std::make_unique<Impl>(source,
                                    backend,
                                    device_id,
                                    layout,
                                    block,
                                    dest,
                                    async,
                                    std::move(starts))) {}

RawPsrfitsPrefetch::~RawPsrfitsPrefetch()                             = default;
RawPsrfitsPrefetch::RawPsrfitsPrefetch(RawPsrfitsPrefetch&&) noexcept = default;
RawPsrfitsPrefetch&
RawPsrfitsPrefetch::operator=(RawPsrfitsPrefetch&&) noexcept = default;
SizeType RawPsrfitsPrefetch::take(dmt::Stream compute_stream) {
    return m_impl->take(compute_stream);
}
void RawPsrfitsPrefetch::prefetch_next(dmt::Stream compute_stream) {
    m_impl->prefetch_next(compute_stream);
}
double RawPsrfitsPrefetch::read_seconds() const {
    return m_impl->read_seconds();
}
SizeType RawPsrfitsPrefetch::device_bytes() const noexcept {
    return m_impl->device_bytes();
}
SizeType RawPsrfitsPrefetch::host_pinned_bytes() const noexcept {
    return m_impl->host_pinned_bytes();
}
#endif

} // namespace frost::pipeline
