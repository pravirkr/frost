#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

#include <omp.h>

#include <frost/common/policies.hpp>

namespace frost::pipeline {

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
    ~DoubleBufferPrefetch() { shutdown(); }

    Ready next() {
        if (!m_async) {
            const auto start     = Clock::now();
            const SizeType nread = m_read(0);
            {
                std::lock_guard<std::mutex> lock(m_mu);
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
            std::lock_guard<std::mutex> lock(m_mu);
            m_stop = true;
            m_cv.notify_all();
        }
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

    [[nodiscard]] double read_seconds() const {
        std::lock_guard<std::mutex> lock(m_mu);
        return m_read_s;
    }

private:
    using Clock = std::chrono::steady_clock;

    static double seconds_since(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }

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
                std::lock_guard<std::mutex> lock(m_mu);
                if (eptr) {
                    m_eptr = eptr;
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

} // namespace frost::pipeline
