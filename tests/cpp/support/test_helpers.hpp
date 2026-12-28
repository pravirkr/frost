#pragma once

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <dmt/common/backend.hpp>
#include <omp.h>
#include <psrio/common/types.hpp>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <frost/common/policies.hpp>

namespace frost::test {

// Captures warnings through spdlog's default logger while in scope.
class LogCapture {
public:
    LogCapture() {
        auto logger = std::make_shared<spdlog::logger>(
            "capture",
            std::make_shared<spdlog::sinks::ostream_sink_mt>(m_stream));
        logger->set_level(spdlog::level::warn);
        logger->set_pattern("%v");
        spdlog::set_default_logger(std::move(logger));
    }
    ~LogCapture() {
        spdlog::set_default_logger(m_previous);
        spdlog::drop("capture");
    }
    LogCapture(const LogCapture&)            = delete;
    LogCapture& operator=(const LogCapture&) = delete;

    std::string text() const { return m_stream.str(); }
    void clear() { m_stream.str(""); }

private:
    std::shared_ptr<spdlog::logger> m_previous = spdlog::default_logger();
    std::ostringstream m_stream;
};

// Restores the OpenMP thread count on scope exit.
struct RestoreThreads {
    int count = omp_get_max_threads();
    ~RestoreThreads() { omp_set_num_threads(count); }
};

// The GPU backend of this build; skips the test when there is none.
inline dmt::Backend require_gpu_backend() {
    for (const auto backend : dmt::available_backends()) {
        if (backend != dmt::Backend::kCPU)
            return backend;
    }
    SKIP("no CUDA or HIP backend in this build");
    return dmt::Backend::kCPU;
}

// The psrio sample type that `frost::to_data_type` maps onto `dtype`.
inline psrio::SampleType sample_type(DataType dtype) {
    for (const auto type :
         {psrio::SampleType::kUInt1, psrio::SampleType::kUInt2,
          psrio::SampleType::kUInt4, psrio::SampleType::kUInt8,
          psrio::SampleType::kUInt16, psrio::SampleType::kUInt32,
          psrio::SampleType::kFloat32}) {
        if (to_data_type(type) == dtype) {
            return type;
        }
    }
    throw std::invalid_argument("no psrio sample type for this dtype");
}

} // namespace frost::test
