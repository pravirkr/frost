#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <frost/prepare/rfi.hpp>

using frost::SizeType;
using frost::prepare::rfi::BlockLayout;
using frost::prepare::rfi::RFICleaner;
using frost::prepare::rfi::RfiConfig;
using frost::prepare::rfi::ZeroDMMode;

namespace {

constexpr SizeType kNChans = 256;
constexpr SizeType kNSamps = 8192;

// Channel position in [-1, 1], low frequency first (df > 0 here).
double position(SizeType c) {
    return (2.0 * (static_cast<double>(c) + 0.5) / kNChans) - 1.0;
}

// Time-major float32 samples: unit noise, optionally a broadband
// fluctuation whose spectral shape changes with time (a linear and a
// quadratic term with independent slow amplitudes), optionally a dispersed
// flat-spectrum pulse (8 samples, sweeping 3 samples per channel).
std::vector<float> make_block(bool common_mode, bool pulse) {
    std::mt19937 rng(11);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    std::vector<float> data(kNSamps * kNChans);
    double g1 = 0.0, g2 = 0.0;
    for (SizeType t = 0; t < kNSamps; ++t) {
        g1 = 0.99 * g1 + 0.05 * noise(rng);
        g2 = 0.99 * g2 + 0.05 * noise(rng);
        for (SizeType c = 0; c < kNChans; ++c) {
            const double x = position(c);
            double v       = noise(rng);
            if (common_mode) {
                v += g1 * x + g2 * (1.5 * x * x - 0.5);
            }
            const SizeType t0 = 2000 + 3 * (kNChans - 1 - c);
            if (pulse && t >= t0 && t < t0 + 8) {
                v += 1.0;
            }
            data[(t * kNChans) + c] = static_cast<float>(v);
        }
    }
    return data;
}

std::vector<float> clean(const std::vector<float>& in, ZeroDMMode mode) {
    BlockLayout layout;
    layout.nchans     = kNChans;
    layout.max_nsamps = kNSamps;
    layout.dtype      = frost::DataType::kFloat32;
    layout.tsamp      = 1.0e-3;
    layout.f0         = 1400.0;
    layout.df         = 1.0;
    RfiConfig cfg;
    cfg.narrow.enabled = false;
    cfg.broad.enabled  = false;
    cfg.zero_dm        = mode;
    RFICleaner cleaner(cfg, layout, 1.0F);
    std::vector<uint8_t> bytes(in.size() * sizeof(float));
    std::memcpy(bytes.data(), in.data(), bytes.size());
    const auto out = cleaner.execute_normalized(bytes);
    return {out.begin(), out.end()};
}

// Projection of each spectrum ([channel][time] output) onto a shape.
std::vector<double> project(const std::vector<float>& out, int degree) {
    std::vector<double> series(kNSamps, 0.0);
    double norm = 0.0;
    for (SizeType c = 0; c < kNChans; ++c) {
        const double x = position(c);
        const double u = degree == 1 ? x : (1.5 * x * x) - 0.5;
        norm += u * u;
        for (SizeType t = 0; t < kNSamps; ++t) {
            series[t] += u * out[(c * kNSamps) + t];
        }
    }
    for (auto& v : series) {
        v /= std::sqrt(norm);
    }
    return series;
}

double rms(const std::vector<double>& v) {
    double s = 0.0;
    for (const double x : v) {
        s += x * x;
    }
    return std::sqrt(s / static_cast<double>(v.size()));
}

// Sum of the output along the pulse's track.
double pulse_sum(const std::vector<float>& out) {
    double s = 0.0;
    for (SizeType c = 0; c < kNChans; ++c) {
        const SizeType t0 = 2000 + 3 * (kNChans - 1 - c);
        for (SizeType t = t0; t < t0 + 8; ++t) {
            s += out[(c * kNSamps) + t];
        }
    }
    return s;
}

} // namespace

TEST_CASE("poly zero-DM removes broadband fluctuations of changing shape",
          "[rfi][zero_dm]") {
    const auto in = make_block(true, false);
    // Pure noise projects to about 1 per sample; the fluctuations add
    // at least twice that.
    for (const int degree : {1, 2}) {
        INFO("shape degree " << degree);
        CHECK(rms(project(clean(in, ZeroDMMode::kOff), degree)) > 2.0);
        // zdot's one fitted shape cannot follow two independent shapes.
        CHECK(rms(project(clean(in, ZeroDMMode::kZdot), degree)) > 1.5);
        // The polynomial fit removes them (and that much white noise).
        CHECK(rms(project(clean(in, ZeroDMMode::kPoly), degree)) < 0.05);
    }
}

TEST_CASE("poly zero-DM keeps most of a dispersed pulse", "[rfi][zero_dm]") {
    const auto in   = make_block(false, true);
    const auto kept = pulse_sum(clean(in, ZeroDMMode::kPoly));
    const auto full = pulse_sum(clean(in, ZeroDMMode::kOff));
    REQUIRE(full > 1000.0);
    CHECK(kept > 0.9 * full);
}

TEST_CASE("poly zero-DM is rejected by an in-place clean", "[rfi][zero_dm]") {
    BlockLayout layout;
    layout.nchans     = kNChans;
    layout.max_nsamps = 64;
    layout.dtype      = frost::DataType::kUInt8;
    layout.tsamp      = 1.0e-3;
    layout.f0         = 1400.0;
    layout.df         = 1.0;
    RfiConfig cfg;
    cfg.zero_dm = ZeroDMMode::kPoly;
    RFICleaner cleaner(cfg, layout, 1.0F);
    std::vector<float> block(64 * kNChans, 100.0F);
    CHECK_THROWS_AS(cleaner.execute(block), std::invalid_argument);
    cfg.zero_dm_degree = 65;
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
}
