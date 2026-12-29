#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>

#include "lib/internal/cutout_internal.hpp"
#include "lib/internal/rfi_shared.hpp"

#include "support/cutouts.hpp"

using frost::SizeType;
using frost::config::CutoutConfig;
using frost::output::cutout::Axis;
using frost::output::cutout::Band;
using frost::output::cutout::bits_float;
using frost::output::cutout::dm_time_cpu;
using frost::output::cutout::exact_dm_time_cpu;
using frost::output::cutout::first_block;
using frost::output::cutout::float_bits;
using frost::output::cutout::float_from_half;
using frost::output::cutout::Gather;
using frost::output::cutout::gather_cpu;
using frost::output::cutout::GeometryPlanner;
using frost::output::cutout::half_from_float;
using frost::output::cutout::HostRing;
using frost::output::cutout::kLevels;
using frost::output::cutout::kNoData;
using frost::output::cutout::level_factor;
using frost::output::cutout::normalise_cpu;
using frost::output::cutout::PlaneOrder;
using frost::output::cutout::RingCapacity;
using frost::output::cutout::round_capacity;
using frost::output::cutout::significance_cpu;
using frost::output::cutout::SumCount;
using frost::output::cutout::time_factor;
using frost::test::cutout_candidate;
using frost::test::cutout_waterfall;
using frost::test::CutoutBand;
using frost::test::CutoutBurst;

namespace {

// One gulp's length and the channels (ascending) it masks.
struct Gulp {
    SizeType length;
    std::vector<SizeType> masked;
};

std::vector<uint8_t> mask_of(SizeType nchans, const Gulp& gulp) {
    std::vector<uint8_t> mask(nchans, 1);
    for (const auto c : gulp.masked) {
        mask[c] = 0;
    }
    return mask;
}

// Feeds `data` (rows of `nsamps`) to the ring in the gulps given, repeated.
void feed(HostRing& ring,
          const std::vector<float>& data,
          SizeType nsamps,
          const std::vector<Gulp>& gulps) {
    const auto nchans = ring.clock.nchans;
    SizeType start    = 0;
    for (std::size_t k = 0; start < nsamps; ++k) {
        const auto& gulp = gulps[k % gulps.size()];
        const auto n     = std::min(gulp.length, nsamps - start);
        std::vector<float> block(nchans * gulp.length, 0.0F);
        for (SizeType c = 0; c < nchans; ++c) {
            std::copy_n(data.begin() +
                            static_cast<std::ptrdiff_t>((c * nsamps) + start),
                        n,
                        block.begin() +
                            static_cast<std::ptrdiff_t>(c * gulp.length));
        }
        ring.push(static_cast<int64_t>(start), n, std::span<const float>(block),
                  gulp.length, mask_of(nchans, gulp));
        start += n;
    }
}

// Which samples of `chan` are not masked.
std::vector<bool>
good_samples(SizeType chan, SizeType nsamps, const std::vector<Gulp>& gulps) {
    std::vector<bool> good;
    good.reserve(nsamps);
    for (std::size_t k = 0; good.size() < nsamps; ++k) {
        const auto& gulp = gulps[k % gulps.size()];
        good.resize(std::min(nsamps, good.size() + gulp.length),
                    std::ranges::find(gulp.masked, chan) == gulp.masked.end());
    }
    return good;
}

// The sub-band sums of a gather, sample by sample from the input. With
// `exact`, each channel's window starts at the nearest sample instead of the
// nearest block.
struct Oracle {
    std::vector<double> sum;
    std::vector<uint64_t> count;
};
Oracle brute_force(const std::vector<float>& data,
                   SizeType nsamps,
                   const std::vector<Gulp>& gulps,
                   const Axis& axis,
                   const Band& band,
                   const Gather& g,
                   bool exact = false) {
    const auto ntime  = static_cast<SizeType>(g.ntime);
    const auto factor = level_factor(g.level) * g.residual;
    Oracle out{std::vector<double>(band.nsub() * ntime, 0.0),
               std::vector<uint64_t>(band.nsub() * ntime, 0)};
    for (SizeType s = 0; s < band.nsub(); ++s) {
        for (auto c = static_cast<SizeType>(band.sub_first[s]);
             std::cmp_less(c, band.sub_first[s + 1]); ++c) {
            const auto chan = band.chan_lo + c;
            const auto good = good_samples(chan, nsamps, gulps);
            const double at =
                g.start + (g.slope * (axis.inv_f2[chan] - g.inv_ref));
            const auto first =
                exact ? static_cast<int64_t>(std::llround(at))
                      : first_block(at, g.level) * level_factor(g.level);
            for (int64_t i = 0; i < static_cast<int64_t>(ntime) * factor; ++i) {
                const auto t = first + i;
                if (t < 0 || std::cmp_greater_equal(t, nsamps) ||
                    !good[static_cast<SizeType>(t)]) {
                    continue;
                }
                const auto cell =
                    (s * ntime) + static_cast<SizeType>(i / factor);
                out.sum[cell] +=
                    data[(chan * nsamps) + static_cast<SizeType>(t)];
                ++out.count[cell];
            }
        }
    }
    return out;
}

// S/N of a matched filter: the bins weighted by the noiseless pulse.
double matched_snr(const std::vector<float>& z,
                   const std::vector<double>& tmpl) {
    double dot  = 0.0;
    double norm = 0.0;
    for (std::size_t t = 0; t < z.size(); ++t) {
        if (z[t] != kNoData) {
            dot += static_cast<double>(z[t]) * tmpl[t];
        }
        norm += tmpl[t] * tmpl[t];
    }
    return dot / std::sqrt(norm);
}

RingCapacity roomy(SizeType nsamps) {
    RingCapacity capacity{};
    for (int level = 0; level < kLevels; ++level) {
        capacity[static_cast<std::size_t>(level)] =
            (nsamps / static_cast<SizeType>(level_factor(level))) + 1;
    }
    return round_capacity(capacity, nsamps);
}

} // namespace

TEST_CASE("binary16 conversion is exact, rounds to even and saturates",
          "[cutout][half]") {
    // Every finite half: its value from the definition of the format, and
    // back again.
    for (uint32_t h = 0; h < 0x10000U; ++h) {
        const auto exponent = static_cast<int>((h >> 10U) & 31U);
        if (exponent == 31) {
            continue;
        }
        const auto mantissa = static_cast<double>(h & 0x3FFU);
        const double value =
            (exponent == 0 ? std::ldexp(mantissa, -24)
                           : std::ldexp(1024.0 + mantissa, exponent - 25)) *
            ((h & 0x8000U) != 0U ? -1.0 : 1.0);
        const auto half = static_cast<uint16_t>(h);
        if (static_cast<double>(float_from_half(half)) != value ||
            half_from_float(static_cast<float>(value)) != half) {
            FAIL("half " << h);
        }
    }
    // Between two neighbours: the nearer, or the even one from the middle.
    for (uint32_t h = 0; h < 0x7BFFU; ++h) {
        const auto lo     = static_cast<uint16_t>(h);
        const auto hi     = static_cast<uint16_t>(h + 1);
        const float a     = float_from_half(lo);
        const float b     = float_from_half(hi);
        const float mid   = 0.5F * (a + b); // exact in float
        const auto even   = (h & 1U) != 0U ? hi : lo;
        const float below = bits_float(float_bits(mid) - 1U);
        const float above = bits_float(float_bits(mid) + 1U);
        if (half_from_float(mid) != even || half_from_float(below) != lo ||
            half_from_float(above) != hi ||
            half_from_float(-mid) != (even | 0x8000U)) {
            FAIL("between halves " << h << " and " << h + 1);
        }
    }
    // Around and above 1, where no bit of a subnormal result is left.
    CHECK(half_from_float(0.5F) == 0x3800U);
    CHECK(half_from_float(0.75F) == 0x3A00U);
    CHECK(half_from_float(bits_float(0x3F7FFFFFU)) == 0x3C00U);
    // No infinity and no NaN comes out, whatever goes in.
    CHECK(half_from_float(65519.0F) == 0x7BFFU);
    CHECK(half_from_float(65520.0F) == 0x7BFFU);
    CHECK(half_from_float(-1.0e30F) == 0xFBFFU);
    CHECK(half_from_float(bits_float(0x7F800000U)) == 0x7BFFU);
    CHECK(half_from_float(bits_float(0x7FC00000U)) == 0x7BFFU);
    CHECK(half_from_float(bits_float(1U)) == 0U);
}

TEST_CASE("cutout sums and counts match the input at every pyramid level",
          "[cutout][pyramid]") {
    // More channels than sub-bands.
    const CutoutBand setup{.nchans = 384, .fch1 = 1500.0, .foff = -1.0};
    const auto width = GENERATE(SizeType{1}, SizeType{16}, SizeType{62},
                                SizeType{256}, SizeType{4096});
    // Gulps that end inside blocks of every level, and masks that change.
    const std::vector<Gulp> gulps{
        {5000, {3, 4, 50}}, {4097, {}}, {3333, {50, 51, 52, 95}}, {1, {0}}};
    const SizeType nsamps = std::max<SizeType>(
        24000, static_cast<SizeType>(time_factor(width)) * 320);
    const auto data = cutout_waterfall(setup, nsamps, {});
    HostRing ring(setup.nchans, roomy(nsamps), false);
    feed(ring, data, nsamps, gulps);

    const CutoutConfig cfg;
    GeometryPlanner planner(
        cfg, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    const auto g = planner.plan(
        cutout_candidate(setup, {.centre = 0.4 * static_cast<double>(nsamps),
                                 .width  = width,
                                 .dm     = 30}));
    const auto& band = planner.band(g.band);
    REQUIRE(band.nsub() < setup.nchans);
    REQUIRE(ring.clock.holds(g));
    SumCount sub;
    SumCount rows;
    gather_cpu(ring, planner.axis(), band, g.dm_time, &sub, &rows,
               static_cast<SizeType>(g.rows.pad), cfg.ntime);
    const auto want =
        brute_force(data, nsamps, gulps, planner.axis(), band, g.dm_time);
    CHECK(sub.count == want.count);
    double worst = 0.0;
    for (std::size_t i = 0; i < want.sum.size(); ++i) {
        // In units of the cell's own noise: coarse sums are binary16.
        const double noise =
            std::sqrt(std::max(1.0, static_cast<double>(want.count[i])));
        worst = std::max(worst, std::abs(sub.sum[i] - want.sum[i]) / noise);
    }
    CHECK(worst < 2.0e-3);

    std::vector<float> z(cfg.nfreq * cfg.ntime);
    significance_cpu(rows, z);
    CHECK(std::ranges::all_of(z, [](float x) { return frost::is_finite(x); }));
}

TEST_CASE("cutouts keep a flat UWL burst's signal at every width",
          "[cutout][pyramid]") {
    // 704 to 4032 MHz: channels per 1/f^2 differ by a factor of 188, where an
    // unweighted mean of sub-bands loses half of the S/N.
    const CutoutBand setup{
        .nchans = 832, .fch1 = 4030.0, .foff = -4.0, .tsamp = 1.0e-3};
    const auto width = GENERATE(SizeType{1}, SizeType{16}, SizeType{62},
                                SizeType{256}, SizeType{4096});
    CutoutConfig cfg;
    GeometryPlanner planner(
        cfg, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    const auto factor = static_cast<SizeType>(time_factor(width));
    // Off the bins and blocks on purpose, but ending on a whole sample at
    // the band's lower edge, where the search measures it.
    CutoutBurst burst{.width = width, .dm = 40.0};
    burst.centre = (170.0 * static_cast<double>(factor)) + 1333.0 -
                   (0.5 * static_cast<double>(width - 1)) -
                   setup.delay(burst.dm, setup.edge(0));
    REQUIRE(burst.centre > static_cast<double>(width));
    const SizeType nsamps = (512 * factor) + 1500;
    const auto data       = cutout_waterfall(setup, nsamps, {burst}, 0.0F);
    const std::vector<Gulp> gulps{{nsamps, {}}};
    HostRing ring(setup.nchans, roomy(nsamps), false);
    feed(ring, data, nsamps, gulps);
    const auto g     = planner.plan(cutout_candidate(setup, burst));
    const auto& band = planner.band(g.band);
    SumCount sub;
    gather_cpu(ring, planner.axis(), band, g.dm_time, &sub, nullptr, 0, 0);
    std::vector<float> plane(cfg.ndm * cfg.ntime);
    dm_time_cpu(band, g.rows, sub, cfg.ntime, plane);
    const auto row =
        std::vector<float>(plane.begin() + std::ptrdiff_t{128} * 256,
                           plane.begin() + std::ptrdiff_t{129} * 256);

    // The same bins summed sample by sample, without blocks or sub-bands.
    const auto exact =
        brute_force(data, nsamps, gulps, planner.axis(), band, g.dm_time, true);
    std::vector<double> ideal(cfg.ntime, 0.0);
    double energy = 0.0;
    for (SizeType t = 0; t < cfg.ntime; ++t) {
        double u = 0.0;
        double n = 0.0;
        for (SizeType s = 0; s < band.nsub(); ++s) {
            const auto cell = (s * static_cast<SizeType>(g.dm_time.ntime)) +
                              static_cast<SizeType>(g.rows.pad) + t;
            u += exact.sum[cell];
            n += exact.count[cell];
        }
        ideal[t] = n > 0.0 ? u / std::sqrt(n) : 0.0;
        energy += ideal[t] * ideal[t];
    }
    const double kept = matched_snr(row, ideal) / std::sqrt(energy);
    INFO("width " << width << " keeps " << kept);
    CHECK(kept > 0.98);
    // A pulse wider than three bins fills the ones next to 128 as well.
    CHECK(row[128] > 0.98F * std::ranges::max(row));
    if (width == 1) {
        // One sample per bin: all of the burst's S/N is in one cell.
        CHECK(row[128] > 0.98 * std::sqrt(static_cast<double>(setup.nchans)));
    }
    CHECK(row[128] > 0.98F * std::ranges::max(plane));
}

TEST_CASE("the DM-time plane follows a burst to its true DM",
          "[cutout][pyramid]") {
    const CutoutBand setup{
        .nchans = 832, .fch1 = 4030.0, .foff = -4.0, .tsamp = 1.0e-3};
    const CutoutBurst truth{.centre = 2000.0, .width = 8, .dm = 50.0};
    const SizeType nsamps = 6000;
    const auto data       = cutout_waterfall(setup, nsamps, {truth}, 0.0F);
    HostRing ring(setup.nchans, roomy(nsamps), false);
    feed(ring, data, nsamps, {{nsamps, {}}});
    GeometryPlanner planner(
        {}, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    // Reported 40 rows too low, at the time the pulse has in mid-band.
    auto probe       = truth;
    const auto g0    = planner.plan(cutout_candidate(setup, truth));
    probe.dm         = truth.dm - (40.0 * g0.rows.step);
    const double mid = 1.0 / std::sqrt(g0.rows.inv_pivot);
    probe.centre += setup.delay(truth.dm, mid) - setup.delay(probe.dm, mid);
    const auto g     = planner.plan(cutout_candidate(setup, probe));
    const auto& band = planner.band(g.band);
    SumCount sub;
    gather_cpu(ring, planner.axis(), band, g.dm_time, &sub, nullptr, 0, 0);
    std::vector<float> plane(SizeType{256} * 256);
    dm_time_cpu(band, g.rows, sub, 256, plane);
    const auto peak = std::ranges::max_element(plane) - plane.begin();
    CHECK(std::abs((peak / 256) - 168) <= 1);
    CHECK(std::abs((peak % 256) - 128) <= 1);

    // The exact plane agrees, up to the sub-bands' rounding to whole bins.
    CutoutConfig cfg;
    cfg.dmt_exact = true;
    GeometryPlanner exact_planner(
        cfg, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    const auto e = exact_planner.plan(cutout_candidate(setup, probe));
    std::vector<float> exact(SizeType{256} * 256);
    exact_dm_time_cpu(ring, exact_planner.axis(), exact_planner.band(e.band),
                      e.dm_time, e.rows, exact);
    const auto exact_peak = std::ranges::max_element(exact) - exact.begin();
    CHECK(std::abs((exact_peak / 256) - 168) <= 1);
    CHECK(plane[static_cast<std::size_t>(peak)] >
          0.9F * exact[static_cast<std::size_t>(exact_peak)]);
}

TEST_CASE("a fetch plane is the burst dedispersed from DM 0 to twice its own",
          "[cutout][pyramid]") {
    // Every row against each channel shifted by the cold-plasma delay from the
    // top of the candidate's band, sample by sample. A burst of the whole band,
    // and one whose bow-tie is wider than its DM.
    const CutoutBand setup{
        .nchans = 832, .fch1 = 4030.0, .foff = -4.0, .tsamp = 1.0e-3};
    const auto truth =
        GENERATE(CutoutBurst{.centre = 6000.0, .width = 8, .dm = 50.0},
                 CutoutBurst{.centre  = 6000.0,
                             .width   = 16,
                             .dm      = 90.0,
                             .chan_lo = 468,
                             .chan_hi = 572},
                 CutoutBurst{.centre = 6000.0, .width = 8, .dm = 400.0});
    const SizeType nsamps = 24000;
    const auto data       = cutout_waterfall(setup, nsamps, {truth}, 0.0F);
    HostRing ring(setup.nchans, roomy(nsamps), false);
    feed(ring, data, nsamps, {{nsamps, {}}});
    CutoutConfig cfg;
    cfg.dmt_span  = frost::config::DmtSpan::kFetch;
    cfg.dmt_exact = GENERATE(false, true);
    GeometryPlanner planner(
        cfg, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    const auto g     = planner.plan(cutout_candidate(setup, truth));
    const auto& band = planner.band(g.band);
    INFO("DM " << truth.dm << ", " << band.nchan << " channels, bins of "
               << g.tfactor_dmt << ", exact " << cfg.dmt_exact);
    std::vector<float> plane(SizeType{256} * 256);
    if (g.dm_time_exact) {
        exact_dm_time_cpu(ring, planner.axis(), band, g.dm_time, g.rows, plane);
    } else {
        SumCount sub;
        gather_cpu(ring, planner.axis(), band, g.dm_time, &sub, nullptr, 0, 0);
        dm_time_cpu(band, g.rows, sub, 256, plane);
    }

    const auto last    = truth.chan_hi == 0 ? setup.nchans : truth.chan_hi;
    const double f_top = setup.edge(last);
    // The pulse's middle at the top of its band is in the middle of bin 128.
    const double middle = truth.centre + setup.delay(truth.dm, f_top) + 0.5;
    const auto bin      = static_cast<double>(g.tfactor_dmt);
    std::vector<float> want(plane.size());
    for (SizeType row = 0; row < 256; ++row) {
        const double dm = truth.dm * static_cast<double>(row) / 128.0;
        std::vector<double> sum(256, 0.0);
        std::vector<double> count(256, 0.0);
        for (SizeType c = truth.chan_lo; c < last; ++c) {
            const double f = 0.5 * (setup.edge(c) + setup.edge(c + 1));
            const auto first =
                std::llround(middle - (128.5 * bin) + setup.delay(dm, f) -
                             setup.delay(dm, f_top));
            for (SizeType i = 0; i < 256 * SizeType{g.tfactor_dmt}; ++i) {
                const auto t = first + static_cast<int64_t>(i);
                if (t >= 0 && std::cmp_less(t, nsamps)) {
                    sum[i / g.tfactor_dmt] +=
                        data[(c * nsamps) + static_cast<SizeType>(t)];
                    count[i / g.tfactor_dmt] += 1.0;
                }
            }
        }
        for (SizeType t = 0; t < 256; ++t) {
            want[(row * 256) + t] =
                count[t] > 0.0
                    ? static_cast<float>(sum[t] / std::sqrt(count[t]))
                    : kNoData;
        }
    }

    // The candidate is the brightest cell, on its own row and bin.
    const auto peak = std::ranges::max_element(plane) - plane.begin();
    CHECK(peak % 256 == 128);
    CHECK(plane[(SizeType{128} * 256) + 128] >
          0.97F * plane[static_cast<std::size_t>(peak)]);
    // A channel's window starts at the nearest block, a quarter of a block off
    // on average: that much of a pulse no longer than its bin is missed.
    const double block = static_cast<double>(level_factor(g.dm_time.level));
    const double kept  = 0.97 - (block / (4.0 * double(truth.width)));
    CHECK(plane[(SizeType{128} * 256) + 128] >
          kept * want[(SizeType{128} * 256) + 128]);
    // The ridge: where each row is brightest, and the row's shape.
    double dot = 0.0, own = 0.0, other = 0.0;
    int far = 0;
    for (SizeType row = 0; row < 256; ++row) {
        const auto* a = plane.data() + (row * 256);
        const auto* b = want.data() + (row * 256);
        double at_a = 0.0, at_b = 0.0, sum_a = 0.0, sum_b = 0.0;
        for (SizeType t = 0; t < 256; ++t) {
            const double x = a[t] == kNoData ? 0.0 : a[t];
            const double y = b[t] == kNoData ? 0.0 : b[t];
            at_a += x * static_cast<double>(t);
            at_b += y * static_cast<double>(t);
            sum_a += x;
            sum_b += y;
            dot += x * y;
            own += x * x;
            other += y * y;
        }
        REQUIRE(sum_b > 0.0);
        REQUIRE(sum_a > 0.0);
        // Centres of the signal, in bins.
        far += std::abs((at_a / sum_a) - (at_b / sum_b)) > 1.0 ? 1 : 0;
    }
    CHECK(far == 0);
    CHECK(dot / std::sqrt(own * other) > 0.97);
}

TEST_CASE("an 8-bit ring reads as the float one, and counts clipped samples",
          "[cutout][pyramid]") {
    const CutoutBand setup{.nchans = 64, .fch1 = 1500.0, .foff = -4.0};
    const SizeType nsamps = 20000;
    const auto width      = GENERATE(SizeType{2}, SizeType{128});
    auto data             = cutout_waterfall(setup, nsamps, {});
    // Three samples of channel 5 beyond the 16 sigma that a code can hold.
    const SizeType at = 10000;
    for (SizeType t = at; t < at + 3; ++t) {
        data[(5 * nsamps) + t] = 40.0F;
    }
    const std::vector<Gulp> gulps{{7000, {9}}, {2999, {}}};
    HostRing wide(setup.nchans, roomy(nsamps), false);
    HostRing packed(setup.nchans, roomy(nsamps), true);
    feed(wide, data, nsamps, gulps);
    feed(packed, data, nsamps, gulps);
    CHECK(packed.bytes() < wide.bytes());

    CutoutConfig cfg;
    GeometryPlanner planner(
        cfg, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    const auto g     = planner.plan(cutout_candidate(
        setup, {.centre = static_cast<double>(at), .width = width, .dm = 0.0}));
    const auto& band = planner.band(g.band);
    SumCount a, b;
    CHECK(gather_cpu(wide, planner.axis(), band, g.freq_time, nullptr, &a, 0,
                     256) == 0);
    CHECK(gather_cpu(packed, planner.axis(), band, g.freq_time, nullptr, &b, 0,
                     256) == 3);
    CHECK(a.count == b.count);
    std::vector<float> za(SizeType{256} * 256), zb(SizeType{256} * 256);
    significance_cpu(a, za);
    significance_cpu(b, zb);
    double sum = 0.0;
    for (std::size_t i = 0; i < za.size(); ++i) {
        const double d = std::abs(za[i]) < 6.0F ? za[i] - zb[i] : 0.0;
        sum += d * d;
    }
    // Codes are 1/8 sigma apart with RPDF dither: rms sqrt(2/12) / 8 ~ 0.051.
    CHECK(std::sqrt(sum / double(za.size())) < 0.06);
}

TEST_CASE("a short ring keeps what its clock says at every level",
          "[cutout][pyramid]") {
    const CutoutBand setup{.nchans = 8, .fch1 = 1500.0, .foff = -4.0};
    const std::vector<Gulp> gulps{{9000, {5}}, {8191, {}}};
    const bool packed = GENERATE(false, true);
    // Ends inside a superblock, just after one and in the first gulp.
    const auto nsamps =
        GENERATE(SizeType{33333}, SizeType{32769}, SizeType{9000});
    auto data             = cutout_waterfall(setup, nsamps, {});
    const SizeType period = 500; // of clipped samples in channel 2
    if (packed) {
        // Whole codes, so that both rings hold exactly the input.
        for (auto& x : data) {
            x = std::round(8.0F * x) / 8.0F;
        }
        for (SizeType t = 0; t < nsamps; t += period) {
            data[(2 * nsamps) + t] = -16.0F;
        }
    }
    // Every coarse level is shorter than a gulp.
    const auto capacity =
        round_capacity({1, 1500, 500, 100, 17, 3}, gulps[0].length);
    HostRing ring(setup.nchans, capacity, packed);
    if (packed) {
        // Feed pre-quantised codes so exact pyramid arithmetic is verified
        // without dither variance.
        SizeType start = 0;
        for (std::size_t k = 0; start < nsamps; ++k) {
            const auto& gulp = gulps[k % gulps.size()];
            const auto n     = std::min(gulp.length, nsamps - start);
            std::vector<uint8_t> block(setup.nchans * gulp.length, 128U);
            for (SizeType c = 0; c < setup.nchans; ++c) {
                for (SizeType i = 0; i < n; ++i) {
                    block[(c * gulp.length) + i] =
                        frost::prepare::codes::quantise(
                            data[(c * nsamps) + start + i]);
                }
            }
            ring.push(static_cast<int64_t>(start), n,
                      std::span<const uint8_t>(block), gulp.length,
                      mask_of(setup.nchans, gulp));
            start += n;
        }
    } else {
        feed(ring, data, nsamps, gulps);
    }
    GeometryPlanner planner(
        {}, {setup.nchans, setup.fch1, setup.foff, setup.tsamp}, false, 0.0);
    const auto g = planner.plan(cutout_candidate(setup, {.centre = 5000.0}));
    const auto& band = planner.band(g.band);
    for (int level = 0; level < kLevels; ++level) {
        INFO("level " << level << ", " << nsamps << " samples");
        const auto factor = level_factor(level);
        const auto oldest = ring.clock.oldest(level);
        REQUIRE(oldest % factor == 0);
        const auto blocks =
            (static_cast<int64_t>(nsamps) - oldest + factor - 1) / factor;
        const Gather everything{.start = static_cast<double>(oldest),
                                .level = level,
                                .ntime = static_cast<int32_t>(blocks)};
        SumCount sub;
        SumCount rows;
        const auto clipped =
            gather_cpu(ring, planner.axis(), band, everything, &sub, &rows, 0,
                       static_cast<SizeType>(blocks));
        const auto want =
            brute_force(data, nsamps, gulps, planner.axis(), band, everything);
        CHECK((sub.count == want.count)); // not printed: thousands of cells
        double worst = 0.0;
        for (std::size_t i = 0; i < want.sum.size(); ++i) {
            const double noise =
                std::sqrt(std::max(1.0, static_cast<double>(want.count[i])));
            worst = std::max(worst, std::abs(sub.sum[i] - want.sum[i]) / noise);
        }
        CHECK(worst < 2.0e-3);
        if (packed) {
            // Coarse levels count whole superblocks.
            const auto from = static_cast<SizeType>(
                level == 0 ? oldest : oldest / 1024 * 1024);
            CHECK(clipped ==
                  ((nsamps - 1) / period) + 1 - ((from + period - 1) / period));
        }
    }
}

TEST_CASE("a gap in the input empties the ring", "[cutout][pyramid]") {
    HostRing ring(4, round_capacity({4096, 1024, 0, 0, 0, 0}, 1000), false);
    const std::vector<uint8_t> mask(4, 1);
    const std::vector<float> ones(SizeType{4} * 1000, 1.0F);
    ring.push(0, 1000, std::span<const float>(ones), 1000, mask);
    ring.push(1000, 1000, std::span<const float>(ones), 1000, mask);
    CHECK(ring.clock.oldest(0) == 0);
    CHECK(ring.clock.end == 2000);
    ring.push(50000, 1000, std::span<const float>(ones), 1000, mask);
    CHECK(ring.clock.oldest(0) == 50000);
    CHECK(ring.clock.oldest(1) == 50000);
    CHECK_THROWS_AS(
        ring.push(50500, 1000, std::span<const float>(ones), 1000, mask),
        std::invalid_argument);
    // Blocks that straddle the start of the new data hold only new samples.
    const Axis axis(4, 1500.0, -1.0, 1.0e-3);
    GeometryPlanner planner({}, axis, false, 0.0);
    frost::search::Giant g;
    g.samp_idx          = 50100;
    g.filter_width      = 32;
    g.chan_end          = 3;
    const auto geometry = planner.plan(g);
    SumCount sub;
    gather_cpu(ring, axis, planner.band(geometry.band), geometry.freq_time,
               &sub, nullptr, 0, 0);
    uint64_t total = 0;
    for (std::size_t i = 0; i < sub.count.size(); ++i) {
        total += sub.count[i];
        CHECK(sub.sum[i] == static_cast<float>(sub.count[i]));
    }
    CHECK(total == uint64_t{4} * 1000);
}

TEST_CASE("cutout normalisation is the exact median and deviation",
          "[cutout][normalise]") {
    std::mt19937 rng(3);
    std::normal_distribution<float> draw(-2.0F, 3.0F);
    std::vector<float> plane(SizeType{48} * 64);
    for (auto& x : plane) {
        x = draw(rng);
    }
    for (std::size_t i = 0; i < plane.size(); i += 7) {
        plane[i] = kNoData;
    }
    plane[1] = 5000.0F; // an outlier must not coarsen the median
    std::vector<float> valid;
    std::ranges::copy_if(plane, std::back_inserter(valid),
                         [](float x) { return x != kNoData; });
    std::ranges::sort(valid);
    const double median = valid[valid.size() / 2];
    double mean         = 0.0;
    double square       = 0.0;
    for (const float x : valid) {
        mean += x / static_cast<double>(valid.size());
    }
    for (const float x : valid) {
        square += (x - mean) * (x - mean) / static_cast<double>(valid.size());
    }
    std::vector<float> rows(plane.size());
    normalise_cpu(plane, 48, 64, PlaneOrder::kRows,
                  frost::config::CutoutDtype::kFloat32,
                  reinterpret_cast<std::byte*>(rows.data()));
    std::vector<float> turned(plane.size());
    normalise_cpu(plane, 48, 64, PlaneOrder::kTimeByFreqDown,
                  frost::config::CutoutDtype::kFloat32,
                  reinterpret_cast<std::byte*>(turned.data()));
    double worst = 0.0;
    for (SizeType f = 0; f < 48; ++f) {
        for (SizeType t = 0; t < 64; ++t) {
            const float x = plane[(f * 64) + t];
            const double want =
                x == kNoData ? 0.0 : (x - median) / std::sqrt(square);
            worst = std::max(worst, std::abs(rows[(f * 64) + t] - want));
            CHECK(turned[(t * 48) + (47 - f)] == rows[(f * 64) + t]);
        }
    }
    CHECK(worst < 1.0e-4);

    // Nothing to scale by: all zeros, never a division by zero.
    for (const float level : {kNoData, 4.25F}) {
        std::ranges::fill(plane, level);
        normalise_cpu(plane, 48, 64, PlaneOrder::kRows,
                      frost::config::CutoutDtype::kFloat32,
                      reinterpret_cast<std::byte*>(rows.data()));
        CHECK(std::ranges::all_of(rows, [](float x) { return x == 0.0F; }));
    }
}

TEST_CASE("online 8-bit cutout code dithering eliminates coherent rounding "
          "bias",
          "[cutout][dither]") {
    // Half-LSB offset (0.5 / 8 = 0.0625 sigma): undithered rounding biases
    // every single sample up to +0.125 (+100% error), whereas RPDF dithering
    // stays unbiased across samples and channels.
    constexpr float kHalfLsb = 0.5F / frost::prepare::codes::kPerSigma;
    constexpr SizeType kN    = 65536;
    double sum_plain         = 0.0;
    double sum_dither        = 0.0;
    for (SizeType i = 0; i < kN; ++i) {
        const uint8_t q = frost::prepare::codes::quantise(kHalfLsb);
        const uint8_t d = frost::prepare::codes::quantise_dithered(
            kHalfLsb, i & 63U, i >> 6U);
        sum_plain += (static_cast<double>(q) - 128.0) / 8.0;
        sum_dither += (static_cast<double>(d) - 128.0) / 8.0;
    }
    const double mean_plain  = sum_plain / static_cast<double>(kN);
    const double mean_dither = sum_dither / static_cast<double>(kN);
    CHECK(std::abs(mean_plain - kHalfLsb) > 0.05);
    CHECK(std::abs(mean_dither - kHalfLsb) < 2.0e-3);
}
