#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <frost/common/config.hpp>
#include <frost/output/cutout.hpp>

#include "lib/internal/cutout_internal.hpp"

#include "support/cutouts.hpp"
#include "support/temp_dir.hpp"

using Catch::Approx;
using frost::SizeType;
using frost::config::CutoutConfig;
using frost::config::DmtSpan;
using frost::output::cutout::Axis;
using frost::output::cutout::Band;
using frost::output::cutout::first_block;
using frost::output::cutout::Gather;
using frost::output::cutout::GeometryPlanner;
using frost::output::cutout::kAboveSearchDm;
using frost::output::cutout::kCoarseDmTime;
using frost::output::cutout::kLevels;
using frost::output::cutout::kMaxTimeFactor;
using frost::output::cutout::kNegativeDm;
using frost::output::cutout::kSubbands;
using frost::output::cutout::level_factor;
using frost::output::cutout::plan_ring;
using frost::output::cutout::RingClock;
using frost::output::cutout::row_offset;
using frost::output::cutout::row_weight;
using frost::output::cutout::SampleRange;
using frost::output::cutout::SearchReach;
using frost::output::cutout::time_factor;
using frost::test::cutout_candidate;
using frost::test::CutoutBand;
using frost::test::CutoutBurst;

namespace {

Axis axis_of(const CutoutBand& band) {
    return {band.nchans, band.fch1, band.foff, band.tsamp};
}

GeometryPlanner planner_of(const CutoutBand& band,
                           const CutoutConfig& cfg = {},
                           bool full_plane         = false,
                           double dm_max           = 0.0) {
    return {cfg, axis_of(band), full_plane, dm_max};
}

// 704 to 4032 MHz.
constexpr CutoutBand kUwl{
    .nchans = 3328, .fch1 = 4031.5, .foff = -1.0, .tsamp = 128.0e-6};

} // namespace

TEST_CASE("cutout time bins put two to four bins across a pulse",
          "[cutout][geometry]") {
    for (const SizeType width :
         {1U, 2U, 3U, 4U, 7U, 8U, 15U, 16U, 62U, 64U, 255U, 256U, 4096U}) {
        INFO("width " << width);
        const auto factor = time_factor(width);
        CHECK((factor & (factor - 1)) == 0);
        if (width >= 4) {
            CHECK(static_cast<double>(width) / factor >= 2.0);
            CHECK(static_cast<double>(width) / factor < 4.0);
        } else {
            CHECK(factor == 1);
        }
        auto planner     = planner_of(kUwl);
        const auto g     = planner.plan(cutout_candidate(
            kUwl, {.centre = 1.0e6, .width = width, .dm = 100.0}));
        const auto block = level_factor(g.freq_time.level);
        // A bin is one, two or four blocks, and a block at most W / 4.
        CHECK((g.freq_time.residual == 1 || g.freq_time.residual == 2 ||
               g.freq_time.residual == 4));
        CHECK(block * g.freq_time.residual == factor);
        CHECK(4 * block <= std::max<int64_t>(static_cast<int64_t>(width), 4));
    }
}

TEST_CASE("cutout windows centre the pulse at both band edges",
          "[cutout][geometry]") {
    const double foff = GENERATE(-1.0, 1.0);
    const auto nchans =
        GENERATE(SizeType{6656}, SizeType{1152}, SizeType{144}, SizeType{72});
    const double width_mhz = 3328.0 / static_cast<double>(nchans);
    CutoutBand band{.nchans = nchans,
                    .fch1   = foff < 0 ? 4032.0 - (0.5 * width_mhz)
                                       : 704.0 + (0.5 * width_mhz),
                    .foff   = foff * width_mhz,
                    .tsamp  = 128.0e-6};
    for (const SizeType width : {1U, 9U, 64U, 300U}) {
        const CutoutBurst burst{
            .centre = 500000.25, .width = width, .dm = 411.0};
        auto planner     = planner_of(band);
        const auto g     = planner.plan(cutout_candidate(band, burst));
        const auto& axis = planner.axis();
        // Rounding samp_idx to a sample is all that may be lost.
        CHECK(std::abs(g.top_sample - burst.centre) <= 0.5 + 1.0e-6);
        const double factor = g.tfactor_ft;
        for (const SizeType c : {SizeType{0}, nchans / 2, nchans - 1}) {
            const double f = 0.5 * (band.edge(c) + band.edge(c + 1));
            const double centre =
                g.freq_time.start +
                (g.freq_time.slope * (axis.inv_f2[c] - g.freq_time.inv_ref)) +
                (128.5 * factor);
            // Sample centres are half a sample after their index.
            const double truth = burst.centre + band.delay(burst.dm, f) + 0.5;
            CHECK(std::abs(centre - truth) <= 0.5 + 1.0e-6);
        }
    }
}

TEST_CASE("a sub-band candidate is timed at the top of the whole band",
          "[cutout][geometry]") {
    const CutoutBurst burst{.centre  = 300000.0,
                            .width   = 32,
                            .dm      = 411.0,
                            .chan_lo = 0,
                            .chan_hi = 832};
    auto planner = planner_of(kUwl, {}, true);
    const auto g = planner.plan(cutout_candidate(kUwl, burst));
    CHECK(std::abs(g.top_sample - burst.centre) <= 0.5 + 1.0e-6);
    REQUIRE(g.full_band >= 0);
    CHECK_FALSE(g.full_is_ft);
    CHECK(planner.band(g.band).nchan == 832);
    CHECK(planner.band(g.full_band).nchan == kUwl.nchans);
    // Both planes put the pulse in bin 128 of any channel they share.
    const double inv = planner.axis().inv_f2[400];
    const auto at    = [&](const Gather& w) {
        return w.start + (w.slope * (inv - w.inv_ref));
    };
    CHECK(at(g.full) == Approx(at(g.freq_time)).epsilon(1.0e-12));
    // And the pulse passes the top of its own band later.
    CHECK(std::abs(g.band_sample - burst.centre -
                   kUwl.delay(burst.dm, kUwl.edge(832))) <= 0.5 + 1.0e-6);
    // The whole band is not cut out twice for a full-band candidate.
    const auto wide = planner.plan(
        cutout_candidate(kUwl, {.centre = 3.0e5, .width = 32, .dm = 411.0}));
    CHECK(wide.full_is_ft);
}

TEST_CASE("the strongest member sets the cutout", "[cutout][geometry]") {
    const CutoutBurst narrow{.centre  = 300000.0,
                             .width   = 8,
                             .dm      = 420.0,
                             .chan_lo = 0,
                             .chan_hi = 832};
    auto wide =
        cutout_candidate(kUwl, {.centre = 3.0e5, .width = 64, .dm = 411.0});
    const auto best      = cutout_candidate(kUwl, narrow);
    wide.snr_best        = wide.snr + 10.0F;
    wide.best_chan_begin = best.chan_begin;
    wide.best_chan_end   = best.chan_end;
    wide.location_best   = best.strongest_location();
    auto planner         = planner_of(kUwl);
    const auto merged    = planner.plan(wide);
    const auto alone     = planner.plan(best);
    CHECK(merged.dm == alone.dm);
    CHECK(merged.band == alone.band);
    CHECK(merged.freq_time.start == alone.freq_time.start);
    CHECK(merged.tfactor_ft == alone.tfactor_ft);
}

TEST_CASE("the DM axis is half open with the candidate on its middle row",
          "[cutout][geometry]") {
    CutoutConfig cfg;
    cfg.dmt_span    = GENERATE(DmtSpan::kZoomed, DmtSpan::kFetch);
    const double dm = GENERATE(0.0, 3.0, 411.0, 2000.0);
    auto planner    = planner_of(kUwl, cfg, false, 1000.0);
    const auto g    = planner.plan(
        cutout_candidate(kUwl, {.centre = 1.0e6, .width = 8, .dm = dm}));
    const double first = dm + row_offset(g.rows, 0);
    const double last  = dm + row_offset(g.rows, 255);
    const bool zoomed  = cfg.dmt_span == DmtSpan::kZoomed;
    INFO("dm " << dm << ", zoomed " << zoomed);
    CHECK(row_offset(g.rows, 128) == 0.0);
    const double top   = kUwl.edge(kUwl.nchans);
    const double pivot = 1.0 / std::sqrt(g.rows.inv_pivot);
    if (zoomed) {
        // Never collapses, not even at DM 0.
        CHECK(g.rows.step > 0.0);
        // Row 0 adds 128 bins of sweep across the band.
        const double sweep = kUwl.delay(1.0, kUwl.edge(0));
        CHECK(-g.rows.first * sweep == Approx(128.0 * g.tfactor_ft));
        CHECK(kUwl.delay(1.0, pivot) == Approx(0.5 * sweep));
    } else {
        // 0 to twice the DM, whatever the DM, about the top of the band.
        CHECK(first == 0.0);
        CHECK(g.rows.step == Approx(dm / 128.0));
        CHECK(pivot == Approx(top));
    }
    CHECK(((g.extrapolated & kNegativeDm) != 0) == (first < 0.0));
    CHECK(((g.extrapolated & kAboveSearchDm) != 0) == (last > 1000.0));
}

TEST_CASE("every row of the DM-time plane stays inside its padding",
          "[cutout][geometry]") {
    CutoutConfig cfg;
    cfg.dmt_span    = GENERATE(DmtSpan::kZoomed, DmtSpan::kFetch);
    const double dm = GENERATE(0.0, 5.0, 411.0);
    for (const auto chans : {3328U, 832U, 100U}) {
        auto planner     = planner_of(kUwl, cfg);
        const auto g     = planner.plan(cutout_candidate(
            kUwl, {.centre = 1.0e6, .width = 8, .dm = dm, .chan_hi = chans}));
        const auto& band = planner.band(g.band);
        const auto& inv  = planner.axis().inv_f2;
        double worst     = 0.0;
        for (int row = 0; row < g.rows.nrows; ++row) {
            const double offset = row_offset(g.rows, row);
            for (SizeType s = 0; s < band.nsub(); ++s) {
                const int shift = row_shift(g.rows, offset, band.sub_inv[s]);
                CHECK(std::abs(shift) <= g.rows.pad);
                // Smearing of the sub-band's channels, in bins.
                const auto lo = static_cast<SizeType>(band.sub_first[s]);
                const auto hi = static_cast<SizeType>(band.sub_first[s + 1]);
                worst = std::max(worst, g.rows.bins_per_dm * std::abs(offset) *
                                            (inv[lo] - inv[hi - 1]));
            }
        }
        // Equal steps of 1/f^2 share the sweep out equally.
        CHECK(worst <=
              (2.0 * g.rows.pad / static_cast<double>(kSubbands)) + 1e-9);
    }
}

TEST_CASE("a long sweep takes a coarser DM-time bin or the exact plane",
          "[cutout][geometry]") {
    CutoutConfig cfg;
    cfg.dmt_span = DmtSpan::kFetch;
    const CutoutBurst burst{.centre = 1.0e6, .width = 4, .dm = 1000.0};
    auto planner     = planner_of(kUwl, cfg);
    const auto g     = planner.plan(cutout_candidate(kUwl, burst));
    const double all = kUwl.delay(burst.dm, kUwl.edge(0));
    // The first and the last row move the lower edge by the candidate's delay.
    REQUIRE(2.0 * all / g.tfactor_ft > 1024.0);
    CHECK(g.tfactor_dmt > g.tfactor_ft);
    CHECK(2.0 * all / g.tfactor_dmt <= 1024.0);
    CHECK(2.0 * all / g.tfactor_dmt > 512.0);
    CHECK((g.extrapolated & kCoarseDmTime) != 0);
    CHECK_FALSE(g.dm_time_shares);

    cfg.dmt_exact    = true;
    auto exact       = planner_of(kUwl, cfg);
    const auto plain = exact.plan(cutout_candidate(kUwl, burst));
    CHECK(plain.dm_time_exact);
    CHECK(plain.tfactor_dmt == plain.tfactor_ft);
    CHECK((plain.extrapolated & kCoarseDmTime) == 0);
}

TEST_CASE("the sample ranges of a cutout cover everything its planes read",
          "[cutout][geometry]") {
    CutoutConfig cfg;
    cfg.dmt_span  = GENERATE(DmtSpan::kZoomed, DmtSpan::kFetch);
    cfg.dmt_exact = GENERATE(false, true);
    for (const SizeType width : {1U, 40U, 700U}) {
        auto planner = planner_of(kUwl, cfg, true);
        const auto g = planner.plan(cutout_candidate(kUwl, {.centre  = 1.0e6,
                                                            .width   = width,
                                                            .dm      = 300.0,
                                                            .chan_lo = 832,
                                                            .chan_hi = 1664}));
        std::array<SampleRange, kLevels> read{};
        const auto visit = [&](const Gather& w, const Band& band,
                               double per_inv) {
            for (SizeType c = 0; c < band.nchan; ++c) {
                const double inv  = planner.axis().inv_f2[band.chan_lo + c];
                const double at   = w.start + (w.slope * (inv - w.inv_ref)) +
                                    (per_inv * (inv - g.rows.inv_pivot));
                const auto first  = first_block(at, w.level);
                const auto factor = level_factor(w.level);
                read[static_cast<std::size_t>(w.level)].extend(
                    {first * factor,
                     (first + (int64_t{w.ntime} * w.residual)) * factor});
            }
        };
        visit(g.freq_time, planner.band(g.band), 0.0);
        visit(g.full, planner.band(g.full_band), 0.0);
        for (int row = 0; row < (g.dm_time_exact ? g.rows.nrows : 1); ++row) {
            visit(g.dm_time, planner.band(g.band),
                  g.dm_time_exact ? g.rows.bins_per_dm * g.tfactor_dmt *
                                        row_offset(g.rows, row)
                                  : 0.0);
        }
        SampleRange all;
        for (std::size_t level = 0; level < read.size(); ++level) {
            INFO("width " << width << ", level " << level);
            all.extend(read[level]);
            REQUIRE(read[level].empty() == g.need[level].empty());
            if (!read[level].empty()) {
                CHECK(g.need[level].first <= read[level].first);
                CHECK(g.need[level].last >= read[level].last);
                // And not by more than a pulse's rounding.
                const auto slack = static_cast<int64_t>(8 * g.tfactor_dmt) + 64;
                CHECK(g.need[level].last - read[level].last <= slack);
            }
        }
        CHECK(g.samples.first <= all.first);
        CHECK(g.samples.last >= all.last);
    }
}

TEST_CASE("sub-bands and frequency rows share the channels out exactly",
          "[cutout][geometry]") {
    for (const SizeType nchans : {6656U, 3328U, 1152U, 256U, 144U, 72U, 5U}) {
        INFO(nchans << " channels");
        const double df = 3328.0 / static_cast<double>(nchans);
        const CutoutBand setup{.nchans = nchans,
                               .fch1   = 4032.0 - (0.5 * df),
                               .foff   = -df,
                               .tsamp  = 1.0e-4};
        auto planner = planner_of(setup);
        const auto g = planner.plan(
            cutout_candidate(setup, {.centre = 1.0e6, .dm = 100.0}));
        const auto& band = planner.band(g.band);
        REQUIRE(band.nsub() <= 256);
        CHECK(band.sub_first.front() == 0);
        CHECK(std::cmp_equal(band.sub_first.back(), nchans));
        CHECK(std::ranges::adjacent_find(band.sub_first,
                                         std::ranges::greater_equal{}) ==
              band.sub_first.end());
        if (nchans <= 256) {
            CHECK(band.nsub() == nchans);
        }
        REQUIRE(band.row_first.size() == 256);
        CHECK(band.weighted == (nchans < 256));
        std::vector<uint32_t> share(nchans, 0);
        for (SizeType r = 0; r < 256; ++r) {
            uint32_t row_total = 0;
            CHECK(band.row_last[r] > band.row_first[r]);
            for (auto c = band.row_first[r]; c < band.row_last[r]; ++c) {
                const auto w = band.weighted
                                   ? row_weight(static_cast<int64_t>(r), c, 256,
                                                static_cast<int64_t>(nchans))
                                   : 256U;
                CHECK(w > 0);
                share[static_cast<SizeType>(c)] += w;
                row_total += w;
            }
            if (band.weighted) {
                CHECK(row_total == nchans);
            }
        }
        // Every channel is handed out once.
        CHECK(std::ranges::all_of(share, [](uint32_t s) { return s == 256; }));
    }
}

TEST_CASE("stored channel extents map onto ascending channels",
          "[cutout][geometry]") {
    frost::search::Giant g;
    g.chan_begin = 10;
    g.chan_end   = 19;
    const Axis down(100, 1500.0, -1.0, 1.0e-3);
    const Axis up(100, 1401.0, 1.0, 1.0e-3);
    CHECK(best_channels(g, down) == std::pair<SizeType, SizeType>{80, 90});
    CHECK(best_channels(g, up) == std::pair<SizeType, SizeType>{10, 20});
    CHECK(down.edge(80) == Approx(1500.5 - 20.0));
    CHECK(up.edge(10) == Approx(1410.5));
    g.chan_end = 100;
    CHECK_THROWS_AS(best_channels(g, down), std::invalid_argument);
    CHECK_THROWS_AS(Axis(100, 50.0, -1.0, 1.0e-3), std::invalid_argument);
}

TEST_CASE("the depth of a sub-band follows from its width",
          "[cutout][geometry]") {
    using frost::output::cutout::band_depth;
    using frost::output::cutout::kUnknownDepth;
    for (const SizeType nchans : {4096U, 3328U, 1153U, 1023U, 416U, 100U}) {
        // The search halves every band, the odd channel to the lower half, and
        // adds bands across each boundary, half of either neighbour.
        std::vector<SizeType> widths{nchans};
        for (unsigned depth = 0; widths.back() >= 10; ++depth) {
            std::vector<SizeType> halves;
            for (const auto w : widths) {
                halves.push_back((w + 1) / 2);
                halves.push_back(w / 2);
            }
            INFO(nchans << " channels, depth " << depth);
            for (const auto w : widths) {
                CHECK(band_depth(w, nchans) == depth);
            }
            for (std::size_t i = 1; i + 1 < halves.size(); i += 2) {
                CHECK(band_depth(halves[i] + halves[i + 1], nchans) == depth);
            }
            widths = halves;
        }
        CHECK(band_depth(nchans * 3 / 4, nchans) == kUnknownDepth);
        CHECK(band_depth(nchans - 1, nchans) == kUnknownDepth);
        CHECK(band_depth(nchans * 3 / 8, nchans) == kUnknownDepth);
    }
}

TEST_CASE("a search's ring holds its slowest candidate until it is reported",
          "[cutout][geometry][ring]") {
    CutoutConfig cfg;
    cfg.dmt_span = GENERATE(DmtSpan::kZoomed, DmtSpan::kFetch);
    const SearchReach reach{.dm_min         = 0.0,
                            .dm_max         = 1000.0,
                            .boxcar_max     = 512,
                            .subband_levels = 2,
                            .report_lag     = 30000,
                            .gulp           = 65536};
    const auto capacity = plan_ring(cfg, axis_of(kUwl), reach);
    auto planner        = planner_of(kUwl, cfg, true);
    for (const SizeType width : {1U, 3U, 16U, 100U, 511U, 512U}) {
        for (const double dm : {0.0, 77.0, 640.0, 1000.0}) {
            for (const auto& [lo, hi] :
                 std::vector<std::pair<SizeType, SizeType>>{
                     {0, 3328}, {0, 832}, {416, 1248}, {2496, 3328}}) {
                const auto row = cutout_candidate(kUwl, {.centre  = 5.0e6,
                                                         .width   = width,
                                                         .dm      = dm,
                                                         .chan_lo = lo,
                                                         .chan_hi = hi});
                const auto g   = planner.plan(row);
                RingClock clock;
                clock.capacity = capacity;
                clock.end = std::max<int64_t>(
                                g.samples.last,
                                static_cast<int64_t>(row.samp_idx) + 30000) +
                            65536;
                INFO("width " << width << ", dm " << dm << ", channels " << lo
                              << " to " << hi);
                CHECK(clock.holds(g));
            }
        }
    }
    // Far less than the full resolution would need for the widest pulse.
    CHECK(capacity[0] < SizeType{4} * (65536 + 30000 + 140000));
}

TEST_CASE("candidates that no plane can hold are refused",
          "[cutout][geometry]") {
    CutoutConfig cfg;
    cfg.dmt_span = GENERATE(DmtSpan::kZoomed, DmtSpan::kFetch);
    auto planner = planner_of(kUwl, cfg);
    const auto good =
        cutout_candidate(kUwl, {.centre = 1.0e6, .width = 4, .dm = 1000.0});
    CHECK_NOTHROW(planner.plan(good));
    for (const double dm :
         {-1.0, 1.0e12, 1.0e300, std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity()}) {
        auto bad = good;
        bad.dm   = dm;
        INFO("DM " << dm);
        CHECK_THROWS_AS(planner.plan(bad), std::invalid_argument);
    }
    // Ends for every width, and stays a power of two.
    CHECK(time_factor(std::numeric_limits<SizeType>::max()) == kMaxTimeFactor);
    CHECK(time_factor(SizeType{1} << 33U) == kMaxTimeFactor);
}

TEST_CASE("a limited ring keeps a block of every level in use",
          "[cutout][geometry][ring]") {
    frost::config::PipelineConfig cfg;
    cfg.nsamps_gulp       = 16384;
    cfg.dedisp.dm_max     = 500.0F;
    cfg.search.boxcar_max = 4096;
    cfg.cutout.width_max  = 0.0;
    cfg.cutout.ring_mib   = 1;
    cfg.cutout.output_dir =
        frost::test::unique_temp_dir("cutout_levels").string();
    frost::output::CutoutObservation obs;
    obs.nchans = kUwl.nchans;
    obs.fch1   = kUwl.fch1;
    obs.foff   = kUwl.foff;
    obs.tsamp  = kUwl.tsamp;
    obs.beams.emplace_back();
    const frost::output::CutoutPlan plan(
        cfg.cutout, obs, "candidates",
        {.backend = dmt::Backend::kCPU, .nthreads = 1}, false);
    auto ring = plan.make_ring(cfg, 1000, 1000);
    const auto& limited =
        frost::output::CutoutAccess::impl(ring).clock().capacity;
    const auto needed =
        frost::output::online_ring(cfg, axis_of(kUwl), 1000, 1000);
    CHECK(needed.back() > 0);
    for (std::size_t level = 0; level < needed.size(); ++level) {
        INFO("level " << level);
        CHECK(limited[level] <= needed[level]);
        CHECK((limited[level] > 0) == (needed[level] > 0));
    }
}
