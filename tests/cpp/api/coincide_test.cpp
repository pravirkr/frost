#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <frost/search/coincide.hpp>

using frost::SizeType;
using frost::search::BeamCandidate;
using frost::search::coincide_beams;
using frost::search::CoincideConfig;
using frost::search::Giant;

namespace {

BeamCandidate make_cand(SizeType beam_id,
                        SizeType row,
                        double time_s,
                        double dm,
                        float snr,
                        SizeType width   = 4,
                        SizeType flt_idx = 2,
                        float f_low      = 1200.0F,
                        float f_high     = 1500.0F,
                        double tsamp     = 1e-3) {
    Giant g;
    g.snr          = snr;
    g.snr_best     = snr;
    g.dm           = dm;
    g.samp_idx     = static_cast<SizeType>(std::llround(time_s / tsamp));
    g.filter_idx   = flt_idx;
    g.filter_width = width;
    g.f_low        = f_low;
    g.f_high       = f_high;
    g.chan_begin   = 0;
    g.chan_end     = 63;
    return BeamCandidate{.beam_id    = beam_id,
                         .source_row = row,
                         .giant      = g,
                         .time_s     = time_s,
                         .tsamp      = tsamp};
}

} // namespace

TEST_CASE("coincide_beams separates single-beam, side-lobe, and multi-beam RFI",
          "[coincide]") {
    std::vector<BeamCandidate> cands;
    // 1. Single-beam astrophysical burst at t = 1.0 s (beam 1).
    cands.push_back(make_cand(1, 0, 1.000, 120.0, 18.0F));

    // 2. Two-beam side-lobe burst at t = 2.0 s (beams 0 and 2, beam 2
    // brighter).
    cands.push_back(make_cand(0, 0, 2.000, 85.0, 11.0F));
    cands.push_back(make_cand(2, 0, 2.004, 85.2, 22.0F));

    // 3. Four-beam RFI burst at t = 5.0 s (beams 0, 1, 2, 3).
    cands.push_back(make_cand(0, 1, 5.000, 0.5, 14.0F));
    cands.push_back(make_cand(1, 1, 5.002, 0.6, 30.0F));
    cands.push_back(make_cand(2, 1, 5.005, 0.4, 19.0F));
    cands.push_back(make_cand(3, 0, 5.001, 0.5, 12.0F));

    CoincideConfig cfg;
    cfg.max_beams     = 3;
    const auto events = coincide_beams(cands, cfg);
    REQUIRE(events.size() == 3);

    // Event 0: single-beam burst
    CHECK(events[0].nbeams == 1);
    CHECK_FALSE(events[0].is_rfi);
    CHECK(events[0].primary_beam == 1);
    CHECK(events[0].beams == std::vector<SizeType>{1});

    // Event 1: 2-beam side-lobe (<= max_beams = 3 -> kept)
    CHECK(events[1].nbeams == 2);
    CHECK_FALSE(events[1].is_rfi);
    CHECK(events[1].primary_beam == 2);
    CHECK(events[1].representative.best_snr() == 22.0F);
    CHECK(events[1].beams == std::vector<SizeType>{0, 2});

    // Event 2: 4-beam RFI (> max_beams = 3 -> flagged)
    CHECK(events[2].nbeams == 4);
    CHECK(events[2].is_rfi);
    CHECK(events[2].primary_beam == 1);
    CHECK(events[2].representative.best_snr() == 30.0F);
    CHECK(events[2].beams == std::vector<SizeType>{0, 1, 2, 3});

    // max_beams = 0 disables RFI flagging while keeping the same grouping.
    cfg.max_beams        = 0;
    const auto unflagged = coincide_beams(cands, cfg);
    REQUIRE(unflagged.size() == 3);
    CHECK(unflagged[2].nbeams == 4);
    CHECK_FALSE(unflagged[2].is_rfi);
}

TEST_CASE("coincide_beams keeps disjoint time, DM, frequency, and same-beam "
          "rows apart",
          "[coincide]") {
    CoincideConfig cfg;
    cfg.max_beams = 1;

    SECTION("disjoint in time") {
        const std::vector<BeamCandidate> cands = {
            make_cand(0, 0, 1.000, 50.0, 15.0F),
            make_cand(1, 0, 1.200, 50.0, 15.0F),
        };
        const auto events = coincide_beams(cands, cfg);
        REQUIRE(events.size() == 2);
        CHECK_FALSE(events[0].is_rfi);
        CHECK_FALSE(events[1].is_rfi);
    }

    SECTION("disjoint in DM") {
        const std::vector<BeamCandidate> cands = {
            make_cand(0, 0, 1.000, 10.0, 15.0F),
            make_cand(1, 0, 1.000, 400.0, 15.0F),
        };
        const auto events = coincide_beams(cands, cfg);
        REQUIRE(events.size() == 2);
    }

    SECTION("disjoint in frequency") {
        const std::vector<BeamCandidate> cands = {
            make_cand(0, 0, 1.000, 50.0, 15.0F, 4, 2, 1200.0F, 1300.0F),
            make_cand(1, 0, 1.000, 50.0, 15.0F, 4, 2, 1400.0F, 1500.0F),
        };
        const auto events = coincide_beams(cands, cfg);
        REQUIRE(events.size() == 2);
    }

    SECTION(
        "same-beam distinct rows are not collapsed without cross-beam bridge") {
        const std::vector<BeamCandidate> cands = {
            make_cand(0, 0, 1.000, 50.0, 20.0F, 1, 0),
            make_cand(0, 1, 1.002, 50.0, 15.0F, 8, 3),
        };
        const auto events = coincide_beams(cands, cfg);
        REQUIRE(events.size() == 2);
        CHECK(events[0].nbeams == 1);
        CHECK(events[1].nbeams == 1);
    }
}

TEST_CASE("coincide_beams respects explicit tolerances, snr_min, and validates "
          "config",
          "[coincide]") {
    const std::vector<BeamCandidate> cands = {
        make_cand(0, 0, 1.000, 50.0, 15.0F),
        make_cand(1, 0, 1.050, 55.0, 12.0F),
        make_cand(2, 0, 1.050, 55.0, 6.5F),
    };

    CoincideConfig cfg;
    cfg.max_beams     = 1;
    cfg.time_tol_s    = 0.06;
    cfg.dm_tol        = 6.0;
    cfg.snr_min       = 10.0F;
    const auto events = coincide_beams(cands, cfg);
    REQUIRE(events.size() == 1);
    CHECK(events[0].nbeams == 2);
    CHECK(events[0].beams == std::vector<SizeType>{0, 1});
    CHECK(events[0].is_rfi);

    // Narrower DM tolerance splits them.
    cfg.dm_tol = 2.0;
    CHECK(coincide_beams(cands, cfg).size() == 2);

    // Invalid config throws.
    CoincideConfig bad;
    bad.time_tol_s = -1.0;
    CHECK_THROWS_AS(coincide_beams(cands, bad), std::invalid_argument);
    // Constant-evaluated: fast-math lets Clang drop a NaN returned at run time.
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    bad                   = {};
    bad.dm_tol            = kNan;
    CHECK_THROWS_AS(coincide_beams(cands, bad), std::invalid_argument);
}

TEST_CASE("coincide_beams uses width_best rather than 2^filter_idx for "
          "non-power-of-two wtsp",
          "[coincide]") {
    // At --wtsp 1.5, filter_idx 17 corresponds to width ~1066 samples, NOT
    // 2^17 = 131072 samples. When parsed from a .cand file, `filter_width` is
    // 0 and `location_best->filter_width` carries `width_best`.
    auto parsed_row = [](SizeType beam_id, double time_s) {
        BeamCandidate c = make_cand(beam_id, 0, time_s, 100.0, 15.0F, 0, 17,
                                    1200.0F, 1500.0F, 1e-3);
        c.giant.filter_width  = 0;
        c.giant.location_best = frost::search::CandidateLocation{
            .samp_idx     = c.giant.samp_idx,
            .dm           = c.giant.dm,
            .filter_width = 1066,
            .f_low        = c.giant.f_low,
            .f_high       = c.giant.f_high,
        };
        return c;
    };

    // 10 s apart: > 3 * 1.066 s, so unrelated (would wrongly merge under 2^17).
    const std::vector<BeamCandidate> cands = {
        parsed_row(0, 10.0),
        parsed_row(1, 20.0),
    };
    CoincideConfig cfg;
    cfg.max_beams     = 1;
    const auto events = coincide_beams(cands, cfg);
    REQUIRE(events.size() == 2);
    CHECK_FALSE(events[0].is_rfi);
    CHECK_FALSE(events[1].is_rfi);
}
