#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <omp.h>

#include <frost/search/postprocess.hpp>

#include "support/test_helpers.hpp"

namespace {
dmt::RawCandidate peak() {
    dmt::RawCandidate raw;
    raw.peak_sample  = 100;
    raw.begin_sample = 99;
    raw.end_sample   = 101;
    raw.snr          = 10.0F;
    raw.dm           = 20.0F;
    raw.width        = 4;
    raw.chan_begin   = 1;
    raw.chan_end     = 5;
    raw.f_low_mhz    = 1400.0F;
    raw.f_high_mhz   = 1404.0F;
    return raw;
}
dmt::CandidateResultView view(const std::vector<dmt::RawCandidate>& raw) {
    dmt::CandidateResultView out;
    out.candidates = raw;
    return out;
}
} // namespace
TEST_CASE(
    "candidate postprocessor consumes a borrowed view and maps channel order",
    "[postprocess]") {
    frost::config::SearchConfig cfg;
    cfg.cluster_mode = frost::search::ClusterMode::kOff;
    for (const double df : {-1.0, 1.0}) {
        frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, df});
        std::vector<dmt::RawCandidate> raw{peak()};
        raw[0].end_sample = 1000;
        auto result       = plan.execute(view(raw), 200, false, 200);
        REQUIRE(result.candidates.size() == 1);
        CHECK(result.candidates[0].samp_idx == 100);
        CHECK(result.candidates[0].end == 199);
        CHECK(result.candidates[0].chan_begin == (df < 0 ? 3 : 1));
        CHECK(result.candidates[0].chan_end == (df < 0 ? 6 : 4));
        raw.clear();
        CHECK(result.candidates[0].snr == 10.0F);
        CHECK(plan.execute({}, 200, true, 200).candidates.empty());
    }
}
TEST_CASE("each cluster is reported once, by its brightest member",
          "[postprocess]") {
    frost::config::SearchConfig cfg;
    cfg.cand_sep_dm_smear = 0.0F;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
    std::vector<dmt::RawCandidate> raw(5, peak());
    raw[0].snr = 5.0F; // three members at one time, two at a later one
    raw[1].snr = 9.0F;
    raw[2].snr = 3.0F;
    for (const std::size_t i : {3U, 4U}) {
        raw[i].peak_sample += 5000;
        raw[i].begin_sample += 5000;
        raw[i].end_sample += 5000;
        raw[i].snr = i == 3 ? 7.0F : 6.0F;
    }
    std::ranges::swap(raw[0], raw[4]); // input order does not matter
    const auto out = plan.execute(view(raw), 8192, true, 8192).candidates;
    REQUIRE(out.size() == 2);
    CHECK(out[0].snr == 9.0F);
    CHECK(out[0].members == 3);
    CHECK(out[1].snr == 7.0F);
    CHECK(out[1].members == 2);
}
TEST_CASE("candidate postprocessor retains recent peaks and drains at EOF",
          "[postprocess]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max        = 16;
    cfg.cand_sep_dm_smear = 0.0F;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
    std::vector<dmt::RawCandidate> raw{peak()};
    auto first = plan.execute(view(raw), 110, false, 100);
    CHECK(first.candidates.empty());
    CHECK(first.pending_candidates == 1);
    raw[0].snr        = 20.0F;
    raw[0].width      = 8;
    raw[0].filter_idx = 1;
    raw[0].end_sample = 111;
    auto last         = plan.execute(view(raw), 120, true, 120);
    REQUIRE(last.candidates.size() == 1);
    CHECK(last.candidates[0].snr == 20.0F);
    CHECK(last.candidates[0].members == 2);
    CHECK(last.pending_candidates == 0);
    CHECK(plan.execute({}, 120, true, 120).candidates.empty());
}

TEST_CASE(
    "postprocessor bounds pending storage and reuses its reserved buffers",
    "[postprocess][memory]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max             = 16;
    cfg.max_candidates         = 4;
    cfg.max_pending_candidates = 1;
    cfg.cand_sep_dm            = 0;
    cfg.cand_sep_dm_smear      = 0.0F;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
    const auto reserved = plan.memory_usage();
    CHECK(reserved <=
          frost::search::CandidatePostprocessPlan::estimate_memory(cfg));
    std::vector<dmt::RawCandidate> raw{peak(), peak()};
    raw[1].dm_idx = 100;
    CHECK_THROWS_WITH(plan.execute(view(raw), 110, false, 100),
                      "Pending candidate capacity exceeded; increase "
                      "max_pending_candidates or reduce candidate production "
                      "(for a bright periodic source, a longer nsamps_gulp or "
                      "cluster_mode seeded); max_pending_candidates = 0 means "
                      "max_candidates, at most 1048576");
    CHECK(plan.memory_usage() == reserved);
    frost::search::CandidatePostprocessPlan bounded(cfg, {8, 0.001, 1.0});
    raw.resize(1);
    bounded.execute(view(raw), 110, false, 110);
    bounded.execute({}, 200, true, 200);
    CHECK(bounded.memory_usage() == reserved);
}

TEST_CASE(
    "postprocessor retains weaker cluster members that bridge later gulps",
    "[postprocess][streaming][robust]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max             = 16;
    cfg.cand_sep_time          = 1;
    cfg.cand_sep_dm_smear      = 0;
    cfg.max_pending_candidates = 4;
    for (const frost::SizeType read : {120U, 140U}) {
        // At read=140 the winning excursion is already older than the
        // watermark, but its weaker member can still meet a future peak.
        frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
        auto strong         = peak();
        strong.width        = 16;
        strong.snr          = 20;
        auto bridge         = strong;
        bridge.snr          = 10;
        bridge.peak_sample  = 115;
        bridge.begin_sample = 114;
        bridge.end_sample   = 116;
        const std::vector<dmt::RawCandidate> first{strong, bridge};
        const auto pending = plan.execute(view(first), read, false, read);
        CHECK(pending.candidates.empty());
        CHECK(pending.pending_candidates == 2);
        auto later         = bridge;
        later.snr          = 9;
        later.peak_sample  = 130;
        later.begin_sample = 129;
        later.end_sample   = 131;
        // The engine may close this excursion in a later call even though
        // its peak refers to previously read input.
        const std::vector<dmt::RawCandidate> last{later};
        const auto result = plan.execute(view(last), 200, true, 200);
        REQUIRE(result.candidates.size() == 1);
        CHECK(result.candidates[0].samp_idx == 100);
        CHECK(result.candidates[0].snr == 20);
        CHECK(result.candidates[0].members == 3);
        CHECK(result.candidates[0].begin == 99);
        CHECK(result.candidates[0].end == 101);
        CHECK(result.pending_candidates == 0);
    }
}

TEST_CASE(
    "postprocessor carries members of seeded DM-wing groups independently",
    "[postprocess][streaming][robust]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max             = 16;
    cfg.cand_sep_time          = 1;
    cfg.cand_sep_dm_smear      = 3;
    cfg.max_pending_candidates = 4;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
    auto strong         = peak();
    strong.f_low_mhz    = 1000;
    strong.f_high_mhz   = 1500;
    strong.dm           = 30;
    strong.dm_idx       = 10;
    strong.snr          = 50;
    auto bridge         = strong;
    bridge.dm           = 20;
    bridge.dm_idx       = 0;
    bridge.snr          = 10;
    bridge.peak_sample  = 104;
    bridge.begin_sample = 103;
    bridge.end_sample   = 105;
    auto old            = strong;
    old.peak_sample = old.begin_sample = old.end_sample = 0;
    old.snr                                             = 8;
    old.dm_idx                                          = 100;
    old.dm                                              = 100;
    const std::vector<dmt::RawCandidate> first{strong, bridge, old};
    const auto pending = plan.execute(view(first), 136, false, 136);
    REQUIRE(pending.candidates.size() == 1);
    CHECK(pending.candidates[0].samp_idx == 0);
    CHECK(pending.pending_candidates == 2);
    auto later         = bridge;
    later.snr          = 9;
    later.peak_sample  = 108;
    later.begin_sample = 107;
    later.end_sample   = 109;
    const std::vector<dmt::RawCandidate> last{later};
    const auto result = plan.execute(view(last), 200, true, 200);
    REQUIRE(result.candidates.size() == 1);
    CHECK(result.candidates[0].samp_idx == 100);
    CHECK(result.candidates[0].dm == 30);
    CHECK(result.candidates[0].snr == 50);
    CHECK(result.candidates[0].members == 3);
    CHECK(result.pending_candidates == 0);
}

TEST_CASE(
    "pending capacity counts retained cluster members rather than winners",
    "[postprocess][streaming][memory]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max             = 16;
    cfg.cand_sep_dm_smear      = 0;
    cfg.max_pending_candidates = 1;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
    auto first         = peak();
    auto second        = first;
    second.peak_sample = 101;
    second.end_sample  = 102;
    const std::vector<dmt::RawCandidate> raw{first, second};
    CHECK_THROWS_WITH(plan.execute(view(raw), 110, false, 100),
                      "Pending candidate capacity exceeded; increase "
                      "max_pending_candidates or reduce candidate production "
                      "(for a bright periodic source, a longer nsamps_gulp or "
                      "cluster_mode seeded); max_pending_candidates = 0 means "
                      "max_candidates, at most 1048576");
}

TEST_CASE("postprocessor rejects nonfinite or degenerate observing geometry",
          "[postprocess][contracts]") {
    const frost::config::SearchConfig cfg;
    const double nan = std::bit_cast<double>(std::uint64_t{0x7ff8000000000000});
    const double infinity =
        std::bit_cast<double>(std::uint64_t{0x7ff0000000000000});
    for (const auto invalid : {0.0, -1.0, infinity, nan}) {
        CHECK_THROWS_AS(
            (frost::search::CandidatePostprocessPlan(cfg, {8, invalid, 1})),
            std::invalid_argument);
    }
    for (const auto invalid : {0.0, infinity, nan}) {
        CHECK_THROWS_AS(
            (frost::search::CandidatePostprocessPlan(cfg, {8, 0.001, invalid})),
            std::invalid_argument);
    }
}

TEST_CASE("postprocessor rejects malformed excursions and foreign beams",
          "[postprocess][contracts]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max   = 16;
    cfg.cluster_mode = frost::search::ClusterMode::kOff;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1});
    auto bad = peak();
    SECTION("foreign beam") { bad.beam_idx = 1; }
    SECTION("zero width") { bad.width = 0; }
    SECTION("width beyond planned maximum") { bad.width = 17; }
    SECTION("begin after peak") { bad.begin_sample = 101; }
    SECTION("end before peak") { bad.end_sample = 99; }
    const std::vector<dmt::RawCandidate> invalid{bad};
    CHECK_THROWS_AS(plan.execute(view(invalid), 200, false, 200),
                    std::invalid_argument);
    const std::vector<dmt::RawCandidate> valid{peak()};
    const auto result = plan.execute(view(valid), 200, false, 200);
    REQUIRE(result.candidates.size() == 1);
    CHECK(result.candidates[0].samp_idx == 100);
}

TEST_CASE("postprocessor releases groups at the engine candidate frontier",
          "[postprocess][streaming]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max        = 16;
    cfg.cand_sep_time     = 1;
    cfg.cand_sep_dm_smear = 0;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});
    const std::vector<dmt::RawCandidate> raw{peak()};
    // Input has advanced far past the peak, but an excursion that began
    // at sample 90 is still open: a later peak could join this group.
    auto held = plan.execute(view(raw), 100'000, false, 90);
    CHECK(held.candidates.empty());
    CHECK(held.pending_candidates == 1);
    // Still within (cand_sep_time + 1) * boxcar_max = 32 of the frontier.
    held = plan.execute({}, 100'000, false, 101 + 32);
    CHECK(held.candidates.empty());
    CHECK(held.pending_candidates == 1);
    // Once the frontier passes that reach the group is final.
    const auto released = plan.execute({}, 100'000, false, 101 + 33);
    REQUIRE(released.candidates.size() == 1);
    CHECK(released.candidates[0].samp_idx == 100);
    CHECK(released.pending_candidates == 0);
}

TEST_CASE("sub-band dedup merges a narrow row with a wide row of a later call",
          "[postprocess][streaming][subband]") {
    // A narrow band is timed at its own bottom edge, so the wide band
    // reports the same pulse later by the delay between the edges
    // (about 203 samples here) and often in the next call.
    frost::config::SearchConfig cfg;
    cfg.boxcar_max     = 16;
    cfg.cand_sep_time  = 1;
    cfg.subband_levels = 1;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0, 1000.0});
    auto narrow          = peak();
    narrow.peak_sample   = 1000;
    narrow.begin_sample  = 999;
    narrow.end_sample    = 1001;
    narrow.dm            = 100.0F;
    narrow.chan_begin    = 4;
    narrow.chan_end      = 8;
    narrow.f_low_mhz     = 1400.0F;
    narrow.f_high_mhz    = 1600.0F;
    narrow.subband_level = 1;
    narrow.subband_idx   = 1;
    auto wide            = narrow;
    wide.peak_sample     = 1203;
    wide.begin_sample    = 1202;
    wide.end_sample      = 1204;
    wide.chan_begin      = 0;
    wide.f_low_mhz       = 1000.0F;
    wide.subband_level   = 0;
    wide.subband_idx     = 0;
    // Pass 1 has finished with the narrow row, but the wide row of the
    // same pulse can still come.
    auto first = plan.execute(view({narrow}), 1100, false, 1100);
    CHECK(first.candidates.empty());
    CHECK(first.pending_candidates == 1);
    auto second = plan.execute(view({wide}), 5000, false, 5000);
    REQUIRE(second.candidates.size() == 1);
    CHECK(second.candidates[0].samp_idx == 1203);
    CHECK(second.candidates[0].chan_begin == 0);
    CHECK(second.candidates[0].members == 2);
    CHECK(second.pending_candidates == 0);
}

TEST_CASE("sub-band dedup releases a narrow row no wider row can join",
          "[postprocess][streaming][subband]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max     = 16;
    cfg.cand_sep_time  = 1;
    cfg.subband_levels = 1;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0, 1000.0});
    auto narrow          = peak();
    narrow.dm            = 100.0F;
    narrow.chan_begin    = 4;
    narrow.chan_end      = 8;
    narrow.f_low_mhz     = 1400.0F;
    narrow.f_high_mhz    = 1600.0F;
    narrow.subband_level = 1;
    narrow.subband_idx   = 1;
    // The frontier is past the delay to the bottom edge plus the window.
    const auto released = plan.execute(view({narrow}), 2000, false, 2000);
    REQUIRE(released.candidates.size() == 1);
    CHECK(released.pending_candidates == 0);
    CHECK_THROWS(frost::search::CandidatePostprocessPlan(cfg, {8, 0.001, 1.0}));
}

TEST_CASE("sub-band dedup holds a narrow top band no longer than the search's "
          "own DM range needs",
          "[postprocess][streaming][subband][cutout]") {
    // Parkes UWL at sub-band depth 4: the top band is 208 MHz wide at
    // 3.8 GHz, where one boxcar of smearing spans tens of thousands of DM
    // units. No row lies above the search's dm_max, so none can arrive later
    // than the delay there.
    constexpr double kTsamp  = 64.0e-6;
    constexpr double kBottom = 704.0;
    constexpr double kDmMax  = 1100.0;
    constexpr float kLow     = 3824.0F;
    frost::config::SearchConfig cfg;
    cfg.boxcar_max       = 128;
    cfg.subband_levels   = 4;
    auto narrow          = peak();
    narrow.dm            = 1000.0F;
    narrow.chan_begin    = 6240;
    narrow.chan_end      = 6656;
    narrow.f_low_mhz     = kLow;
    narrow.f_high_mhz    = 4032.0F;
    narrow.subband_level = 4;
    narrow.subband_idx   = 15;
    // The delay at dm_max from the cold-plasma law, and the time window.
    const double delay = 4149.377593 * kDmMax *
                         ((1.0 / (kBottom * kBottom)) -
                          (1.0 / (static_cast<double>(kLow) * kLow))) /
                         kTsamp;
    const auto needed  = static_cast<frost::SizeType>(
        100.0 + delay + static_cast<double>(cfg.cand_sep_time * 128));
    const auto released_at = [&](double dm_max, frost::SizeType frontier) {
        frost::search::CandidatePostprocessLayout layout{6656, kTsamp, 0.5,
                                                         kBottom};
        layout.dm_max = dm_max;
        frost::search::CandidatePostprocessPlan plan(cfg, layout);
        return plan.execute(view({narrow}), frontier, false, frontier)
            .candidates.size();
    };
    CHECK(released_at(kDmMax, needed - 64) == 0); // a wide row may still come
    CHECK(released_at(kDmMax, needed + 64) == 1);
    // Without the bound the row waits for a DM no trial has.
    CHECK(released_at(0.0, needed + 64) == 0);
    CHECK_THROWS(released_at(-1.0, needed));
}

TEST_CASE("the post-processing estimate covers what the plan reserves",
          "[postprocess][memory]") {
    frost::config::SearchConfig cfg;
    cfg.max_candidates = 100'000;
    for (const frost::SizeType levels : {0, 4}) {
        cfg.subband_levels = levels;
        const frost::search::CandidatePostprocessPlan plan(
            cfg, {8, 0.001, 1.0, 1000.0});
        CHECK(plan.memory_usage() <=
              frost::search::CandidatePostprocessPlan::estimate_memory(cfg));
    }
}

namespace {
// Raw detections of a dispersed pulse train with DM wings on one band
// (1076-1690 MHz, 455.625 us; 0.214 pc cm^-3 per sample of band delay),
// in the order an engine could report them, plus scattered noise.
std::vector<dmt::RawCandidate> raw_train() {
    constexpr double kStep = 0.2139;
    std::vector<dmt::RawCandidate> out;
    unsigned state  = 777U;
    const auto next = [&state](unsigned mod) {
        state = (state * 1664525U) + 1013904223U;
        return (state >> 8U) % mod;
    };
    const auto add = [&](frost::SizeType t, float dm, float snr,
                         frost::SizeType width) {
        auto r         = peak();
        r.peak_sample  = t;
        r.begin_sample = t - std::min<frost::SizeType>(t, width / 2);
        r.end_sample   = t + width / 2;
        r.dm           = dm;
        r.dm_idx       = static_cast<std::uint32_t>(dm / 0.67F);
        r.snr          = snr;
        r.width        = width;
        r.filter_idx   = static_cast<std::uint32_t>(std::countr_zero(width));
        r.chan_begin   = 0;
        r.chan_end     = 8;
        r.f_low_mhz    = 1076.0F;
        r.f_high_mhz   = 1690.0F;
        out.push_back(r);
    };
    for (frost::SizeType k = 0; k < 12; ++k) {
        const frost::SizeType t0 = 3000 + (k * 1000);
        const float bright       = 200.0F + static_cast<float>(next(150));
        add(t0, 478.5F, bright, 32);
        for (int j = 0; j < 40; ++j) {
            const double d     = static_cast<double>(next(400)) - 200.0;
            const double sweep = d / kStep;
            const double frac  = static_cast<double>(next(100)) / 100.0;
            const auto snr     = static_cast<float>(
                static_cast<double>(bright) *
                std::sqrt(32.0 / (32.0 + std::abs(sweep))) *
                (0.5 + (static_cast<double>(next(100)) / 100.0)));
            add(static_cast<frost::SizeType>(static_cast<double>(t0) +
                                             (frac * sweep)),
                static_cast<float>(478.5 + d), std::max(snr, 6.1F),
                frost::SizeType{1} << (4 + next(4)));
        }
    }
    for (int j = 0; j < 200; ++j) {
        add(500 + next(14000), static_cast<float>(next(1000)),
            6.0F + static_cast<float>(next(60)) / 10.0F,
            frost::SizeType{1} << next(8));
    }
    return out;
}
} // namespace

TEST_CASE("seeded clustering gives the same rows in any call split",
          "[postprocess][streaming][robust]") {
    // Calls end at engine frontiers; a detection is reported in the first
    // call whose frontier passed its excursion's start.
    const auto raw = raw_train();
    frost::config::SearchConfig cfg;
    cfg.boxcar_max     = 128;
    cfg.cluster_mode   = frost::search::ClusterMode::kSeeded;
    cfg.max_candidates = 1U << 16U;
    const frost::search::CandidatePostprocessLayout layout{8, 455.625e-6, 1.0};
    const auto run = [&](const std::vector<frost::SizeType>& frontiers) {
        frost::search::CandidatePostprocessPlan plan(cfg, layout);
        std::vector<std::uint8_t> sent(raw.size(), 0);
        std::vector<frost::search::Giant> rows;
        for (const auto f : frontiers) {
            std::vector<dmt::RawCandidate> call;
            for (std::size_t i = 0; i < raw.size(); ++i) {
                if (sent[i] == 0 && raw[i].begin_sample < f) {
                    call.push_back(raw[i]);
                    sent[i] = 1;
                }
            }
            const bool final = f == frontiers.back();
            const auto r     = plan.execute(view(call), 20'000, final, f);
            rows.insert(rows.end(), r.candidates.begin(), r.candidates.end());
        }
        std::ranges::sort(rows, [](const auto& a, const auto& b) {
            return std::tie(a.samp_idx, a.dm_idx, a.filter_idx) <
                   std::tie(b.samp_idx, b.dm_idx, b.filter_idx);
        });
        return rows;
    };
    const auto one = run({20'000});
    REQUIRE(one.size() >= 12);
    for (const auto& split :
         {std::vector<frost::SizeType>{4000, 8000, 12000, 20'000},
          std::vector<frost::SizeType>{2500, 3100, 5200, 9000, 9100, 20'000},
          std::vector<frost::SizeType>{7777, 20'000}}) {
        const auto rows = run(split);
        REQUIRE(rows.size() == one.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            CHECK(rows[i].samp_idx == one[i].samp_idx);
            CHECK(rows[i].dm_idx == one[i].dm_idx);
            CHECK(rows[i].members == one[i].members);
            CHECK(rows[i].snr == one[i].snr);
        }
    }
}

TEST_CASE("parallel per-plane clustering matches single-threaded output",
          "[postprocess][streaming]") {
    const auto base = raw_train();
    std::vector<dmt::RawCandidate> multi_plane;
    const std::vector<std::tuple<std::uint8_t, std::uint32_t, std::uint32_t,
                                 std::uint32_t, float, float>>
        planes = {
            {0, 0, 0, 16, 1000.0F, 1400.0F}, {1, 0, 0, 8, 1000.0F, 1200.0F},
            {1, 1, 8, 16, 1200.0F, 1400.0F}, {1, 2, 4, 12, 1100.0F, 1300.0F},
            {2, 0, 0, 4, 1000.0F, 1100.0F},  {2, 1, 4, 8, 1100.0F, 1200.0F},
    };
    for (const auto& [lvl, idx, cb, ce, flo, fhi] : planes) {
        for (auto c : base) {
            c.subband_level = lvl;
            c.subband_idx   = idx;
            c.chan_begin    = cb;
            c.chan_end      = ce;
            c.f_low_mhz     = flo;
            c.f_high_mhz    = fhi;
            multi_plane.push_back(c);
        }
    }
    const frost::search::CandidatePostprocessLayout layout{16, 455.625e-6, 25.0,
                                                           1000.0};
    for (const auto mode : {frost::search::ClusterMode::kChain,
                            frost::search::ClusterMode::kSeeded}) {
        frost::config::SearchConfig cfg;
        cfg.boxcar_max     = 128;
        cfg.subband_levels = 2;
        cfg.cluster_mode   = mode;
        cfg.max_candidates = 1U << 16U;

        const auto run_with = [&](int threads) {
            const frost::test::RestoreThreads restore;
            omp_set_num_threads(threads);
            std::vector<frost::search::Giant> rows;
            frost::search::CandidatePostprocessPlan plan(cfg, layout);
            std::vector<std::uint8_t> sent(multi_plane.size(), 0);
            for (const frost::SizeType f : {4000U, 8000U, 12000U, 20000U}) {
                std::vector<dmt::RawCandidate> call;
                for (std::size_t i = 0; i < multi_plane.size(); ++i) {
                    if (sent[i] == 0 && multi_plane[i].begin_sample < f) {
                        call.push_back(multi_plane[i]);
                        sent[i] = 1;
                    }
                }
                const auto r = plan.execute(view(call), 20000, f == 20000U, f);
                rows.insert(rows.end(), r.candidates.begin(),
                            r.candidates.end());
            }
            return rows;
        };

        const auto single   = run_with(1);
        const auto parallel = run_with(2);
        REQUIRE_FALSE(single.empty());
        REQUIRE(parallel.size() == single.size());
        for (std::size_t i = 0; i < single.size(); ++i) {
            CHECK(parallel[i].snr == single[i].snr);
            CHECK(parallel[i].samp_idx == single[i].samp_idx);
            CHECK(parallel[i].dm_idx == single[i].dm_idx);
            CHECK(parallel[i].filter_idx == single[i].filter_idx);
            CHECK(parallel[i].members == single[i].members);
            CHECK(parallel[i].chan_begin == single[i].chan_begin);
            CHECK(parallel[i].chan_end == single[i].chan_end);
            CHECK(parallel[i].best_snr() == single[i].best_snr());
            CHECK(parallel[i].n_extents == single[i].n_extents);
        }
    }
}

TEST_CASE("post-processing skips heavily-masked sub-band slivers but keeps "
          "full band",
          "[postprocess][subband]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max     = 16;
    cfg.subband_levels = 1;
    frost::search::CandidatePostprocessPlan plan(cfg, {16, 0.001, 1.0, 1000.0});

    // 13 of 16 channels masked: full band has 18.75% active (kept because
    // level 0 is never suppressed); lower half [0, 8) has 1/8 = 12.5% active
    // (< 25%, dropped); upper half [8, 16) has 2/8 = 25% active (kept).
    std::vector<uint8_t> mask(16, 0);
    mask[0] = 1;
    mask[8] = 1;
    mask[9] = 1;

    auto full          = peak();
    full.peak_sample   = 200;
    full.begin_sample  = 200;
    full.end_sample    = 200;
    full.chan_begin    = 0;
    full.chan_end      = 16;
    full.f_low_mhz     = 1000.0F;
    full.f_high_mhz    = 1016.0F;
    full.subband_level = 0;
    full.subband_idx   = 0;

    auto sliver          = full;
    sliver.peak_sample   = 800;
    sliver.begin_sample  = 800;
    sliver.end_sample    = 800;
    sliver.chan_begin    = 0;
    sliver.chan_end      = 8;
    sliver.f_high_mhz    = 1008.0F;
    sliver.subband_level = 1;
    sliver.subband_idx   = 0;

    auto kept_sub          = full;
    kept_sub.peak_sample   = 1400;
    kept_sub.begin_sample  = 1400;
    kept_sub.end_sample    = 1400;
    kept_sub.chan_begin    = 8;
    kept_sub.chan_end      = 16;
    kept_sub.f_low_mhz     = 1008.0F;
    kept_sub.f_high_mhz    = 1016.0F;
    kept_sub.subband_level = 1;
    kept_sub.subband_idx   = 1;

    const auto out =
        plan.execute(view({full, sliver, kept_sub}), 2000, true, 2000, mask);
    REQUIRE(out.candidates.size() == 2);
    CHECK(out.candidates[0].samp_idx == 200);
    CHECK(out.candidates[1].samp_idx == 1400);

    std::vector<uint8_t> bad_mask(8, 1);
    CHECK_THROWS_AS(plan.execute(view({full}), 2000, true, 2000, bad_mask),
                    std::invalid_argument);
}

TEST_CASE("Pass-1 clustering rescues a narrow burst inside a broad cluster",
          "[postprocess][clustering]") {
    frost::config::SearchConfig cfg;
    cfg.boxcar_max        = 512;
    cfg.cand_sep_filter   = 6;
    cfg.cand_sep_dm_smear = 0.0F;
    frost::search::CandidatePostprocessPlan plan(cfg, {8, 0.001, 1.0});

    // Broad RFI cluster winner (w=512, S/N=25) plus a narrow burst
    // (w=8, S/N=18) at the same time; 2 * 25 * sqrt(8/512) + 3 = 9.25 < 18.
    auto broad         = peak();
    broad.peak_sample  = 1000;
    broad.begin_sample = 900;
    broad.end_sample   = 1100;
    broad.width        = 512;
    broad.filter_idx   = 9;
    broad.snr          = 25.0F;
    auto narrow        = broad;
    narrow.width       = 8;
    narrow.filter_idx  = 3;
    narrow.snr         = 18.0F;
    auto narrow_nbr    = narrow;
    narrow_nbr.dm_idx  = 1;
    narrow_nbr.snr     = 12.0F;
    // A weak narrow response explained by the broad winner (S/N=7 < 9.25)
    // does not trigger a separate rescue.
    auto weak_narrow = narrow;
    weak_narrow.snr  = 7.0F;

    const auto rescued =
        plan.execute(view({broad, narrow, narrow_nbr}), 2000, true, 2000)
            .candidates;
    REQUIRE(rescued.size() == 2);
    CHECK(rescued[0].snr == 25.0F);
    CHECK(rescued[0].filter_width == 512);
    CHECK(rescued[0].members == 3);
    CHECK(rescued[1].snr == 18.0F);
    CHECK(rescued[1].filter_width == 8);
    CHECK(rescued[1].members == 2);

    const auto no_rescue =
        plan.execute(view({broad, weak_narrow}), 2000, true, 2000).candidates;
    REQUIRE(no_rescue.size() == 1);
    CHECK(no_rescue[0].snr == 25.0F);
}
