#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>
#include <frost/search/clustering.hpp>
#include <frost/search/subband_dedup.hpp>

using frost::SizeType;
using frost::search::ClusterLabelPlan;
using frost::search::ClusterMode;
using frost::search::ClusterTolerances;
using frost::search::Giant;

namespace {
Giant make_giant(float snr,
                 SizeType samp_idx,
                 SizeType filter_idx,
                 SizeType dm_idx) {
    Giant g;
    g.snr        = snr;
    g.samp_idx   = samp_idx;
    g.filter_idx = filter_idx;
    g.dm_idx     = dm_idx;
    return g;
}
} // namespace

TEST_CASE("ClusterLabelPlan groups directly coincident candidates under "
          "one label",
          "[clustering]") {
    std::vector<Giant> cands = {
        make_giant(5.0F, 1000, 0, 10),
        make_giant(8.0F, 1002, 0, 11), // close in time/filter/dm to [0]
        make_giant(6.0F, 5000, 0, 10), // far away -> separate cluster
    };

    ClusterLabelPlan plan;
    const ClusterTolerances tol{/*time_tol=*/5, /*filter_tol=*/1, /*dm_tol=*/2};
    const auto labels = plan.execute(cands, tol);

    REQUIRE(labels.size() == 3);
    CHECK(labels[0] == labels[1]);
    CHECK(labels[0] != labels[2]);
}

TEST_CASE("ClusterLabelPlan transitively merges a chain of coincident "
          "candidates",
          "[clustering]") {
    // a-b coincident, b-c coincident, but a-c alone would not be within
    // tolerance -- clustering must still put all three in one group.
    std::vector<Giant> cands = {
        make_giant(5.0F, 1000, 0, 10),
        make_giant(6.0F, 1004, 0, 11),
        make_giant(7.0F, 1008, 0, 12),
    };
    ClusterLabelPlan plan;
    const ClusterTolerances tol{/*time_tol=*/4, /*filter_tol=*/1, /*dm_tol=*/1};
    const auto labels = plan.execute(cands, tol);

    REQUIRE(labels.size() == 3);
    CHECK(labels[0] == labels[1]);
    CHECK(labels[1] == labels[2]);
}

TEST_CASE("ClusterLabelPlan gives every candidate its own label when none "
          "are coincident",
          "[clustering]") {
    std::vector<Giant> cands = {
        make_giant(5.0F, 0, 0, 0),
        make_giant(5.0F, 10000, 0, 0),
        make_giant(5.0F, 20000, 0, 0),
    };
    ClusterLabelPlan plan;
    const ClusterTolerances tol{2, 1, 1};
    const auto labels = plan.execute(cands, tol);

    CHECK(labels[0] != labels[1]);
    CHECK(labels[0] != labels[2]);
    CHECK(labels[1] != labels[2]);
}

TEST_CASE("ClusterLabelPlan keeps different channel extents apart",
          "[clustering]") {
    auto full       = make_giant(8.0F, 1000, 0, 10);
    auto sub        = make_giant(7.0F, 1001, 0, 10);
    full.chan_begin = 0;
    full.chan_end   = 15;
    sub.chan_begin  = 0;
    sub.chan_end    = 3;

    ClusterLabelPlan plan;
    const ClusterTolerances tol{/*time_tol=*/5, /*filter_tol=*/1, /*dm_tol=*/2};
    const auto labels = plan.execute(std::vector<Giant>{full, sub}, tol);
    REQUIRE(labels.size() == 2);
    CHECK(labels[0] != labels[1]);
}

TEST_CASE("ClusterLabelPlan handles an empty candidate list", "[clustering]") {
    ClusterLabelPlan plan;
    const auto labels = plan.execute({}, ClusterTolerances{1, 1, 1});
    CHECK(labels.empty());
}

namespace {

// J0540-like plane: 704-4032 MHz at 512 us on 338 DM trials over 0-250, so
// a trial is 0.74 DM while one sample of band delay is 0.063 DM.
Giant uwl_giant(float snr, SizeType samp_idx, SizeType dm_idx) {
    Giant g;
    g.snr          = snr;
    g.samp_idx     = samp_idx;
    g.filter_idx   = 5;
    g.filter_width = 32;
    g.dm_idx       = dm_idx;
    g.dm           = static_cast<float>(dm_idx) * 250.0F / 337.0F;
    g.f_low        = 704.0F;
    g.f_high       = 4032.0F;
    g.chan_begin   = 0;
    g.chan_end     = 6655;
    return g;
}

} // namespace

TEST_CASE("ClusterLabelPlan does not let a long DM chain swallow a distant "
          "strong pulse",
          "[clustering][robust]") {
    // The default cand_sep_dm of 200 trials spans most of the 338-trial
    // list. 150 weak width-32 giants at adjacent trials chain together;
    // a strong pulse 150 trials away (110 DM) is a different event.
    std::vector<Giant> cands;
    for (SizeType d = 0; d < 150; ++d) {
        cands.push_back(uwl_giant(6.5F, 5000 + (d % 5), d));
    }
    cands.push_back(uwl_giant(30.0F, 5000, 300));

    ClusterLabelPlan plan;
    ClusterTolerances physical{3, 3, 200, /*dm_smear=*/3.0, 512.0e-6};
    const auto labels = plan.execute(cands, physical);
    for (SizeType i = 1; i < 150; ++i) {
        CHECK(labels[i] == labels[0]); // the weak chain is still one cluster
    }
    CHECK(labels[150] != labels[0]);

    // The trial-count-only tolerance swallows it.
    ClusterTolerances trials_only{3, 3, 200};
    const auto by_trials = plan.execute(cands, trials_only);
    CHECK(by_trials[150] == by_trials[0]);
}

TEST_CASE("Physical DM tolerance keeps neighbours and drops distant trials",
          "[clustering]") {
    ClusterTolerances tol{3, 3, 200, 3.0, 512.0e-6};
    const auto base = uwl_giant(10.0F, 5000, 100);
    // 3 x 32 x 0.063 = 6.05 DM, about 8 trials.
    CHECK(frost::search::are_coincident(base, uwl_giant(9.0F, 5000, 101), tol));
    CHECK(frost::search::are_coincident(base, uwl_giant(9.0F, 5000, 106), tol));
    CHECK_FALSE(
        frost::search::are_coincident(base, uwl_giant(9.0F, 5000, 130), tol));
    // Adjacent trials stay neighbours even for a 1-sample boxcar whose
    // physical tolerance is smaller than the trial spacing.
    auto narrow_a         = uwl_giant(10.0F, 5000, 100);
    auto narrow_b         = uwl_giant(9.0F, 5000, 101);
    narrow_a.filter_width = narrow_b.filter_width = 1;
    narrow_a.filter_idx = narrow_b.filter_idx = 0;
    CHECK(frost::search::are_coincident(narrow_a, narrow_b, tol));
}

TEST_CASE("ClusterLabelPlan time-sorted sweep equals the pairwise partition",
          "[clustering][robust]") {
    // The sweep must give exactly the labels of the O(N^2) union-find.
    std::vector<Giant> cands;
    unsigned state  = 12345U;
    const auto next = [&state](unsigned mod) {
        state = (state * 1664525U) + 1013904223U;
        return (state >> 8U) % mod;
    };
    for (int i = 0; i < 1500; ++i) {
        Giant g        = uwl_giant(6.0F + static_cast<float>(next(400)) / 10.0F,
                                   next(20000), next(338));
        g.filter_idx   = next(6);
        g.filter_width = SizeType{1} << g.filter_idx;
        g.chan_end     = (next(3) == 0) ? 3327 : 6655;
        cands.push_back(g);
    }
    for (const auto& tol :
         {ClusterTolerances{3, 3, 200}, ClusterTolerances{3, 3, 10},
          ClusterTolerances{3, 3, 200, 8.0, 512.0e-6}}) {
        // Reference: the pairwise union-find.
        const auto n = cands.size();
        std::vector<SizeType> parent(n);
        for (SizeType i = 0; i < n; ++i) {
            parent[i] = i;
        }
        const auto root = [&](SizeType x) {
            while (parent[x] != x) {
                x = parent[x];
            }
            return x;
        };
        for (SizeType i = 0; i < n; ++i) {
            for (SizeType j = i + 1; j < n; ++j) {
                if (frost::search::are_coincident(cands[i], cands[j], tol)) {
                    const SizeType a = root(i);
                    const SizeType b = root(j);
                    if (a != b) {
                        parent[std::max(a, b)] = std::min(a, b);
                    }
                }
            }
        }
        const auto labels = ClusterLabelPlan{}.execute(cands, tol);
        for (SizeType i = 0; i < n; ++i) {
            REQUIRE(labels[i] == root(i));
        }
    }
}

TEST_CASE("Seeded clustering is bounded by the brightest member and does "
          "not chain",
          "[clustering]") {
    // Four giants at 0.7 DM spacing in time-DM space. Chained, they form one
    // cluster; seeded by S/N, the bright middle one claims only what lies
    // within its own tolerance (here two trials).
    std::vector<Giant> cands = {
        uwl_giant(8.0F, 5000, 100), uwl_giant(20.0F, 5000, 103),
        uwl_giant(7.0F, 5000, 106), uwl_giant(6.5F, 5000, 109)};
    for (auto& g : cands) {
        g.filter_idx   = 0;
        g.filter_width = 1;
    }
    ClusterTolerances tol{3, 3, 200, /*dm_smear=*/10.0, 512.0e-6};
    // 10 x 1 x 0.063 = 0.63 DM < one trial (0.74), so only adjacent trials
    // (none here) merge: every giant is alone.
    const auto none = ClusterLabelPlan{}.execute(cands, tol);
    CHECK(none[0] != none[1]);
    tol.dm_smear = 30.0; // 1.9 DM = 2.5 trials: reaches +-2 trials only
    const auto still =
        ClusterLabelPlan{ClusterMode::kChain}.execute(cands, tol);
    CHECK(still[0] != still[1]);
    // A wider reach links neighbours at 3 trials; chained, all four join,
    // seeded, the bright one claims only its two neighbours.
    tol.dm_smear = 40.0; // 2.5 DM = 3.4 trials
    const auto chain =
        ClusterLabelPlan{ClusterMode::kChain}.execute(cands, tol);
    CHECK(chain[0] == chain[3]);
    const auto seeded =
        ClusterLabelPlan{ClusterMode::kSeeded}.execute(cands, tol);
    CHECK(seeded[0] == 1);
    CHECK(seeded[1] == 1);
    CHECK(seeded[2] == 1);
    CHECK(seeded[3] == 3); // 6 trials from the seed: its own cluster
}

namespace {

// A dispersed pulse train on a CryoPAF-like full band (1076-1690 MHz at
// 455.625 us: one sample of delay across the band is 0.214 pc cm^-3). Each
// pulse (S/N 300, 32 samples) is its first detection; at a DM offset d the
// trial's sweep crosses the pulse somewhere in the band, so its detections
// peak anywhere between the pulse's time and that time plus the delay
// d / step, with the S/N of a pulse smeared over that delay. With a period
// shorter than the wings' delay, the wings of successive pulses meet.
std::vector<Giant> pulse_train(SizeType npulses, SizeType period) {
    const double step =
        frost::search::subband_dm_step(1076.0F, 1690.0F, 455.625e-6F);
    std::vector<Giant> out;
    const auto add = [&](double t, double d, double snr, SizeType width) {
        Giant g;
        g.snr          = static_cast<float>(snr);
        g.samp_idx     = static_cast<SizeType>(t);
        g.filter_width = width;
        g.filter_idx   = width == 128 ? 7 : 5;
        g.dm           = static_cast<float>(478.5 + d);
        g.dm_idx       = static_cast<SizeType>(g.dm / 0.67F);
        g.f_low        = 1076.0F;
        g.f_high       = 1690.0F;
        g.chan_begin   = 0;
        g.chan_end     = 1151;
        out.push_back(g);
    };
    for (SizeType k = 0; k < npulses; ++k) {
        const auto t0 = static_cast<double>(5000 + (k * period));
        add(t0, 0.0, 300.0, 32);
        for (int j = -40; j <= 40; ++j) {
            if (j == 0) {
                continue;
            }
            const double d     = 5.0 * static_cast<double>(j);
            const double delay = d / step;
            const double snr =
                300.0 * std::sqrt(32.0 / (32.0 + std::abs(delay)));
            for (const double frac : {0.0, 0.25, 0.5, 0.75, 1.0}) {
                add(t0 + (frac * delay), d, snr, std::abs(j) > 10 ? 128 : 32);
            }
        }
    }
    return out;
}

} // namespace

TEST_CASE("Seeded clustering keeps the pulses of a bright periodic source "
          "apart",
          "[clustering]") {
    // Five pulses 1000 samples apart, DM wings +-200 pc cm^-3 (a delay of
    // +-935 samples). Chained, the wings link successive pulses into one
    // cluster; seeded, every pulse's peak is a seed (a period is beyond the
    // time tolerance) and no cluster holds two peaks.
    const auto cands         = pulse_train(5, 1000);
    const SizeType per_pulse = cands.size() / 5;
    const ClusterTolerances tol{3, 3, 200, 8.0, 455.625e-6};
    const auto chain =
        ClusterLabelPlan{ClusterMode::kChain}.execute(cands, tol);
    const auto seeded =
        ClusterLabelPlan{ClusterMode::kSeeded}.execute(cands, tol);
    for (SizeType k = 1; k < 5; ++k) {
        CHECK(chain[0] == chain[k * per_pulse]);
    }
    for (SizeType k = 0; k < 5; ++k) {
        const SizeType peak = k * per_pulse; // each pulse's first detection
        CHECK(seeded[peak] == peak);
        // Every seeded cluster is inside one chain cluster: seeding only
        // splits what chaining joins.
        for (SizeType i = 0; i < cands.size(); ++i) {
            if (seeded[i] == seeded[peak]) {
                CHECK(chain[i] == chain[peak]);
            }
        }
    }
}

TEST_CASE("DM-binned clustering matches pairwise oracle on wide DM ranges",
          "[clustering]") {
    // 1200 candidates spanning 9000 DM trials (exercises multi-bin CSR path
    // with tol.dm_tol << dm_span) for both kChain and kSeeded, on one band
    // and on three planes with different bands.
    for (const bool mixed : {false, true}) {
        CAPTURE(mixed);
        std::vector<Giant> cands;
        cands.reserve(1200);
        unsigned state  = 9876543U;
        const auto next = [&state](unsigned mod) {
            state = (state * 1664525U) + 1013904223U;
            return (state >> 8U) % mod;
        };
        for (int i = 0; i < 1200; ++i) {
            Giant g = uwl_giant(6.0F + (static_cast<float>(next(300)) / 10.0F),
                                next(4000), next(9000));
            g.filter_idx   = next(6);
            g.filter_width = SizeType{1} << g.filter_idx;
            if (mixed) {
                // Three planes with their own bands: the per-pair DM step
                // fallback and the plane / channel-extent rejection.
                const unsigned band = next(3);
                g.plane             = band;
                if (band == 1) {
                    g.f_low    = 704.0F;
                    g.f_high   = 2368.0F;
                    g.chan_end = 3327;
                } else if (band == 2) {
                    g.f_low      = 2368.0F;
                    g.chan_begin = 3328;
                }
            }
            cands.push_back(g);
        }
        const std::size_t n = cands.size();
        for (const auto& tol :
             {ClusterTolerances{3, 3, 200}, ClusterTolerances{3, 3, 0},
              ClusterTolerances{3, 3, 120, 8.0, 512.0e-6}}) {
            // Pairwise chain reference.
            std::vector<SizeType> parent(n);
            for (SizeType i = 0; i < n; ++i) {
                parent[i] = i;
            }
            const auto root = [&](SizeType x) {
                while (parent[x] != x) {
                    x = parent[x];
                }
                return x;
            };
            for (SizeType i = 0; i < n; ++i) {
                for (SizeType j = i + 1; j < n; ++j) {
                    if (frost::search::are_coincident(cands[i], cands[j],
                                                      tol)) {
                        const SizeType a = root(i);
                        const SizeType b = root(j);
                        if (a != b) {
                            parent[std::max(a, b)] = std::min(a, b);
                        }
                    }
                }
            }
            const auto chain =
                ClusterLabelPlan{ClusterMode::kChain}.execute(cands, tol);
            for (SizeType i = 0; i < n; ++i) {
                REQUIRE(chain[i] == root(i));
            }

            // Pairwise seeded reference.
            std::vector<SizeType> order(n);
            for (SizeType i = 0; i < n; ++i) {
                order[i] = i;
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](SizeType a, SizeType b) {
                                 return cands[a].snr > cands[b].snr;
                             });
            std::vector<SizeType> ref_seeded(n);
            std::vector<uint8_t> claimed(n, 0);
            for (const SizeType seed : order) {
                if (claimed[seed] != 0) {
                    continue;
                }
                claimed[seed]    = 1;
                ref_seeded[seed] = seed;
                for (SizeType j = 0; j < n; ++j) {
                    if (claimed[j] == 0 && frost::search::are_coincident(
                                               cands[seed], cands[j], tol)) {
                        claimed[j]    = 1;
                        ref_seeded[j] = seed;
                    }
                }
            }
            const auto seeded =
                ClusterLabelPlan{ClusterMode::kSeeded}.execute(cands, tol);
            REQUIRE(seeded == ref_seeded);
        }
    }
}
