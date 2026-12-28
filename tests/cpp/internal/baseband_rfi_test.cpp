#include "lib/internal/baseband_rfi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <dmt/algorithms/baseband_filterbank.hpp>
#include <dmt/common/baseband.hpp>
#include <dmt/common/plans.hpp>
#include <psrio/baseband.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/baseband.hpp>

namespace {

using frost::SizeType;
using frost::pipeline::baseband::kSampleElements;
using frost::pipeline::baseband::VoltageCodec;

dmt::BasebandFormat format(SizeType nbits, bool is_signed, bool msb_first) {
    dmt::BasebandFormat f;
    f.nbits     = nbits;
    f.is_signed = is_signed;
    f.msb_first = msb_first;
    return f;
}

// Eight subbands of 1 MHz, recorded from the top of the band down.
psrio::BasebandSource make_source() {
    psrio::BasebandHeader hdr;
    hdr.npol             = 2;
    hdr.nchan            = 8;
    hdr.nbit             = 8;
    hdr.ndim             = 2;
    hdr.samples_signed   = true;
    hdr.tsamp            = 1.0E-6;
    hdr.fch1             = 403.5;
    hdr.foff             = -1.0;
    hdr.bandwidth        = -8.0;
    hdr.center_frequency = 400.0;
    return psrio::BasebandSource(
        psrio::MemoryBaseband(hdr, std::vector<std::byte>(8 * 4 * 1024)));
}

frost::config::PipelineConfig make_config() {
    frost::config::PipelineConfig cfg;
    cfg.baseband.sideband = frost::config::Sideband::kLower;
    cfg.baseband.tsamp    = 32.0F;
    cfg.dedisp.dm_min     = 30.0F;
    cfg.dedisp.dm_max     = 40.0F;
    cfg.search.boxcar_max = 32;
    return cfg;
}

} // namespace

TEST_CASE("voltage codes round-trip in every packing", "[baseband][rfi]") {
    for (const SizeType nbits : {SizeType{8}, SizeType{4}}) {
        for (const bool is_signed : {true, false}) {
            for (const bool msb : {true, false}) {
                const VoltageCodec codec(format(nbits, is_signed, msb));
                const int half = 1 << (nbits - 1);
                std::array<std::byte, 4> sample{};
                for (int v = -half; v < half; ++v) {
                    for (SizeType e = 0; e < kSampleElements; ++e) {
                        codec.encode(sample.data(), e, static_cast<float>(v));
                        // Neighbouring elements in the byte keep their codes.
                        codec.encode(sample.data(), (e + 1) % kSampleElements,
                                     static_cast<float>(-1));
                        CHECK(codec.decode(sample.data(), e) ==
                              static_cast<float>(v));
                    }
                }
                // Values outside the encoding clip to its ends.
                codec.encode(sample.data(), 0, 1000.0F);
                CHECK(codec.decode(sample.data(), 0) ==
                      static_cast<float>(half - 1));
                codec.encode(sample.data(), 0, -1000.0F);
                CHECK(codec.decode(sample.data(), 0) ==
                      static_cast<float>(-half));
            }
        }
    }
    for (const bool msb : {true, false}) {
        const auto f = format(2, true, msb);
        const VoltageCodec codec(f);
        std::array<std::byte, 1> sample{};
        for (SizeType code = 0; code < 4; ++code) {
            for (SizeType e = 0; e < kSampleElements; ++e) {
                codec.encode(sample.data(), e, f.levels_2bit[code] + 0.2F);
                CHECK(codec.decode(sample.data(), e) == f.levels_2bit[code]);
            }
        }
    }
}

TEST_CASE("GUPPI 8-bit bytes decode as two's complement, real first",
          "[baseband][rfi]") {
    const VoltageCodec codec(format(8, true, false));
    const std::array<std::byte, 4> sample{std::byte{0x05}, std::byte{0xFB},
                                          std::byte{0x80}, std::byte{0x7F}};
    CHECK(codec.decode(sample.data(), 0) == 5.0F);
    CHECK(codec.decode(sample.data(), 1) == -5.0F);
    CHECK(codec.decode(sample.data(), 2) == -128.0F);
    CHECK(codec.decode(sample.data(), 3) == 127.0F);
    // 4-bit, most significant nibble first: 0x3E is (3, -2).
    const VoltageCodec nibbles(format(4, true, true));
    const std::array<std::byte, 2> packed{std::byte{0x3E}, std::byte{0x00}};
    CHECK(nibbles.decode(packed.data(), 0) == 3.0F);
    CHECK(nibbles.decode(packed.data(), 1) == -2.0F);
}

TEST_CASE("RFI view geometry tiles BasebandFilterbank for odd and even n_p",
          "[baseband][rfi]") {
    const auto source = make_source();

    for (const SizeType n_p :
         {SizeType{1}, SizeType{3}, SizeType{5}, SizeType{15}, SizeType{64}}) {
        const auto g =
            frost::pipeline::baseband::BasebandRfi::geometry(source, n_p, 8192);
        dmt::BasebandFilterbankConfig fbc;
        fbc.f_center     = 400.0F;
        fbc.bw_sub       = 1.0F;
        fbc.nsub         = 8;
        fbc.block_nsamps = g.block;
        fbc.n_v          = g.n_v;
        fbc.tscrunch     = g.tscrunch;
        fbc.format.nbits = 8;
        const dmt::algorithms::BasebandFilterbank fb(fbc);
        INFO("n_p " << n_p);
        CHECK(fb.get_output_nsamps() == g.rows);
        CHECK(fb.get_stride_nsamps() == g.stride);
        CHECK(fb.get_hop_nsamps() == g.hop);
    }
    CHECK_THROWS_AS(
        frost::pipeline::baseband::BasebandRfi::geometry(source, 0, 8192),
        std::invalid_argument);
    CHECK_THROWS_AS(
        frost::pipeline::baseband::BasebandRfi::geometry(source, 4097, 8192),
        std::invalid_argument);
}

TEST_CASE("an RFI analysis too short for a view row reports no cleaning",
          "[baseband][rfi]") {
    const auto source = make_source();
    const auto cfg    = make_config();
    const dmt::plans::CohFDMTPlan plan(
        frost::pipeline::baseband::make_cohfdmt_config(cfg, source, 0).cfdmt);
    const std::vector<std::uint64_t> groups{8};
    frost::pipeline::baseband::BasebandRfi rfi(cfg, source, plan, {}, groups,
                                               plan.get_stride_nsamps());
    // Pseudo-random voltages: a constant block has only dead channels.
    std::uint32_t x = 1;
    for (auto& v : rfi.staging(0)) {
        x = (x * 1664525U) + 1013904223U;
        v = static_cast<std::uint8_t>((x >> 24U) % 64U);
    }
    (void)rfi.analyse(0, rfi.view().block, {}, {});
    REQUIRE(rfi.totals().last.nsamps == rfi.view().rows);
    const std::vector<psrio::SampleSpan> gap{{rfi.view().block, 1}};
    const auto spans = rfi.analyse(rfi.view().block, 1, gap, {});
    CHECK(rfi.totals().last.nsamps == 0);
    CHECK(rfi.totals().last.t_bandpass == 0.0);
    // The recorder's gap is still handed back for filling.
    REQUIRE(spans.size() == 1);
    CHECK(spans[0].count == 1);
}

TEST_CASE("a recorder gap in clean data is filled with matching noise",
          "[baseband][rfi]") {
    const auto source     = make_source();
    auto cfg              = make_config();
    cfg.rfi.broad.enabled = false;
    const dmt::plans::CohFDMTPlan plan(
        frost::pipeline::baseband::make_cohfdmt_config(cfg, source, 0).cfdmt);
    const std::vector<std::uint64_t> groups{8};
    frost::pipeline::baseband::BasebandRfi rfi(cfg, source, plan, {}, groups,
                                               plan.get_stride_nsamps());
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0F, 8.0F);
    for (auto& v : rfi.staging(0)) {
        v = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(std::clamp(noise(rng), -127.0F, 127.0F)));
    }
    const std::vector<psrio::SampleSpan> gap{{10, 5}};
    const auto spans = rfi.analyse(0, rfi.view().block, gap, {});
    REQUIRE(rfi.totals().rows_flagged == 0);
    REQUIRE(spans.size() == 1);
    CHECK(rfi.totals().samples_noise == 5);
    CHECK(rfi.totals().stats_s > 0.0);

    std::vector<std::byte> filled(4096 * 4);
    rfi.fill(0, 0, filled.data(), 4096);
    double sum2 = 0.0;
    for (const auto b : filled) {
        const auto v = static_cast<double>(std::to_integer<std::int8_t>(b));
        sum2 += v * v;
    }
    CHECK_THAT(std::sqrt(sum2 / static_cast<double>(filled.size())),
               Catch::Matchers::WithinAbs(8.0, 0.5));
}

TEST_CASE("each search block masks the channels flagged where it reads",
          "[baseband][rfi]") {
    using frost::pipeline::baseband::BasebandRfi;
    const auto source       = make_source();
    auto cfg                = make_config();
    cfg.rfi.broad.enabled   = false;
    cfg.rfi.moments.enabled = true;
    const dmt::plans::CohFDMTPlan plan(
        frost::pipeline::baseband::make_cohfdmt_config(cfg, source, 0).cfdmt);
    const std::vector<std::uint64_t> groups{8};
    BasebandRfi rfi(cfg, source, plan, {}, groups, plan.get_stride_nsamps());
    const auto block = rfi.view().block;
    const auto n_p   = plan.get_n_p();
    CHECK(rfi.memory().host <=
          BasebandRfi::estimate_memory(cfg, source, {}, groups, n_p,
                                       plan.get_stride_nsamps())
              .host);

    // Noise, with recorded subband `loud` pulsing for a quarter of the time.
    std::mt19937 rng(5);
    std::normal_distribution<float> noise(0.0F, 8.0F);
    const auto stage = [&](SizeType loud) {
        auto bytes = rfi.staging(0);
        for (SizeType m = 0; m < 8; ++m) {
            for (SizeType i = 0; i < block * 4; ++i) {
                const bool on = m == loud && (i / 4 / (block / 64)) % 4 == 0;
                const float v = noise(rng) * (on ? 4.0F : 1.0F);
                bytes[(m * block * 4) + i] = static_cast<std::uint8_t>(
                    static_cast<std::int8_t>(std::clamp(v, -127.0F, 127.0F)));
            }
        }
    };
    // Killed channels of recorded subband `m`; the plan runs from the bottom.
    const auto killed = [&](std::span<const std::uint8_t> mask, SizeType m) {
        return std::ranges::count(mask.subspan((7 - m) * n_p, n_p), 0);
    };
    const auto flagged_a_channel = [&] {
        const auto& report = rfi.totals().last;
        return report.chans_masked > report.chans_zapped;
    };
    const std::vector<psrio::SampleSpan> gap{{10, 5}};
    stage(2);
    (void)rfi.analyse(0, block, gap, {});
    REQUIRE(flagged_a_channel());
    stage(5);
    (void)rfi.analyse(rfi.view().stride, block, {}, {});
    REQUIRE(flagged_a_channel());

    // Noise depends on the stream sample alone, not on how it is asked for.
    std::vector<std::byte> whole(64 * 4);
    std::vector<std::byte> parts(64 * 4);
    rfi.fill(3, 1000, whole.data(), 64);
    rfi.fill(3, 1000, parts.data(), 20);
    rfi.fill(3, 1020, parts.data() + (20 * 4), 44);
    CHECK(whole == parts);
    CHECK(std::ranges::count(whole, whole[0]) < 64);

    std::vector<SizeType> offsets(8, 0);
    const auto both = rfi.plan_mask(0, offsets, 2 * block);
    REQUIRE(both.size() == 8 * n_p);
    CHECK(killed(both, 2) > 0);
    CHECK(killed(both, 5) > 0);
    CHECK(killed(both, 3) == 0);
    // Subband 2 reads past its RFI, subband 5 still before its own.
    offsets[2]          = 4 * block;
    const auto too_late = rfi.plan_mask(0, offsets, 100);
    CHECK(too_late.empty());
    // Once every offset has passed an analysis, it is forgotten.
    offsets[2] = 0;
    CHECK(rfi.plan_mask(4 * block, offsets, 100).empty());
    CHECK(rfi.plan_mask(0, offsets, 2 * block).empty());
}
