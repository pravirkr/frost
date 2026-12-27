#include "lib/internal/baseband_rfi.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <catch2/catch_test_macros.hpp>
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
    std::vector<std::byte> bytes(8 * 4 * 1024);
    psrio::BasebandSource source(psrio::MemoryBaseband(hdr, std::move(bytes)));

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
    const psrio::BasebandSource source(
        psrio::MemoryBaseband(hdr, std::vector<std::byte>(8 * 4 * 1024)));
    frost::config::PipelineConfig cfg;
    cfg.baseband.sideband = frost::config::Sideband::kLower;
    cfg.baseband.tsamp    = 32.0F;
    cfg.dedisp.dm_min     = 30.0F;
    cfg.dedisp.dm_max     = 40.0F;
    cfg.search.boxcar_max = 32;
    const dmt::plans::CohFDMTPlan plan(
        frost::pipeline::make_cohfdmt_config(cfg, source, 0).cfdmt);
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
