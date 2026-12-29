// The cutout files against what FETCH and a plain HDF5 reader expect.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <H5Fpublic.h>
#include <H5Tpublic.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <fmt/format.h>
#include <highfive/highfive.hpp>

#include <frost/common/config.hpp>
#include <frost/common/numeric.hpp>
#include <frost/output/cand_writer.hpp>
#include <frost/output/cutout.hpp>
#include <frost/pipeline/input.hpp>

#include "support/cutout_reader.hpp"
#include "support/cutouts.hpp"
#include "support/fake_filterbank.hpp"
#include "support/temp_dir.hpp"

using Catch::Approx;
using frost::SizeType;
using frost::config::CutoutDtype;
using frost::config::CutoutLayout;
using frost::config::PipelineConfig;
using frost::output::CutoutObservation;
using frost::output::CutoutPlan;
using frost::search::Giant;
using frost::test::cutout_candidate;
using frost::test::cutout_waterfall;
using frost::test::CutoutBand;
using frost::test::CutoutBurst;
using frost::test::read_beam_names;
using frost::test::read_beams;
using frost::test::read_column;
using frost::test::read_plane;

namespace {

constexpr CutoutBand kBand{
    .nchans = 128, .fch1 = 1498.0, .foff = -4.0, .tsamp = 1.0e-3};
constexpr SizeType kSamples = 8192;

CutoutObservation observation() {
    CutoutObservation obs;
    obs.fch1      = kBand.fch1;
    obs.foff      = kBand.foff;
    obs.tsamp     = kBand.tsamp;
    obs.nchans    = kBand.nchans;
    obs.telescope = "Effelsberg";
    obs.subbands  = true;
    obs.beams     = {{.id          = 1,
                      .start_mjd   = 58000.25,
                      .source_name = "J1745-2900",
                      .raw_file    = "obs.fil",
                      .src_raj     = 174540.04,
                      .src_dej     = -290028.1}};
    obs.static_mask.assign(kBand.nchans, 0);
    obs.static_mask[3] = 1;
    return obs;
}

// A sub-band burst in the lower half, and a full-band one.
std::vector<CutoutBurst> bursts() {
    return {{.centre    = 2000.0,
             .width     = 8,
             .dm        = 50.0,
             .amplitude = 3.0F,
             .chan_lo   = 0,
             .chan_hi   = 64},
            {.centre = 5000.0, .width = 16, .dm = 120.0, .amplitude = 2.0F}};
}

std::vector<Giant> rows_for(const std::vector<CutoutBurst>& all) {
    std::vector<Giant> out;
    out.reserve(all.size());
    for (const auto& b : all) {
        out.push_back(cutout_candidate(kBand, b, 30.0F));
    }
    return out;
}

// Runs a plan over one block that holds everything.
frost::output::CutoutStats
cut_out(const PipelineConfig& cfg,
        std::span<const Giant> rows,
        bool async                   = true,
        std::vector<uint8_t> mask    = {},
        const CutoutObservation& obs = observation()) {
    CutoutPlan plan(cfg.cutout, obs, "candidates",
                    {.backend = dmt::Backend::kCPU, .nthreads = 1}, async);
    auto ring_cfg        = cfg;
    ring_cfg.nsamps_gulp = kSamples;
    auto ring            = plan.make_ring(ring_cfg, 1000, 0);
    if (mask.empty()) {
        mask.assign(kBand.nchans, 1);
    }
    ring.push(0, kSamples, cutout_waterfall(kBand, kSamples, bursts()), mask);
    plan.execute(ring, rows);
    plan.flush(ring);
    return plan.finish();
}

PipelineConfig config_for(const std::filesystem::path& dir) {
    PipelineConfig cfg;
    cfg.cutout.output_dir = dir.string();
    cfg.dedisp.dm_max     = 200.0F;
    cfg.search.boxcar_max = 64;
    return cfg;
}

} // namespace

TEST_CASE("cutout planes have FETCH's axes and orientation", "[cutout][hdf5]") {
    const auto dir   = frost::test::unique_temp_dir("cutout_axes");
    auto cfg         = config_for(dir);
    cfg.cutout.dtype = GENERATE(CutoutDtype::kFloat32, CutoutDtype::kFloat16);
    const bool async = GENERATE(false, true);
    const auto stats = cut_out(cfg, rows_for(bursts()), async);
    CHECK(stats.written == 2);
    CHECK(stats.files == 1);
    CHECK(frost::test::files_with(dir, ".tmp").empty());
    const HighFive::File file((dir / "candidates_cutouts_0000.h5").string(),
                              HighFive::File::ReadOnly);
    const auto ft   = read_plane(file, "data_freq_time");
    const auto dmt  = read_plane(file, "data_dm_time");
    const auto full = read_plane(file, "data_freq_time_full");
    for (const auto* plane : {&ft, &dmt, &full}) {
        CHECK(plane->dims == std::vector<std::size_t>{2, 256, 256});
        CHECK(std::ranges::all_of(plane->data,
                                  [](float x) { return frost::is_finite(x); }));
    }
    for (SizeType i = 0; i < 2; ++i) {
        // (time, frequency): the pulse is one row; (dm, time): its centre.
        CHECK(frost::test::brightest_row_of(ft, i) == 128);
        CHECK(frost::test::brightest_row_of(full, i) == 128);
        const auto* plane = dmt.row(i);
        const auto peak =
            std::max_element(plane, plane + std::ptrdiff_t{256} * 256) - plane;
        CHECK(std::abs((peak / 256) - 128) <= 6);
        CHECK(std::abs((peak % 256) - 128) <= 1);
    }
    // Frequency falls along the last axis: a burst in the lower half of the
    // band is in the last columns of the full-band plane.
    double high = 0.0;
    double low  = 0.0;
    for (SizeType f = 0; f < 128; ++f) {
        high += full.at(0, 128, f);
        low += full.at(0, 128, 128 + f);
    }
    CHECK(low > 4.0 * std::abs(high));

    const auto data = file.getDataSet("data_freq_time");
    CHECK(data.getDataType().getSize() ==
          (cfg.cutout.dtype == CutoutDtype::kFloat16 ? 2 : 4));
    std::vector<std::string> axes;
    data.getAttribute("DIMENSION_LABELS").read(axes);
    CHECK(axes == std::vector<std::string>{"candidate", "time", "frequency"});
}

TEST_CASE("cutout files carry every candidate column and the observation",
          "[cutout][hdf5]") {
    const auto dir = frost::test::unique_temp_dir("cutout_columns");
    auto rows      = rows_for(bursts());
    // Give the first row a stronger, narrower member.
    rows[0].snr_best        = 41.5F;
    rows[0].n_extents       = 3;
    rows[0].members         = 17;
    rows[0].best_chan_begin = 64;
    rows[0].best_chan_end   = 95;
    rows[0].location_best =
        frost::search::CandidateLocation{.samp_idx     = rows[0].samp_idx - 2,
                                         .dm           = 50.5,
                                         .filter_width = 4,
                                         .f_low        = 1100.0F,
                                         .f_high       = 1228.0F};
    std::vector<uint8_t> mask(kBand.nchans, 1);
    mask[0] = 0; // lowest frequency: the last stored channel
    cut_out(config_for(dir), rows, true, mask);
    const HighFive::File file((dir / "candidates_cutouts_0000.h5").string(),
                              HighFive::File::ReadOnly);

    const auto order = read_column<uint64_t>(file, "source_row_idx");
    REQUIRE(order.size() == 2);
    const auto same = [&]<typename T>(const std::string& name, auto want) {
        INFO(name);
        const auto got = read_column<T>(file, name);
        REQUIRE(got.size() == order.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            CHECK(got[i] == static_cast<T>(want(rows[order[i]])));
        }
    };
    const auto best = [](const Giant& g) { return g.strongest_location(); };
    same.operator()<float>("snr", [](const Giant& g) { return g.snr; });
    same.operator()<float>("snr_best",
                           [](const Giant& g) { return g.best_snr(); });
    same.operator()<uint64_t>("samp_idx",
                              [](const Giant& g) { return g.samp_idx; });
    same.operator()<uint64_t>("samp_idx_best",
                              [&](const Giant& g) { return best(g).samp_idx; });
    same.operator()<double>("time_s", [](const Giant& g) {
        return static_cast<double>(g.samp_idx) * kBand.tsamp;
    });
    same.operator()<double>("time_best_s", [&](const Giant& g) {
        return static_cast<double>(best(g).samp_idx) * kBand.tsamp;
    });
    same.operator()<uint32_t>("filter_idx",
                              [](const Giant& g) { return g.filter_idx; });
    same.operator()<uint32_t>("dm_idx",
                              [](const Giant& g) { return g.dm_idx; });
    same.operator()<double>("dm", [](const Giant& g) { return g.dm; });
    same.operator()<double>("dm_best",
                            [&](const Giant& g) { return best(g).dm; });
    same.operator()<uint32_t>("members",
                              [](const Giant& g) { return g.members; });
    same.operator()<uint64_t>("begin", [](const Giant& g) { return g.begin; });
    same.operator()<uint64_t>("end", [](const Giant& g) { return g.end; });
    same.operator()<double>("f_low", [](const Giant& g) { return g.f_low; });
    same.operator()<double>("f_high", [](const Giant& g) { return g.f_high; });
    same.operator()<uint32_t>("chan_begin",
                              [](const Giant& g) { return g.chan_begin; });
    same.operator()<uint32_t>("chan_end",
                              [](const Giant& g) { return g.chan_end; });
    same.operator()<uint32_t>("chan_begin_best", [](const Giant& g) {
        return g.has_best_extent() ? g.best_chan_begin : g.chan_begin;
    });
    same.operator()<uint32_t>("chan_end_best", [](const Giant& g) {
        return g.has_best_extent() ? g.best_chan_end : g.chan_end;
    });
    same.operator()<uint32_t>("n_extents",
                              [](const Giant& g) { return g.n_extents; });
    same.operator()<uint32_t>(
        "width_best", [&](const Giant& g) { return best(g).filter_width; });
    same.operator()<double>("f_low_best",
                            [&](const Giant& g) { return best(g).f_low; });
    same.operator()<double>("f_high_best",
                            [&](const Giant& g) { return best(g).f_high; });

    // The pulse's arrival at the top of the band, in seconds and as an MJD.
    const auto top = read_column<double>(file, "tcand_s");
    const auto mjd = read_column<double>(file, "mjd_top");
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i] == 1) {
            CHECK(top[i] == Approx(5000.0 * kBand.tsamp).margin(1.0e-3));
        }
        CHECK(mjd[i] == Approx(58000.25 + (top[i] / 86400.0)).epsilon(1.0e-14));
    }

    // Fixed-length identifiers, no variable-length strings.
    const auto ids = file.getDataSet("candidates/cand_id");
    CHECK(ids.getDataType().getSize() == 96);
    CHECK_FALSE(ids.getDataType().isVariableStr());
    const auto uid = read_column<uint64_t>(file, "cand_uid");
    CHECK(std::set<uint64_t>(uid.begin(), uid.end()).size() == uid.size());

    uint64_t valid = 0;
    file.getAttribute("n_valid").read(valid);
    CHECK(valid == 2);
    // The beam it is from, and no value of one beam for the whole file.
    CHECK(read_beams<int32_t>(file, "beam_id") == std::vector<int32_t>{1});
    CHECK(read_beam_names(file, "source_name") ==
          std::vector<std::string>{"J1745-2900"});
    CHECK(read_beam_names(file, "rawdatafile") ==
          std::vector<std::string>{"obs.fil"});
    CHECK(read_beams<double>(file, "tstart_mjd").front() == 58000.25);
    CHECK(read_beams<double>(file, "ra_deg").front() ==
          Approx(266.41683).margin(1.0e-4));
    CHECK(read_beams<double>(file, "gb_deg").front() ==
          Approx(-0.0462).margin(1.0e-3));
    CHECK_FALSE(file.hasAttribute("source_name"));
    CHECK_FALSE(file.hasAttribute("tstart_mjd"));

    // What it takes to read the planes: bands, axes and the candidate's place.
    std::string text;
    file.getAttribute("subband_mode").read(text);
    CHECK(text == "best-full");
    file.getAttribute("dmt_span_mode").read(text);
    CHECK(text == "zoomed");
    uint32_t place = 0;
    file.getAttribute("cand_dm_row").read(place);
    CHECK(place == 128);
    file.getAttribute("cand_time_bin").read(place);
    CHECK(place == 128);
    const auto pivot  = read_column<double>(file, "dm_pivot_mhz");
    const auto dm_min = read_column<double>(file, "dm_min");
    const auto dm_max = read_column<double>(file, "dm_max");
    const auto dm     = read_column<double>(file, "dm_best");
    const auto level  = read_column<uint8_t>(file, "subband_level");
    const auto clips  = read_column<uint32_t>(file, "saturated_samples");
    for (std::size_t i = 0; i < order.size(); ++i) {
        CHECK(dm_min[i] + (128.0 * (dm_max[i] - dm_min[i]) / 255.0) ==
              Approx(dm[i]));
        // Halfway through the band's dispersion delay: channels 32 to 63 from
        // the bottom, or all of 988 to 1500 MHz.
        const double lo = order[i] == 0 ? 988.0 + (32 * 4.0) : 988.0;
        const double hi = order[i] == 0 ? 988.0 + (64 * 4.0) : 1500.0;
        CHECK(pivot[i] ==
              Approx(std::sqrt(2.0 / ((1.0 / (lo * lo)) + (1.0 / (hi * hi))))));
        CHECK(level[i] == (order[i] == 0 ? 2 : 0));
        CHECK(clips[i] == 0);
    }
    double value = 0.0;
    file.getAttribute("fch1_mhz").read(value);
    CHECK(value == Approx(1498.0));
    file.getAttribute("foff_mhz").read(value);
    CHECK(value == Approx(-4.0));

    // The mask that applied, as numpy.packbits(1 = masked) in stored order.
    std::vector<uint8_t> bits(16);
    const auto masks = file.getDataSet("masks/dynamic_masks");
    REQUIRE(masks.getDimensions() == std::vector<std::size_t>{1, 16});
    masks.read_raw(bits.data());
    CHECK(bits.back() == 1);
    CHECK(std::accumulate(bits.begin(), bits.end() - 1, 0) == 0);
    std::vector<uint8_t> fixed;
    file.getDataSet("geometry/static_kill_mask").read(fixed);
    CHECK(fixed[3] == 1);
    const auto masked = read_column<float>(file, "masked_frac");
    CHECK(*std::ranges::max_element(masked) == Approx(1.0 / 64.0).margin(0.01));
}

TEST_CASE("binary16 cutouts equal the float ones to half a unit",
          "[cutout][hdf5][half]") {
    const auto dir = frost::test::unique_temp_dir("cutout_half");
    auto cfg       = config_for(dir / "fp32");
    cut_out(cfg, rows_for(bursts()));
    cfg.cutout.output_dir = (dir / "fp16").string();
    cfg.cutout.dtype      = CutoutDtype::kFloat16;
    cut_out(cfg, rows_for(bursts()));
    const auto open = [&](const char* name) {
        return HighFive::File(
            (dir / name / "candidates_cutouts_0000.h5").string(),
            HighFive::File::ReadOnly);
    };
    const auto wide = open("fp32");
    const auto half = open("fp16");
    for (const char* name :
         {"data_freq_time", "data_dm_time", "data_freq_time_full"}) {
        const auto a = read_plane(wide, name);
        const auto b = read_plane(half, name);
        double worst = 0.0;
        for (std::size_t i = 0; i < a.data.size(); ++i) {
            const double x = a.data[i];
            // Relative above binary16's smallest normal, absolute below.
            const double unit = std::max(std::abs(x), 0x1p-14);
            worst             = std::max(worst, std::abs(x - b.data[i]) / unit);
        }
        CHECK(worst <= 0x1p-11);
    }
    // The type is spelled out as IEEE binary16, whatever the HDF5 version.
    const auto type  = half.getDataSet("data_freq_time").getDataType();
    std::size_t sign = 0, exponent = 0, esize = 0, mantissa = 0, msize = 0;
    H5Tget_fields(type.getId(), &sign, &exponent, &esize, &mantissa, &msize);
    CHECK(sign == 15);
    CHECK(exponent == 10);
    CHECK(esize == 5);
    CHECK(mantissa == 0);
    CHECK(msize == 10);
    CHECK(H5Tget_ebias(type.getId()) == 15);
    CHECK(H5Tget_norm(type.getId()) == H5T_NORM_IMPLIED);
    CHECK(H5Tget_order(type.getId()) == H5T_ORDER_LE);
}

TEST_CASE("per-candidate files hold one candidate with the attributes of your",
          "[cutout][hdf5]") {
    const auto dir      = frost::test::unique_temp_dir("cutout_single");
    auto cfg            = config_for(dir);
    cfg.cutout.layout   = CutoutLayout::kPerCandidate;
    cfg.cutout.dmt_span = frost::config::DmtSpan::kFetch;
    const bool whole    = GENERATE(false, true);
    if (whole) {
        cfg.cutout.subband_mode = frost::config::CutoutSubbandMode::kFull;
    }
    const auto rows  = rows_for(bursts());
    const auto stats = cut_out(cfg, rows);
    CHECK(stats.files == 2);
    const auto files = frost::test::files_with(dir, ".h5");
    REQUIRE(files.size() == 2);
    CHECK(frost::test::files_with(dir, ".tmp").empty());
    for (const auto& path : files) {
        const HighFive::File file(path, HighFive::File::ReadOnly);
        const auto ft = read_plane(file, "data_freq_time");
        CHECK(ft.dims == std::vector<std::size_t>{1, 256, 256});
        CHECK(frost::test::brightest_row_of(ft, 0) == 128);
        uint64_t row = 0;
        file.getAttribute("source_row_idx").read(row);
        REQUIRE(row < 2);
        std::string id;
        file.getAttribute("cand_id").read(id);
        CHECK(std::filesystem::path(path).stem() == id);
        int64_t width  = 0;
        int64_t nchans = 0;
        double dm = 0.0, snr = 0.0, fch1 = 0.0, foff = 0.0, tcand = 0.0;
        file.getAttribute("width").read(width);
        file.getAttribute("nchans").read(nchans);
        file.getAttribute("dm").read(dm);
        file.getAttribute("snr").read(snr);
        file.getAttribute("fch1").read(fch1);
        file.getAttribute("foff").read(foff);
        file.getAttribute("tcand").read(tcand);
        CHECK(std::cmp_equal(width, rows[row].filter_width));
        CHECK(dm == rows[row].dm);
        CHECK(snr == Approx(30.0));
        CHECK(foff == -4.0);
        // The band that is shown: the lower half, or everything.
        const bool half = row == 0 && !whole;
        CHECK(nchans == (half ? 64 : 128));
        CHECK(fch1 == Approx(half ? 1498.0 - (64 * 4.0) : 1498.0));
        // `tcand` is when the pulse passes the top of that band.
        const double top   = row == 0 ? 2.0 : 5.0;
        const double f_top = fch1 + 2.0;
        CHECK(
            tcand ==
            Approx(top + (kBand.tsamp * kBand.delay(dm, f_top))).margin(1e-3));
        CHECK((tcand - top > 0.03) == half);
        CHECK(id.find(fmt::format("_tcand_{:.6f}_", tcand)) !=
              std::string::npos);
        double mjd = 0.0, dm_opt = 0.0, snr_opt = 0.0, pivot = 0.0,
               dm_min = 1.0;
        file.getAttribute("mjd_top").read(mjd);
        CHECK(mjd == Approx(58000.25 + (top / 86400.0)).epsilon(1.0e-12));
        // Nothing was optimised: as `your` says so.
        file.getAttribute("dm_opt").read(dm_opt);
        file.getAttribute("snr_opt").read(snr_opt);
        CHECK(dm_opt == -1.0);
        CHECK(snr_opt == -1.0);
        file.getAttribute("dm_pivot_mhz").read(pivot);
        CHECK(pivot == Approx(f_top));
        file.getAttribute("dm_min").read(dm_min);
        CHECK(dm_min == 0.0);
        std::string mode;
        file.getAttribute("subband_mode").read(mode);
        CHECK(mode == (whole ? "full" : "best-full"));
        uint32_t place = 0;
        file.getAttribute("cand_dm_row").read(place);
        CHECK(place == 128);
    }
}

TEST_CASE("every beam's cutouts carry its own header", "[cutout][hdf5]") {
    const auto dir = frost::test::unique_temp_dir("cutout_beam_headers");
    auto cfg       = config_for(dir);
    cfg.cutout.layout =
        GENERATE(CutoutLayout::kConsolidated, CutoutLayout::kPerCandidate);
    auto obs = observation();
    obs.beams.push_back({.id          = 7,
                         .start_mjd   = 58000.75,
                         .source_name = "J1745-2900_off_centre",
                         .raw_file    = "beam7.fil",
                         .src_raj     = 53432.0,
                         .src_dej     = 220052.0});
    CutoutPlan plan(cfg.cutout, obs, "candidates",
                    {.backend = dmt::Backend::kCPU, .nthreads = 1}, true);
    cfg.nsamps_gulp = kSamples;
    const auto data = cutout_waterfall(kBand, kSamples, bursts());
    const auto rows = rows_for(bursts());
    for (const int id : {1, 7}) {
        auto ring = plan.make_ring(cfg, 1000, 0);
        ring.push(0, kSamples, data, std::vector<uint8_t>(kBand.nchans, 1));
        plan.execute(ring, rows, id);
        plan.flush(ring, id);
        CHECK_THROWS_AS(plan.execute(ring, {}, 2), std::invalid_argument);
    }
    plan.finish();
    const auto files = frost::test::files_with(dir, ".h5");
    if (cfg.cutout.layout == CutoutLayout::kConsolidated) {
        REQUIRE(files.size() == 1);
        const HighFive::File file(files.front(), HighFive::File::ReadOnly);
        CHECK(read_beams<int32_t>(file, "beam_id") ==
              std::vector<int32_t>{1, 7});
        CHECK(read_beam_names(file, "source_name") ==
              std::vector<std::string>{"J1745-2900", "J1745-2900_off_centre"});
        CHECK(read_beam_names(file, "rawdatafile") ==
              std::vector<std::string>{"obs.fil", "beam7.fil"});
        CHECK(read_beams<double>(file, "src_dej") ==
              std::vector<double>{-290028.1, 220052.0});
        const auto beam = read_column<int32_t>(file, "beam_id");
        const auto top  = read_column<double>(file, "tcand_s");
        const auto mjd  = read_column<double>(file, "mjd_top");
        REQUIRE(beam.size() == 4);
        for (std::size_t i = 0; i < beam.size(); ++i) {
            const double start = beam[i] == 1 ? 58000.25 : 58000.75;
            CHECK(mjd[i] == Approx(start + (top[i] / 86400.0)).epsilon(1e-14));
        }
        return;
    }
    REQUIRE(files.size() == 4);
    int seen = 0;
    for (const auto& path : files) {
        const HighFive::File file(path, HighFive::File::ReadOnly);
        int id = 0;
        std::string source, raw;
        double start = 0.0, top = 0.0, dec = 0.0;
        file.getAttribute("ibeam").read(id);
        file.getAttribute("source_name").read(source);
        file.getAttribute("rawdatafile").read(raw);
        file.getAttribute("tstart").read(start);
        file.getAttribute("mjd_top").read(top);
        file.getAttribute("dec_deg").read(dec);
        const bool first = id == 1;
        seen += id;
        CHECK(source == (first ? "J1745-2900" : "J1745-2900_off_centre"));
        CHECK(raw == (first ? "obs.fil" : "beam7.fil"));
        CHECK(start == (first ? 58000.25 : 58000.75));
        CHECK(std::abs(top - start) < 1.0e-3);
        CHECK(dec == Approx(first ? -29.00781 : 22.01444).margin(1.0e-4));
    }
    CHECK(seen == 16);
}

TEST_CASE("cutout files roll over when full and list themselves",
          "[cutout][hdf5]") {
    const auto dir        = frost::test::unique_temp_dir("cutout_shards");
    auto cfg              = config_for(dir);
    cfg.cutout.shard_size = 64;
    cfg.cutout.ntime = cfg.cutout.nfreq = cfg.cutout.ndm = 32;
    std::vector<Giant> rows;
    rows.reserve(150);
    for (SizeType i = 0; i < 150; ++i) {
        rows.push_back(cutout_candidate(
            kBand, {.centre = 1500.0 + (30.0 * static_cast<double>(i)),
                    .width  = 2,
                    .dm     = 20.0}));
    }
    const auto stats = cut_out(cfg, rows);
    CHECK(stats.written == 150);
    CHECK(stats.files == 3);
    const auto files = frost::test::files_with(dir, ".h5");
    REQUIRE(files.size() == 3);
    std::set<uint64_t> seen;
    std::vector<std::size_t> sizes;
    for (const auto& path : files) {
        const HighFive::File file(path, HighFive::File::ReadOnly);
        const auto data = file.getDataSet("data_dm_time");
        sizes.push_back(data.getDimensions()[0]);
        auto created     = data.getCreatePropertyList();
        const auto chunk = HighFive::Chunking(created).getDimensions();
        CHECK(chunk == std::vector<hsize_t>{32, 32, 32});
        for (const auto row : read_column<uint64_t>(file, "source_row_idx")) {
            CHECK(seen.insert(row).second);
        }
    }
    CHECK(sizes == std::vector<std::size_t>{64, 64, 22});
    CHECK(seen.size() == 150);
    const std::ifstream list(dir / "candidates_cutouts.manifest");
    std::stringstream text;
    text << list.rdbuf();
    CHECK(text.str() == "# file\tcandidates\n"
                        "candidates_cutouts_0000.h5\t64\n"
                        "candidates_cutouts_0001.h5\t64\n"
                        "candidates_cutouts_0002.h5\t22\n");
}

TEST_CASE("an interrupted run leaves no file under a final name",
          "[cutout][hdf5]") {
    const auto dir = frost::test::unique_temp_dir("cutout_interrupted");
    auto cfg       = config_for(dir);
    {
        CutoutPlan plan(cfg.cutout, observation(), "candidates",
                        {.backend = dmt::Backend::kCPU, .nthreads = 1}, true);
        cfg.nsamps_gulp = kSamples;
        auto ring       = plan.make_ring(cfg, 1000, 0);
        ring.push(0, kSamples, std::vector<float>(kBand.nchans * kSamples),
                  std::vector<uint8_t>(kBand.nchans, 1));
        std::vector<Giant> rows;
        rows.reserve(40);
        for (SizeType i = 0; i < 40; ++i) {
            rows.push_back(cutout_candidate(
                kBand, {.centre = 3000.0, .width = 2, .dm = 20.0}));
        }
        plan.execute(ring, rows);
        plan.flush(ring);
    }
    CHECK(frost::test::files_with(dir, ".h5").empty());
}

TEST_CASE("a failed write is reported again and does not hang",
          "[cutout][hdf5]") {
    const auto dir        = frost::test::unique_temp_dir("cutout_failed");
    auto cfg              = config_for(dir);
    cfg.cutout.output_dir = (dir / "out").string();
    CutoutPlan plan(cfg.cutout, observation(), "candidates",
                    {.backend = dmt::Backend::kCPU, .nthreads = 1}, false);
    cfg.nsamps_gulp = kSamples;
    auto ring       = plan.make_ring(cfg, 1000, 0);
    ring.push(0, kSamples, std::vector<float>(kBand.nchans * kSamples),
              std::vector<uint8_t>(kBand.nchans, 1));
    // More than a batch, so that the first one is written.
    const std::vector<Giant> rows(
        40,
        cutout_candidate(kBand, {.centre = 3000.0, .width = 2, .dm = 20.0}));
    std::filesystem::remove_all(dir / "out");
    CHECK_THROWS(plan.execute(ring, rows));
    CHECK_THROWS(plan.execute(ring, rows));
}

TEST_CASE("cutouts are written while another thread reads HDF5 input",
          "[cutout][hdf5][threads]") {
    const auto dir  = frost::test::unique_temp_dir("cutout_threads");
    const auto path = (dir / "obs.h5").string();
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans        = kBand.nchans;
    spec.nsamps        = 60000;
    spec.fch1          = kBand.fch1;
    spec.foff          = kBand.foff;
    spec.noise_sigma   = 8.0F;
    const auto samples = frost::testing::fake_samples(
        spec, {{.start = 30000, .width = 8, .amplitude = 20.0F, .dm = 50.0F}});
    {
        HighFive::File file(path, HighFive::File::Create);
        file.createAttribute("CLASS", std::string("FILTERBANK"));
        file.createAttribute("VERSION", std::string("1.0"));
        auto data = file.createDataSet<std::uint8_t>(
            "data", HighFive::DataSpace({spec.nsamps, 1, spec.nchans}));
        data.write_raw(samples.data());
        data.createAttribute("source_name", std::string("fake"));
        data.createAttribute("tstart", 58000.0);
        data.createAttribute("tsamp", spec.tsamp);
        data.createAttribute("fch1", spec.fch1);
        data.createAttribute("foff", spec.foff);
        data.createAttribute("nchans", static_cast<int>(spec.nchans));
        data.createAttribute("nifs", 1);
        data.createAttribute("nbits", 8);
        data.createAttribute("machine_id", 7);
    }
    // One thread cuts out of the HDF5 filterbank with its own reader thread,
    // the other writes from memory with its own writer thread.
    std::exception_ptr failure;
    std::thread other([&] {
        try {
            for (int k = 0; k < 5; ++k) {
                cut_out(config_for(dir / "memory"), rows_for(bursts()));
            }
        } catch (...) {
            failure = std::current_exception();
        }
    });
    PipelineConfig cfg;
    cfg.input.files       = {path};
    cfg.nsamps_gulp       = 8192;
    cfg.cutout.output_dir = (dir / "file").string();
    auto source           = frost::pipeline::open_input(cfg.input);
    std::vector<Giant> rows;
    rows.reserve(40);
    for (SizeType i = 0; i < 40; ++i) {
        rows.push_back(cutout_candidate(
            kBand, {.centre = 1500.0 + (1400.0 * static_cast<double>(i)),
                    .width  = 8,
                    .dm     = 50.0}));
    }
    const auto stats = frost::output::run_offline_cutouts(cfg, source, rows);
    other.join();
    CHECK_FALSE(failure);
    CHECK(stats.written == 40);
    const HighFive::File file(
        (dir / "file" / "candidates_cutouts_0000.h5").string(),
        HighFive::File::ReadOnly);
    int machine = 0;
    file.getAttribute("machine_id").read(machine);
    CHECK(machine == 7);
}

TEST_CASE("candidate files read back as they were written", "[cutout][cand]") {
    const auto dir          = frost::test::unique_temp_dir("cutout_cand");
    const auto path         = (dir / "candidates.cand").string();
    auto rows               = rows_for(bursts());
    rows[1].snr_best        = 55.0F;
    rows[1].best_chan_begin = 32;
    rows[1].best_chan_end   = 63;
    rows[1].location_best   = {.samp_idx     = 5100,
                               .dm           = 119.5,
                               .filter_width = 12,
                               .f_low        = 1244.0F,
                               .f_high       = 1372.0F};
    {
        frost::output::CandWriter writer(path, kBand.tsamp);
        writer.write(rows);
    }
    const std::vector<std::string> paths{path};
    const auto got = frost::output::read_candidates(paths);
    REQUIRE(got.size() == rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        CHECK(got[i].snr == rows[i].snr);
        CHECK(got[i].best_snr() == rows[i].best_snr());
        CHECK(got[i].samp_idx == rows[i].samp_idx);
        CHECK(got[i].dm == Approx(rows[i].dm).margin(1.0e-6));
        CHECK(got[i].chan_begin == rows[i].chan_begin);
        CHECK(got[i].chan_end == rows[i].chan_end);
        const auto a = got[i].strongest_location();
        const auto b = rows[i].strongest_location();
        CHECK(a.samp_idx == b.samp_idx);
        CHECK(a.filter_width == b.filter_width);
        CHECK(a.dm == Approx(b.dm).margin(1.0e-6));
    }
    const auto refuses = [&](const std::string& line) {
        const auto bad = (dir / "bad.cand").string();
        std::ofstream(bad) << line << '\n';
        const std::vector<std::string> list{bad};
        INFO(line);
        CHECK_THROWS_AS(frost::output::read_candidates(list),
                        std::invalid_argument);
    };
    refuses("1 2 3");
    refuses("10\t5");
    const std::string good =
        "10\t5\t0.005\t0\t0\t1.0\t1\t5\t5\t1000\t1100\t0\t9\t10\t0\t9\t1\t5\t"
        "0.005\t1.0\t1\t1000\t1100";
    refuses(good + "\t7");
    refuses("nan" + good.substr(2));
    refuses("x" + good);
    const std::vector<std::string> missing{(dir / "none.cand").string()};
    CHECK_THROWS_AS(frost::output::read_candidates(missing),
                    std::invalid_argument);
}

TEST_CASE("equatorial positions convert to Galactic ones", "[cutout]") {
    // Sgr A*, the north Galactic pole and the Crab pulsar.
    const auto centre = frost::output::galactic_position(266.41684, -29.00781);
    CHECK(centre.longitude == Approx(359.94423).margin(1.0e-3));
    CHECK(centre.latitude == Approx(-0.04616).margin(1.0e-3));
    CHECK(frost::output::galactic_position(192.85948, 27.12825).latitude ==
          Approx(90.0).margin(1.0e-3));
    const auto crab = frost::output::galactic_position(83.63322, 22.01446);
    CHECK(crab.longitude == Approx(184.5574).margin(1.0e-3));
    CHECK(crab.latitude == Approx(-5.7843).margin(1.0e-3));
}

TEST_CASE("cutout files record pre-zero-DM time series in both layouts",
          "[cutout][hdf5][zerodm]") {
    for (const auto layout : {frost::config::CutoutLayout::kConsolidated,
                              frost::config::CutoutLayout::kPerCandidate}) {
        const auto dir        = frost::test::unique_temp_dir("cutout_zerodm");
        auto cfg              = config_for(dir);
        cfg.cutout.layout     = layout;
        cfg.cutout.output_dir = dir.string();
        cfg.nsamps_gulp       = kSamples;
        auto obs              = observation();
        obs.has_zerodm        = true;
        CutoutPlan plan(cfg.cutout, obs, "candidates",
                        {.backend = dmt::Backend::kCPU, .nthreads = 1}, false);
        auto ring = plan.make_ring(cfg, 1000, 0);
        ring.push(0, kSamples, std::vector<float>(kBand.nchans * kSamples),
                  std::vector<uint8_t>(kBand.nchans, 1));
        std::vector<float> zdm(kSamples, 0.0F);
        zdm[3000] = 15.0F;
        ring.push_zerodm(0, zdm);
        const std::vector<Giant> rows{
            cutout_candidate(kBand, {.centre = 3000.0, .width = 1, .dm = 0.0})};
        plan.execute(ring, rows);
        plan.flush(ring);
        const auto stats = plan.finish();
        REQUIRE(stats.written == 1);

        const auto files = frost::test::files_with(dir, ".h5");
        REQUIRE(files.size() == 1);
        const HighFive::File file(files.front(), HighFive::File::ReadOnly);
        REQUIRE(file.exist("data_zerodm_time"));
        const auto ds = file.getDataSet("data_zerodm_time");
        std::vector<float> curve;
        if (layout == frost::config::CutoutLayout::kConsolidated) {
            CHECK(ds.getDimensions() == std::vector<std::size_t>{1, 256});
            std::vector<std::vector<float>> mat;
            ds.read(mat);
            curve = mat.front();
        } else {
            CHECK(ds.getDimensions() == std::vector<std::size_t>{256});
            ds.read(curve);
        }
        const auto peak_bin = static_cast<std::size_t>(
            std::ranges::max_element(curve) - curve.begin());
        CHECK(peak_bin == 128);
        CHECK(curve[128] > 8.0F);
    }
}

TEST_CASE("cutout validation rejects invalid enum casts and out-of-range "
          "best_chan_end",
          "[cutout][robust]") {
    frost::config::PipelineConfig cfg;
    cfg.cutout.layout = static_cast<frost::config::CutoutLayout>(99);
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);
    cfg              = {};
    cfg.cutout.dtype = static_cast<frost::config::CutoutDtype>(99);
    CHECK_THROWS_AS(cfg.validate(), std::invalid_argument);

    const auto dir = frost::test::unique_temp_dir("cutout_oob_best_chan");
    frost::testing::FakeFilterbankSpec spec;
    spec.nchans     = kBand.nchans;
    spec.nsamps     = 2048;
    spec.tsamp      = kBand.tsamp;
    spec.fch1       = kBand.fch1;
    spec.foff       = kBand.foff;
    const auto path = frost::testing::write_fake_filterbank(
        (dir / "in.fil").string(), spec, {});
    PipelineConfig off;
    off.input.files       = {path};
    off.cutout.output_dir = (dir / "out").string();
    off.nsamps_gulp       = 2048;
    auto source           = frost::pipeline::open_input(off.input);

    Giant bad      = cutout_candidate(kBand, {.centre = 1000.0, .width = 1});
    bad.chan_begin = 0;
    bad.chan_end   = kBand.nchans - 1;
    bad.snr_best   = bad.snr + 1.0F;
    bad.best_chan_begin = 0;
    bad.best_chan_end   = kBand.nchans; // out of range (valid: 0..nchans-1)
    CHECK_THROWS_MATCHES(
        frost::output::run_offline_cutouts(off, source, std::vector<Giant>{bad},
                                           false),
        std::invalid_argument,
        Catch::Matchers::MessageMatches(
            Catch::Matchers::ContainsSubstring("outside this input")));

    // The last channel is in range.
    auto good          = bad;
    good.best_chan_end = kBand.nchans - 1;
    const auto stats   = frost::output::run_offline_cutouts(
        off, source, std::vector<Giant>{good}, false);
    CHECK(stats.written == 1);
}
