#pragma once

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <istream>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <frost/common/policies.hpp>

namespace frost::test {

// One .cand row, in column order.
struct CandRow {
    double snr;
    SizeType samp_idx;
    double time;
    SizeType filter_idx, dm_idx;
    double dm;
    SizeType members, begin, end;
    double f_low, f_high;
    SizeType chan_begin, chan_end;
    double best_snr;
    SizeType best_chan_begin, best_chan_end, n_extents, best_samp_idx;
    double best_time, best_dm;
    SizeType best_width;
    double best_f_low, best_f_high;
};

inline std::vector<CandRow> read_cand(std::istream& in) {
    std::vector<CandRow> rows;
    for (std::string line; std::getline(in, line);) {
        INFO(line);
        std::istringstream cols(line);
        CandRow r{};
        cols >> r.snr >> r.samp_idx >> r.time >> r.filter_idx >> r.dm_idx >>
            r.dm >> r.members >> r.begin >> r.end >> r.f_low >> r.f_high >>
            r.chan_begin >> r.chan_end >> r.best_snr >> r.best_chan_begin >>
            r.best_chan_end >> r.n_extents >> r.best_samp_idx >> r.best_time >>
            r.best_dm >> r.best_width >> r.best_f_low >> r.best_f_high;
        REQUIRE(cols);
        REQUIRE((cols >> std::ws).eof());
        rows.push_back(r);
    }
    return rows;
}

inline std::vector<CandRow> read_cand(const std::filesystem::path& path) {
    std::ifstream in(path);
    REQUIRE(in.is_open());
    return read_cand(in);
}

inline CandRow brightest_row(const std::vector<CandRow>& rows) {
    REQUIRE_FALSE(rows.empty());
    return *std::ranges::max_element(rows, {}, &CandRow::snr);
}

} // namespace frost::test
