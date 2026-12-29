#pragma once

// Reads cutout files as a user would: by dataset name, through HighFive.

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <highfive/highfive.hpp>

#include <frost/common/policies.hpp>

namespace frost::test {

struct CutoutPlane {
    std::vector<std::size_t> dims;
    std::vector<float> data;

    [[nodiscard]] const float* row(SizeType i) const {
        return data.data() + (i * dims[1] * dims[2]);
    }
    [[nodiscard]] float at(SizeType i, SizeType r, SizeType c) const {
        return row(i)[(r * dims[2]) + c];
    }
};

inline CutoutPlane read_plane(const HighFive::File& file,
                              const std::string& name) {
    const auto data = file.getDataSet(name);
    CutoutPlane out{.dims = data.getDimensions(), .data = {}};
    if (out.dims.size() == 2) {
        out.dims.insert(out.dims.begin(), 1);
    }
    out.data.resize(out.dims[0] * out.dims[1] * out.dims[2]);
    if (!out.data.empty()) {
        data.read_raw(out.data.data()); // HDF5 widens binary16
    }
    return out;
}

template <typename T>
std::vector<T> read_column(const HighFive::File& file,
                           const std::string& name) {
    const auto data = file.getDataSet("candidates/" + name);
    std::vector<T> out(data.getElementCount());
    if (!out.empty()) {
        data.read_raw(out.data());
    }
    return out;
}

/** One column of the /beams group. */
template <typename T>
std::vector<T> read_beams(const HighFive::File& file, const std::string& name) {
    const auto data = file.getDataSet("beams/" + name);
    std::vector<T> out(data.getElementCount());
    data.read_raw(out.data());
    return out;
}

/** The same of a column of zero-padded strings. */
inline std::vector<std::string> read_beam_names(const HighFive::File& file,
                                                const std::string& name) {
    const auto data = file.getDataSet("beams/" + name);
    const auto type = data.getDataType();
    REQUIRE_FALSE(type.isVariableStr());
    const auto length = type.getSize();
    std::vector<char> text(data.getElementCount() * length);
    data.read_raw(text.data(), type);
    std::vector<std::string> out;
    for (auto at = text.begin(); at != text.end();
         at += static_cast<std::ptrdiff_t>(length)) {
        const auto end = at + static_cast<std::ptrdiff_t>(length);
        out.emplace_back(at, std::find(at, end, '\0'));
    }
    return out;
}

/** Files of `dir` with this extension, sorted. */
inline std::vector<std::string> files_with(const std::filesystem::path& dir,
                                           const std::string& extension) {
    std::vector<std::string> out;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == extension) {
            out.push_back(entry.path().string());
        }
    }
    std::ranges::sort(out);
    return out;
}

/** Bin of the highest sum of the plane's rows: the pulse, where rows are
 * time. */
inline SizeType brightest_row_of(const CutoutPlane& plane, SizeType i) {
    std::vector<double> sums(plane.dims[1], 0.0);
    for (SizeType r = 0; r < plane.dims[1]; ++r) {
        for (SizeType c = 0; c < plane.dims[2]; ++c) {
            sums[r] += plane.at(i, r, c);
        }
    }
    return static_cast<SizeType>(std::ranges::max_element(sums) - sums.begin());
}

} // namespace frost::test
