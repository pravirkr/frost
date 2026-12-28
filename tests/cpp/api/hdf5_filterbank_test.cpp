// The HDF5 filterbank branch of open_input(); psrio tests the reader itself.
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <highfive/highfive.hpp>

#include <frost/common/config.hpp>
#include <frost/pipeline/input.hpp>

#include "support/temp_dir.hpp"

namespace {

// `cube` is [time][beam][channel].
void write_filterbank(const std::string& path,
                      const std::vector<std::size_t>& dims,
                      const std::vector<std::uint8_t>& cube) {
    HighFive::File file(path, HighFive::File::Create);
    file.createAttribute("CLASS", std::string("FILTERBANK"));
    file.createAttribute("VERSION", std::string("1.0"));
    auto data =
        file.createDataSet<std::uint8_t>("data", HighFive::DataSpace(dims));
    data.write_raw(cube.data());
    data.createAttribute("source_name", std::string("fake"));
    data.createAttribute("tstart", 58000.0);
    data.createAttribute("tsamp", 1.0e-3);
    data.createAttribute("fch1", 1400.0);
    data.createAttribute("foff", -1.0);
    data.createAttribute("nchans", static_cast<int>(dims[2]));
    data.createAttribute("nifs", static_cast<int>(dims[1]));
    data.createAttribute("nbits", 8);
}

std::vector<std::uint8_t> read_one(const frost::config::InputConfig& input) {
    auto source = frost::pipeline::open_input(input);
    std::vector<std::uint8_t> got(source.nchans());
    CHECK(source.read_block(1, std::as_writable_bytes(std::span(got))) == 1);
    return got;
}

} // namespace

TEST_CASE("open_input reads an HDF5 filterbank whatever its suffix",
          "[hdf5][input]") {
    const auto dir  = frost::test::unique_temp_dir("hdf5");
    const auto path = (dir / "two_beams.fil").string();
    write_filterbank(path, {1, 2, 4}, {4, 5, 6, 7, 14, 15, 16, 17});

    frost::config::InputConfig input;
    input.files = {path};
    CHECK(read_one(input) == std::vector<std::uint8_t>{4, 5, 6, 7});
    input.beam = 1;
    CHECK(read_one(input) == std::vector<std::uint8_t>{14, 15, 16, 17});

    input.files = {path, path};
    CHECK_THROWS_AS(frost::pipeline::open_input(input), std::invalid_argument);
}
