#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

namespace frost::testing {

/** One bank of a GUPPI RAW recording: header cards and one data block. */
struct FakeGuppiBank {
    double obsfreq_mhz  = 0.0; // centre of the bank
    double chan_bw_mhz  = 0.0; // negative: channels run down in frequency
    std::uint64_t nchan = 0;
    double tbin_s       = 0.0;
    // FTPRI payload: nchan * nsamps * 2 polarisations * (re, im), 8-bit.
    std::span<const std::uint8_t> payload;
};

namespace detail {
inline std::string guppi_card(std::string_view key, std::string_view value) {
    auto card = fmt::format("{:<8}= {}", key, value);
    if (card.size() > 80)
        throw std::invalid_argument("GUPPI card longer than 80 characters");
    card.resize(80, ' ');
    return card;
}
} // namespace detail

/** Writes `bank` as a one-block GUPPI RAW file (8-bit, dual polarisation,
 * no DIRECTIO padding) at packet index 0. */
inline void write_fake_guppi(const std::filesystem::path& path,
                             const FakeGuppiBank& bank) {
    using detail::guppi_card;
    std::string header;
    header += guppi_card("BACKEND", "'GUPPI   '");
    header += guppi_card("TELESCOP", "'GBT     '");
    header += guppi_card("SRC_NAME", "'FAKE    '");
    header += guppi_card("OBSFREQ", fmt::format("{:.10g}", bank.obsfreq_mhz));
    header += guppi_card("CHAN_BW", fmt::format("{:.10g}", bank.chan_bw_mhz));
    header += guppi_card(
        "OBSBW", fmt::format("{:.10g}", bank.chan_bw_mhz *
                                            static_cast<double>(bank.nchan)));
    header += guppi_card("OBSNCHAN", fmt::format("{}", bank.nchan));
    header += guppi_card("NPOL", "4");
    header += guppi_card("NBITS", "8");
    header += guppi_card("TBIN", fmt::format("{:.17g}", bank.tbin_s));
    header += guppi_card("BLOCSIZE", fmt::format("{}", bank.payload.size()));
    header += guppi_card("DIRECTIO", "0");
    header += guppi_card("OVERLAP", "0");
    header += guppi_card("PKTSIZE", "8192");
    header += guppi_card("PKTIDX", "0");
    header += guppi_card("STT_IMJD", "60000");
    header += guppi_card("STT_SMJD", "0");
    header += guppi_card("STT_OFFS", "0");
    header += guppi_card("END", "");
    header.replace(header.size() - 80, 80, std::string("END").append(77, ' '));
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(bank.payload.data()),
              static_cast<std::streamsize>(bank.payload.size()));
    if (!out)
        throw std::runtime_error("cannot write " + path.string());
}

} // namespace frost::testing
