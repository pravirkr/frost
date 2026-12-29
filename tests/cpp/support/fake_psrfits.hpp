#pragma once

// Test-only support header: writes search-mode PSRFITS fixtures from the
// 8-bit samples of fake_filterbank.hpp, one Stokes I product with unit
// scales, zero offsets and unit weights, so the calibrated float32 stream
// equals the 8-bit samples exactly. Catch2 fixtures only.

#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <frost/common/policies.hpp>

#include "support/fake_filterbank.hpp"

namespace frost::testing {

namespace psrfits_detail {

class Fits {
public:
    void card(std::string_view name, const std::string& value) {
        if (name.size() > 8 || value.size() > 70) {
            throw std::invalid_argument("fake PSRFITS: card does not fit");
        }
        std::string text(80, ' ');
        text.replace(0, name.size(), name);
        text[8] = '=';
        text.replace(10, value.size(), value);
        m_bytes.insert(m_bytes.end(), text.begin(), text.end());
    }
    void end_header() {
        std::string text(80, ' ');
        text.replace(0, 3, "END");
        m_bytes.insert(m_bytes.end(), text.begin(), text.end());
        pad(' ');
    }
    void pad(char fill) {
        const auto rem = m_bytes.size() % 2880U;
        if (rem != 0) {
            m_bytes.insert(m_bytes.end(), 2880U - rem, fill);
        }
    }
    template <typename T> void be(T value) {
        auto bits = std::bit_cast<std::conditional_t<
            sizeof(T) == 8, std::uint64_t,
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint8_t>>>(
            value);
        for (int shift = static_cast<int>(sizeof(T) * 8) - 8; shift >= 0;
             shift -= 8) {
            m_bytes.push_back(static_cast<char>((bits >> shift) & 0xFFU));
        }
    }
    void raw(std::span<const uint8_t> data) {
        m_bytes.insert(m_bytes.end(), data.begin(), data.end());
    }
    void write(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        os.write(m_bytes.data(), static_cast<std::streamsize>(m_bytes.size()));
        if (!os) {
            throw std::runtime_error("fake PSRFITS: write failed");
        }
    }

private:
    std::vector<char> m_bytes;
};

inline std::string quoted(std::string_view text) {
    // Built by append: GCC 12 warns falsely (-Wrestrict) on "'" + s + "'".
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('\'');
    out.append(text);
    out.push_back('\'');
    return out;
}

} // namespace psrfits_detail

/**
 * Writes `samples` (time-major, `spec.nchans` per spectrum, as
 * fake_samples()) as an uncompressed search-mode PSRFITS file with
 * `nsblk` spectra per subint. The sample count must be a multiple of
 * `nsblk`. `chan_dm` is written as CHAN_DM, and a non-zero `nstot` as
 * NSTOT. Returns `path`.
 */
inline std::string write_fake_psrfits(const std::string& path,
                                      const FakeFilterbankSpec& spec,
                                      std::span<const uint8_t> samples,
                                      SizeType nsblk = 256,
                                      double chan_dm = 0.0,
                                      SizeType nstot = 0,
                                      int nbits      = 8) {
    if (nbits != 1 && nbits != 2 && nbits != 4 && nbits != 8) {
        throw std::invalid_argument("fake PSRFITS: nbits must be 1, 2, 4 or 8");
    }
    const SizeType nchan = spec.nchans;
    const SizeType spb   = static_cast<SizeType>(8 / nbits);
    if (nbits < 8 && (nchan % spb != 0 || nsblk % spb != 0)) {
        throw std::invalid_argument("fake PSRFITS: packed nchan and nsblk must "
                                    "be multiples of 8/nbits");
    }
    const SizeType packed_chan = nbits < 8 ? nchan / spb : nchan;
    const SizeType nsamps      = samples.size() / nchan;
    if (nsamps % nsblk != 0) {
        throw std::invalid_argument("fake PSRFITS: nsamps % nsblk != 0");
    }
    const SizeType nsub = nsamps / nsblk;
    // TSUBINT, OFFS_SUB, DAT_FREQ (D), DAT_WTS, DAT_OFFS, DAT_SCL (E), DATA.
    const SizeType row_bytes =
        8 + 8 + (8 * nchan) + (3 * 4 * nchan) + (nsblk * packed_chan);
    const double imjd = std::floor(spec.tstart);
    const double secs = (spec.tstart - imjd) * 86400.0;
    const double smjd = std::floor(secs);

    psrfits_detail::Fits fits;
    fits.card("SIMPLE", "T");
    fits.card("BITPIX", "8");
    fits.card("NAXIS", "0");
    fits.card("EXTEND", "T");
    fits.card("FITSTYPE", psrfits_detail::quoted("PSRFITS"));
    fits.card("OBS_MODE", psrfits_detail::quoted("SEARCH"));
    fits.card("TELESCOP", psrfits_detail::quoted("Parkes"));
    fits.card("SRC_NAME", psrfits_detail::quoted("Fake"));
    fits.card("RA", psrfits_detail::quoted("05:08:03.5"));
    fits.card("DEC", psrfits_detail::quoted("+26:03:38.5"));
    fits.card("STT_IMJD", std::to_string(static_cast<long>(imjd)));
    fits.card("STT_SMJD", std::to_string(static_cast<long>(smjd)));
    fits.card("STT_OFFS", std::to_string(secs - smjd));
    fits.card("CHAN_DM", std::to_string(chan_dm));
    fits.card("IBEAM", "1");
    fits.end_header();

    fits.card("XTENSION", psrfits_detail::quoted("BINTABLE"));
    fits.card("BITPIX", "8");
    fits.card("NAXIS", "2");
    fits.card("NAXIS1", std::to_string(row_bytes));
    fits.card("NAXIS2", std::to_string(nsub));
    fits.card("PCOUNT", "0");
    fits.card("GCOUNT", "1");
    fits.card("TFIELDS", "7");
    fits.card("EXTNAME", psrfits_detail::quoted("SUBINT"));
    fits.card("TTYPE1", psrfits_detail::quoted("TSUBINT"));
    fits.card("TFORM1", psrfits_detail::quoted("1D"));
    fits.card("TTYPE2", psrfits_detail::quoted("OFFS_SUB"));
    fits.card("TFORM2", psrfits_detail::quoted("1D"));
    fits.card("TTYPE3", psrfits_detail::quoted("DAT_FREQ"));
    fits.card("TFORM3", psrfits_detail::quoted(std::to_string(nchan) + "D"));
    fits.card("TTYPE4", psrfits_detail::quoted("DAT_WTS"));
    fits.card("TFORM4", psrfits_detail::quoted(std::to_string(nchan) + "E"));
    fits.card("TTYPE5", psrfits_detail::quoted("DAT_OFFS"));
    fits.card("TFORM5", psrfits_detail::quoted(std::to_string(nchan) + "E"));
    fits.card("TTYPE6", psrfits_detail::quoted("DAT_SCL"));
    fits.card("TFORM6", psrfits_detail::quoted(std::to_string(nchan) + "E"));
    fits.card("TTYPE7", psrfits_detail::quoted("DATA"));
    fits.card("TFORM7", psrfits_detail::quoted(
                            std::to_string(nsblk * packed_chan) + "B"));
    if (nbits < 8) {
        fits.card("TDIM7",
                  psrfits_detail::quoted("(" + std::to_string(nchan) + ",1," +
                                         std::to_string(nsblk / spb) + ")"));
    }
    fits.card("NPOL", "1");
    fits.card("NCHAN", std::to_string(nchan));
    fits.card("NBITS", std::to_string(nbits));
    fits.card("NSBLK", std::to_string(nsblk));
    if (nstot != 0) {
        fits.card("NSTOT", std::to_string(nstot));
    }
    fits.card("TBIN", std::to_string(spec.tsamp));
    fits.card("POL_TYPE", psrfits_detail::quoted("AA+BB"));
    fits.card("ZERO_OFF", "0");
    fits.card("SIGNINT", "0");
    fits.end_header();

    const double tsub = static_cast<double>(nsblk) * spec.tsamp;
    std::vector<uint8_t> packed_row;
    if (nbits < 8) {
        packed_row.resize(nsblk * packed_chan);
    }
    for (SizeType row = 0; row < nsub; ++row) {
        fits.be(tsub);
        fits.be((static_cast<double>(row) + 0.5) * tsub);
        for (SizeType c = 0; c < nchan; ++c) {
            fits.be(spec.fch1 + (static_cast<double>(c) * spec.foff));
        }
        for (SizeType c = 0; c < nchan; ++c) {
            fits.be(1.0F); // weight
        }
        for (SizeType c = 0; c < nchan; ++c) {
            fits.be(0.0F); // offset
        }
        for (SizeType c = 0; c < nchan; ++c) {
            fits.be(1.0F); // scale
        }
        const auto row_samps =
            samples.subspan(row * nsblk * nchan, nsblk * nchan);
        if (nbits == 8) {
            fits.raw(row_samps);
        } else {
            const unsigned bits = static_cast<unsigned>(nbits);
            const unsigned mask = (1U << bits) - 1U;
            for (SizeType s = 0; s < nsblk; ++s) {
                for (SizeType b = 0; b < packed_chan; ++b) {
                    unsigned byte = 0U;
                    for (SizeType f = 0; f < spb; ++f) {
                        const unsigned digit =
                            static_cast<unsigned>(
                                row_samps[(s * nchan) + (b * spb) + f]) &
                            mask;
                        byte |= digit << ((spb - 1U - f) * bits);
                    }
                    packed_row[(s * packed_chan) + b] =
                        static_cast<uint8_t>(byte);
                }
            }
            fits.raw(packed_row);
        }
    }
    fits.pad('\0');
    fits.write(path);
    return path;
}

} // namespace frost::testing
