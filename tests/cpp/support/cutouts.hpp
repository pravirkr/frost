#pragma once

// Bursts for the cutout tests, placed by the cold-plasma law in continuous
// time: what a cutout must contain is known without the code under test.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <dmt/common/types.hpp>

#include <frost/common/policies.hpp>
#include <frost/search/candidate.hpp>

namespace frost::test {

/** An observing band in stored channel order. */
struct CutoutBand {
    SizeType nchans = 256;
    double fch1     = 1500.0;
    double foff     = -1.0;
    double tsamp    = 1.0e-3;

    [[nodiscard]] double f_bottom() const {
        const double last = fch1 + (static_cast<double>(nchans - 1) * foff);
        return std::min(fch1, last) - (0.5 * std::abs(foff));
    }
    /** Lower edge of the channel `c`, counted from the lowest frequency. */
    [[nodiscard]] double edge(SizeType c) const {
        return f_bottom() + (static_cast<double>(c) * std::abs(foff));
    }
    [[nodiscard]] double top() const { return edge(nchans); }
    /** Samples that `f` arrives after the top of the band. */
    [[nodiscard]] double delay(double dm, double f) const {
        return dmt::kDispConst * dm *
               ((1.0 / (f * f)) - (1.0 / (top() * top()))) / tsamp;
    }
};

/** `width` samples long, centred on `centre` (a sample index, the middle of
 * the pulse) at the top edge of the band. */
struct CutoutBurst {
    double centre    = 0.0;
    SizeType width   = 1;
    double dm        = 0.0;
    float amplitude  = 1.0F;
    SizeType chan_lo = 0; // ascending channels [chan_lo, chan_hi)
    SizeType chan_hi = 0; // 0: all
};

/** Unit noise (or none) plus bursts: one row per channel, lowest frequency
 * first. */
inline std::vector<float>
cutout_waterfall(const CutoutBand& band,
                 SizeType nsamps,
                 const std::vector<CutoutBurst>& bursts,
                 float noise   = 1.0F,
                 unsigned seed = 1) {
    std::vector<float> out(band.nchans * nsamps, 0.0F);
    if (noise > 0.0F) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> draw(0.0F, noise);
        for (auto& x : out) {
            x = draw(rng);
        }
    }
    for (const auto& b : bursts) {
        const auto last = b.chan_hi == 0 ? band.nchans : b.chan_hi;
        for (SizeType c = b.chan_lo; c < last; ++c) {
            const double f     = 0.5 * (band.edge(c) + band.edge(c + 1));
            const double first = b.centre + band.delay(b.dm, f) -
                                 (0.5 * static_cast<double>(b.width - 1));
            const auto start   = static_cast<int64_t>(std::llround(first));
            for (int64_t t = std::max<int64_t>(start, 0);
                 t < std::min(start + static_cast<int64_t>(b.width),
                              static_cast<int64_t>(nsamps));
                 ++t) {
                out[(c * nsamps) + static_cast<SizeType>(t)] += b.amplitude;
            }
        }
    }
    return out;
}

/** The row a perfect search would write for `b`. */
inline search::Giant cutout_candidate(const CutoutBand& band,
                                      const CutoutBurst& b,
                                      float snr = 20.0F) {
    const auto last = b.chan_hi == 0 ? band.nchans : b.chan_hi;
    search::Giant g;
    g.snr          = snr;
    g.dm           = b.dm;
    g.filter_width = b.width;
    while ((SizeType{2} << g.filter_idx) <= b.width) {
        ++g.filter_idx;
    }
    // The last sample where the pulse leaves the band's lower edge.
    g.samp_idx = static_cast<SizeType>(
        std::llround(b.centre + band.delay(b.dm, band.edge(b.chan_lo)) +
                     (0.5 * static_cast<double>(b.width - 1))));
    g.begin         = g.samp_idx;
    g.end           = g.samp_idx;
    g.f_low         = static_cast<float>(band.edge(b.chan_lo));
    g.f_high        = static_cast<float>(band.edge(last));
    const bool down = band.foff < 0.0;
    g.chan_begin    = down ? band.nchans - last : b.chan_lo;
    g.chan_end      = down ? band.nchans - 1 - b.chan_lo : last - 1;
    g.plane         = last - b.chan_lo == band.nchans ? 0 : band.nchans;
    return g;
}

} // namespace frost::test
