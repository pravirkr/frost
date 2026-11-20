#pragma once

// 8-bit search input (`--waterfall-nbits 8`, docs/decisions.md "Noise model
// and masks"): the calibrated, unit-noise waterfall is handed to FDMTBoxcar
// as codes `kMean + kPerSigma * z`, rounded and clipped to [0, 255]. Masked
// channels and padding are zero in noise units, so they sit at kMean, the
// code dmt also gives channels a per-call mask kills. Shared by the host
// pipeline and the device kernels, so both quantise alike.

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FROST_WATERFALL_CODES_HD __host__ __device__
#else
#define FROST_WATERFALL_CODES_HD
#endif

namespace frost::prepare::codes {

/** dmt's `input_mean`: a whole number, as per-call masks on packed input
 * require. */
inline constexpr float kMean = 128.0F;

/** Codes per noise sigma. A power of two, so `kPerSigma * z` is exact and
 * contraction cannot change the rounding; 8 keeps -16 to +15.9 sigma per
 * cell (narrow-band excision clips far below that) at a rounding noise of
 * 1/12 code^2, 0.13% of the noise variance. */
inline constexpr float kPerSigma = 8.0F;

/** rms of the codes of unit-variance input: the scale with the rounding
 * noise added in quadrature, `sqrt(kPerSigma^2 + 1/12)`. dmt's
 * `noise_sigma`. */
FROST_WATERFALL_CODES_HD inline constexpr float
noise_sigma(float per_sigma = kPerSigma) {
    // Newton's method on per_sigma^2 + 1/12 from per_sigma (above the root
    // after one step; converged to float precision in three).
    const double v =
        (static_cast<double>(per_sigma) * per_sigma) + (1.0 / 12.0);
    double r = per_sigma > 0.0F ? per_sigma : 1.0;
    for (int i = 0; i < 8; ++i) {
        r = 0.5 * (r + (v / r));
    }
    return static_cast<float>(r);
}

/** The code of noise-unit value `z`. */
FROST_WATERFALL_CODES_HD inline uint8_t quantise(float z,
                                                 float per_sigma = kPerSigma) {
    const float y = kMean + (per_sigma * z);
    const float c = y < 0.0F ? 0.0F : (y > 255.0F ? 255.0F : y);
    return static_cast<uint8_t>(floorf(c + 0.5F));
}

} // namespace frost::prepare::codes
