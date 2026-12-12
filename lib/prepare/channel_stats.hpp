#pragma once

// Per-channel statistics shared by RFICleaner and DeviceRfi: the moment
// sums each backend accumulates per (window, channel), the host-compiled
// decision that turns them into dynamic channel flags (spectral moments,
// IQRM, mask growth), and the polynomial zero-DM basis. Both cleaners call
// the same code, so equal sums give equal masks and the same basis.

#include <cstdint>
#include <span>
#include <vector>

#include <frost/common/policies.hpp>
#include <frost/prepare/rfi.hpp>

namespace frost::prepare::detail {

/** Largest power of five not exceeding count; zero has no such power. */
constexpr SizeType largest_power_of_five_leq(SizeType count) noexcept {
    if (count == 0)
        return 0;
    SizeType power = 1;
    while (power <= count / 5)
        power *= 5;
    return power;
}

} // namespace frost::prepare::detail

namespace frost::prepare::rfi::detail {

/** Sums of z = (x - loc) / scale over one window of one channel. */
struct MomentSums {
    double n   = 0.0;
    double s1  = 0.0;
    double s2  = 0.0;
    double s3  = 0.0;
    double s4  = 0.0;
    double lag = 0.0; // sum of z_t * z_{t-1}
    double nc  = 0.0; // clipped (|z| <= clip) sums
    double c1  = 0.0;
    double c2  = 0.0;
};

/**
 * Masks channels flagged by the enabled moment tests, IQRM and mask growth
 * (docs/rfi.md "Moments", "IQRM", "Mask growth"). `moments` and `scale`
 * are `nwin * nchans`, window-major; `partly_unmeasured[c]` is 1 when some
 * window of `c` had no rms. Clears `mask[c]` for every flagged channel and
 * fills `chans_moments`, `chans_iqrm` and `chans_grown` in `report`.
 */
void flag_channels_from_moments(const RfiConfig& cfg,
                                SizeType nchans,
                                SizeType nwin,
                                std::span<const MomentSums> moments,
                                std::span<const float> scale,
                                std::span<const uint8_t> partly_unmeasured,
                                std::span<uint8_t> mask,
                                RfiReport& report);

/**
 * Basis of `--rfi-zero-dm poly`: Legendre polynomials of the channel
 * position up to `degree`, orthonormalised over the `active` channels
 * (modified Gram-Schmidt, twice). Channels are in FDMT order (low
 * frequency first). Returns `nterms * active.size()` values, term-major;
 * terms that vanish over the active channels are dropped.
 */
std::vector<float> poly_zero_dm_basis(std::span<const uint8_t> active,
                                      SizeType degree);

} // namespace frost::prepare::rfi::detail
