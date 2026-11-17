#pragma once

#include <psrio/block_source.hpp>

#include <frost/config/config.hpp>

namespace frost::pipeline {

/**
 * Opens one intensity stream from `input`. `input.files` are, in time
 * order, one Breakthrough Listen HDF5 filterbank (by name or bytes), or one
 * or more contiguous search-mode PSRFITS files (`.sf`, `.fits`, `.sfits`),
 * or one or more contiguous sigproc filterbanks; psrio rejects gaps and
 * header mismatches. PSRFITS is calibrated Stokes I, requantised to 8 bits
 * unless `input.psrfits_nbits` is 32. A PSRDADA key opens that ring.
 * `input.fswap` reverses channels on each block. `input.beam` selects the
 * HDF5 beam axis (0-based) and is ignored otherwise.
 */
psrio::BlockSource open_input(const config::InputConfig& input);

} // namespace frost::pipeline
