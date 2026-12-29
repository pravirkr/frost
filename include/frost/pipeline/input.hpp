#pragma once

#include <psrio/baseband.hpp>
#include <psrio/block_source.hpp>

#include <frost/common/config.hpp>

namespace frost::pipeline {

/**
 * Opens one intensity stream from `input`. `input.files` are, in time
 * order, one Breakthrough Listen HDF5 filterbank (by name or bytes), or one
 * or more contiguous search-mode PSRFITS files (`.sf`, `.fits`, `.sfits`),
 * or one or more contiguous sigproc filterbanks; psrio rejects gaps and
 * header mismatches. PSRFITS is decoded to calibrated float32 Stokes I. A
 * PSRDADA key opens that ring.
 * `input.beam` selects the HDF5 beam axis (0-based) and is ignored otherwise.
 */
psrio::BlockSource open_input(const config::InputConfig& input);

/** MJD of the stream's first sample: the header's start time, or UTC_START
 * where the header has no MJD (a PSRDADA ring). 0 when neither is known. */
double start_mjd(const psrio::BlockSource& source);

/** The observation's header in sigproc terms, for every kind of input. An
 * HDF5 filterbank's own attributes (machine, pointing, frame, beams) are
 * included; `tstart` follows `start_mjd()`. */
psrio::formats::sigproc::FilterbankHeader
observation_header(const psrio::BlockSource& source);

/**
 * Opens one baseband stream for `frost baseband` from `input.files`: GUPPI
 * RAW files of one scan, every bank's files in one list in any order. psrio
 * groups them into banks by OBSFREQ, orders each bank by PKTIDX, joins
 * frequency-contiguous banks and trims them to their common time span.
 * `baseband.freq_range` keeps only the subbands whose centre lies in it,
 * skipping the rest on disk. The stream must be complex dual-polarisation
 * voltages from one antenna, at 2, 4 or 8 bits.
 */
psrio::BasebandSource
open_baseband_input(const config::InputConfig& input,
                    const config::BasebandConfig& baseband);

} // namespace frost::pipeline
