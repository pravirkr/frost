# Design decisions

The design choices frost starts from. They are settled; changing one is a
deliberate decision recorded here in the same change.

## Search

- dmt's `FDMTBoxcar` does streaming FDMT (Zackay & Ofek 2017), analytical
  matched filtering and peak finding. Candidates keep dmt's absolute sample
  indices.
- `--subband-levels d` searches every depth up to `d`, each halving the
  bands of the one before, with staggered bands across their boundaries
  (1, 4, 11, 26, 57 planes for d = 0..4). Any depth dmt's plan allows is
  accepted (one short of the FDMT tree's depth).
  Non-power-of-two channel counts split top-down into balanced halves.
- One user-provided `--detect-thresh` applies to every plane at every depth.
- Peaks are reduced per excursion per width (`per_width`) by default.
- Boxcar filters are the default; trapezoids (`--trapezoid`) are opt-in.

## Noise model and masks

- Every active channel is calibrated to zero mean and unit noise; masked
  channels are zero.
- Channel masks change the noise model inside dmt, per gulp and per row.
  There is no global rescaling of active channels.
- Unfinished candidates are held until dmt's candidate frontier minus
  `(cand_sep_time + 1) * boxcar_max`. End of input calls `drain()`.
- FDMTBoxcar does no preprocessing: it takes a block and returns
  candidates, and its S/N assumes white input. Making the input white is
  frost's job, before FDMT.
- The time baseline is frost's per-channel calibration in
  `baseline_length` windows (2 s). Removing a linear baseline from every
  channel equals removing it from every dedispersed series (Heimdall's
  2 s baseline), and it is unaffected by a pulse, which is weak in any one
  channel. There is no separate detrending stage: on Parkes UWL, extra
  per-channel baselines of 0.5–4 s left the dedispersed noise unchanged
  once polynomial zero-DM was on (the remaining excess is shared across
  channels).
- Noise shared across channels at millisecond timescales is removed with
  zero-DM filtering. On wide bands, `--rfi-zero-dm poly` (a per-sample
  polynomial across the band) is the mode for it; zdot fits one spectral
  shape per block and leaves fluctuations whose shape changes with time.

## RFI and calibration

- Default RFI is narrow- and broad-band excision with neighbour fill.
  Channel moments and IQRM (Morello et al. 2022) are opt-in. Every strategy
  has its own switch.
- Narrow-band excision uses each channel's robust bandpass and rms.
  Statically zapped channels are excluded from every statistic and filled.
- The broad-band detector's scale is the exact MAD of the full series.
- A channel is dead only if it has zero variance in every window and is
  constant over the block. Zero variance in some windows means unmeasured
  there: left untouched and never flagged.
- Each channel and window is calibrated from its own robust fit (remedian
  seed, Rousseeuw & Bassett 1990, then clipped refinement).
- Blocks shorter than 64 spectra reuse the last reliable calibration, mask
  and zdot coefficients.
- Kill files are strict sigproc 0/1 files: one line per channel in stored
  order, `#` comments allowed, any other token or a channel-count mismatch
  is an error. They merge into `zap_chans` and are mirrored under `--fswap`.
- Non-finite input is rejected, never repaired.
- Search-mode PSRFITS is decoded to Stokes I and requantised to 8 bits by
  default, for real-time and offline searches alike: it keeps a quarter of
  the float32 input memory and I/O, worth the few percent of S/N the second
  quantisation costs. `--psrfits-nbits 32` stays available.

## Candidates

- The optional rate limit applies per plane, after the engine.
- Within a plane, candidates are clustered friends-of-friends on time, DM
  trial and width, with a physical DM tolerance
  `cand_sep_dm_smear * widest_width * dm_step(band)`, then a seeded pass
  lets bright clusters absorb weaker DM wings. Members must share plane and
  channel extent.
- Every member of an unfinished group is kept across gulps, bounded by
  `max_pending_candidates`; overflow is an error.
- Sub-band association is transitive by default (`--subband-dedup
  seeded` is selectable). The written row keeps the widest band's
  coordinates and appends the strongest member's.
- Sub-band rows are deduplicated across gulps: a row is held, with its
  dedup group, until the engine frontier passes its time plus the delay
  from its band's bottom edge to the searched band's at the largest DM the
  dedup gate accepts. Narrow-band candidates are written up to one
  dispersion delay late; one pulse is never split into rows by a gulp
  boundary.
- A sub-band search sizes `max_candidates` to the per-trial stores of
  every DM row each plane searches (from the plan) under `keep_brightest`, and with the default gulp starts at the
  shortest gulp the dispersion delay allows: device memory grows with the
  plane count, and a longer gulp gains little speed there.
- `.cand` files have 23 tab-separated columns; the first nine follow the
  common single-pulse layout.

## Packaging

- Installs are network installs: CMake fetches the pinned dependencies
  through CPM at configure time. Offline builds and builds against system
  copies of those dependencies are not supported install paths
  (`FROST_USE_SYSTEM_DEPS` stays a developer option), and frost is not
  published to a package-manager channel (conda-forge, Spack,
  distributions).
- frost is for users of the `frost` CLI. `cmake --install` installs the CLI
  alone; libfrost, its headers and the CMake package are opt-in
  (`FROST_INSTALL_LIBRARY`) for the rare advanced user. There are no Python
  bindings, and none are planned.
- `environment.yml` is the one convenience: a conda environment with the
  system dependencies (compilers, CMake, HDF5, FFTW, OpenMP), for a local
  build and `cmake --install` into that environment.
- A release is a `vX.Y.Z` git tag matching `project(VERSION)`, published as
  a GitHub release. There are no separate source tarballs or binaries.
- User documentation is a Read the Docs site about the CLI, with no API
  reference. `README.md` is a short landing page that links into it.
- CI minutes are scarce: CI builds and tests the CPU code on Linux runners
  only. No CUDA, HIP, conda or container jobs; those paths are checked by
  hand.

## Platform

- One helper derives the frequency axis for both dedispersion and band
  extents.
- On GPU runs, each raw block read by psrio is uploaded once, and RFI
  excision, normalization and the search all run on the device; the data
  block never comes back to the host. Only reductions (per-sample series,
  per-channel sums, counts) are downloaded, for decisions made by the same
  host code as `RFICleaner`. Candidate processing and output stay on the
  host. Every RFI strategy, on every input sample type, runs on the
  device.
- Device RFI parity with `RFICleaner::execute_normalized` (the CPU
  pipeline's path, which cleans in float): identical channel masks, time
  flags and counts, normalized output within `kFloatFillAbsTol`, and the
  same real-data candidates within 1% S/N.
