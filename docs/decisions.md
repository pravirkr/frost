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
- Boxcar filters are the default; trapezoids (`use_trapezoid`) are opt-in.

## Noise model and masks

- Every active channel is calibrated to zero mean and unit noise; masked
  channels are zero.
- Channel masks change the noise model inside dmt, per gulp and per row.
  There is no global rescaling of active channels.
- `--waterfall-nbits 8` hands FDMTBoxcar the calibrated waterfall as
  8-bit codes `128 + 8 z`, rounded half up and clipped to [0, 255]; dmt
  reads them as packed input with `input_mean` 128 and `noise_sigma`
  `sqrt(64 + 1/12)` (the rounding's variance in quadrature). Masked
  channels and padding sit at 128, the code dmt gives channels a per-call
  mask kills. Eight codes per sigma is a power of two (the product is
  exact, so the code never depends on FMA contraction), costs 0.04-0.1% of
  an injected pulse's S/N (rounding: 1/12 code^2 is 0.13% of the variance),
  and clips a cell only beyond 16 sigma, far above the narrow-band
  excision threshold; 4 codes per sigma cost 0.25%, 16 clip at 8 sigma
  (calibration study "8-bit waterfall codes cost injected pulses little
  S/N"). On real data each detection's S/N moves by the rounding noise
  alone, about 0.036 sigma rms with no bias (Parkes UWL depth 4: 0.034
  rms, mean -0.002), so rows near the threshold differ between the two.
  The default stays float32; 8 bits is for small GPUs, where the waterfall
  is frost's largest device buffer. The device cleans each block into codes
  in time chunks (at least 16384 samples, four time-fill radii) with a
  halo of the fill radius, rather than keeping a float block beside the
  codes: on Parkes UWL depth 4 this halves the smallest budget (5367 MiB
  instead of 10308 for float).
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
  is an error. They merge into `zap_chans`.
- Non-finite input is rejected, never repaired.
- Search-mode PSRFITS is always decoded to calibrated float32 Stokes I (never
  requantised inside frost), avoiding second-quantisation S/N loss and host
  requantisation work. On CUDA and HIP, time-major search-mode PSRFITS (1-, 2-,
  4-, 8-, and 16-bit) streams raw stored bytes through a small pinned host
  chunk ring (`<= 2 x 64 MiB`) directly to the GPU and decodes on device into
  `DeviceRfi`'s float32 input buffer, overlapping gulp N+1 reads and decode
  with gulp N search; non-time-major layouts fall back to host float32 reads.
  On the
  CPU, the PSRFITS reader thread stays on 1 OpenMP thread (multi-thread
  `pread` regresses on KVM nodes while 1 thread saturates storage). Users who
  want an 8-bit or lower-bit search of PSRFITS requantise it first with
  `psrio digifil` and search the resulting filterbank.
- With `--rfi-iqrm`, channels whose robust block RMS falls below 5% of the
  passband's 90th-percentile RMS (deep out-of-band receiver rolloff, >13 dB
  drop) are masked automatically alongside high-RMS outliers, even when more
  than half the recorded band lies in the rolloff.
- When `rfi.broad.enabled` and `rfi.broad.boxcar_max > 1` with `dm_min > 0`,
  startup warns if `boxcar_max` exceeds 25% of the minimum-DM dispersion sweep
  across the active band (to guard against self-zapping bright bursts at high
  frequency or low DM).

## Candidates

- There is no rate limit: capping detections in arrival order dropped them
  whatever their S/N. The engine's capacities, which keep the brightest,
  bound a candidate storm.
- Within a plane, candidates are clustered friends-of-friends on time, DM
  trial and width (`cand_sep_filter` defaults to 6 so off-DM smeared wings of
  bright narrow pulses stay in one cluster), with a physical DM tolerance
  `cand_sep_dm_smear * widest_width * dm_step(band)`, then a seeded pass
  lets bright clusters absorb weaker DM wings. Members must share plane and
  channel extent. When a cluster's winner is broad, cluster-level
  narrow-excess rescue emits the brightest much-narrower member whose S/N
  exceeds `2 * snr_wide * sqrt(w_narrow / w_wide) + max(detect_thresh, 6)` so
  a narrow burst inside broad RFI is not lost. In sub-band dedup, a narrower
  sub-band may be at most one width step wider than its containing band, and
  group-level narrow-excess rescue likewise protects narrower bursts whose
  strongest group member is broad sub-band RFI.
- Every member of an unfinished group is kept across gulps, bounded by
  `max_pending_candidates`; overflow is an error.
- One setting, `cluster_mode`, selects how both passes group: `chain` (the
  default: friends-of-friends, then transitive sub-band association),
  `seeded` (both seeded; a transitive association would rejoin the events
  seeded clustering keeps apart) or `off`. The written row keeps the widest band's
  coordinates and appends the strongest member's.
- Bright periodic sources do not change the defaults (chain clustering,
  transitive association, `per_width` peaks). `--cluster-mode seeded`
  stays an opt-in for such fields, best with `--peak-mode across_widths`;
  it is not the default because it splits a bright burst into several
  rows. `across_widths` is not recommended with chain clustering, which
  can then join a burst to a pulsar's wing cluster.
- The sub-band dedup DM window (`cand_sep_dm_smear` x widest boxcar x
  narrow-band DM step) stays. Wing rows of bright pulsars are accepted
  and left to known-source filtering downstream; a narrower window would
  risk splitting band-limited bursts.
- `.cand` columns 1-13 stay the widest band's: its S/N is the one with
  the fewest trials. Rank and threshold on `snr_best` and `dm_best`; the
  format does not change.
- A full pending store stays an error. Its message names the remedies
  for bright periodic sources (a longer gulp or seeded clustering).
- The last, short gulp stays zero-padded and ended with dmt's `drain()`;
  `drain(tail, n_tail)` is not adopted unless an end-of-input defect
  shows up.
- Sub-band rows are deduplicated across gulps: a row is held, with its
  dedup group, until the engine frontier passes its time plus the delay
  from its band's bottom edge to the searched band's at the largest DM the
  dedup gate accepts. Narrow-band candidates are written up to one
  dispersion delay late; one pulse is never split into rows by a gulp
  boundary.
- A sub-band search sizes `max_candidates` to the per-trial stores of every
  DM row each plane searches (from the plan). The brightest detections are
  always kept, with dmt's `kKeepBrightestByWidth` soft-floor logarithmic
  width split (`width^2 <= boxcar_max` vs `width^2 > boxcar_max`,
  guaranteeing at least `ceil(q / 2)` narrow and `floor(q / 2)` wide slots
  per DM row while lending unused slots across bands) so wide-boxcar red
  noise cannot evict narrow bursts without adding extra CLI flags.
  When `max_pending_candidates` is left at 0, automatic pending capacity caps
  at `min(max_candidates, 1048576)` so sub-band host memory estimates stay
  realistic while leaving ample headroom over measured skewed-window carry.
  With the default gulp, it keeps 262144 when that fits comfortably within
  half the memory pool (avoiding short-gulp clustering blowup on RFI-heavy
  bands), and otherwise drops toward `max(floor_gulp, 4 * baseline_length)`
  (rounded to 1024; tight pools still shrink down to `floor_gulp`).
- In sub-band post-processing, sub-band planes (`subband_level > 0`) with
  fewer than 25% unmasked channels in a gulp are skipped before clustering so
  narrow zap-edge slivers do not emit single-channel artefacts; full-band
  depth 0 is never skipped.
- Cutouts are selected by S/N, DM, width and member count, and by the limit
  per gulp in a running search. Suppressing weaker off-DM echoes of brighter
  candidates from the `.cand` columns alone was tried and removed: without the
  data, such a rule cannot bound the S/N of echoes of concentrated-spectrum
  RFI without risking real bursts.
- Static channel zaps (`zap_chans`, `zap_freqs`, `--kill-file`) are forwarded
  to `dmt::plans::generate_dm_grid()` as `kill_mask` in ascending frequency
  order (when at least two channels remain active) so edge zaps reduce DM
  trials automatically.
- `.cand` files default to 23 tab-separated columns without a header; the
  first nine follow the common single-pulse layout. `--cand-format extended`
  (`output.cand_format = "extended"`) is an opt-in 27-column layout with a `#`
  header adding `mjd_top`, `width_s`, `bw_best_mhz` and `subband_level`.
- Offline multi-beam coincidencing (`frost coincide`, `search::coincide_beams`)
  reuses `search::are_coincident` across overlapping frequency bands without
  cross-beam dispersion-delay shifts, leaving same-beam rows unmerged unless
  bridged by another beam, and flags events seen in more than `--max-beams`
  beams as RFI.
- Time/frequency downsampling is deliberately left upstream (e.g. `digifil` in
  offline and real-time pipelines) rather than adding a downsampling stage to
  frost.

## Cutouts

- Planes come from sums and counts of valid samples, not means. The DM-time
  plane adds up to 256 sub-bands equally spaced in 1/f^2, so that one DM
  offset smears them all equally, and every cell is `sum / sqrt(count)`.
  A mean of sub-bands would weigh a sub-band of few channels like one of
  many, and lose half of a flat burst's S/N on Parkes UWL.
- Wide pulses read a pyramid of sums over 4, 16, ... 1024 samples, aligned to
  the start of the input and stored as binary16 sums with 16-bit counts. A
  time bin is one, two or four blocks, and a block at most half a bin.
- The time bin is a power of two that puts two to four bins across the
  strongest member's width. The pulse centre, not the trailing edge that
  `.cand` records, is in bin 128. Delays count from the band's upper edge.
- The DM axis is half open with the candidate exactly on row 128. The default
  axis (`zoomed`) spans 128 bins of sweep either side, so the bow-tie looks
  the same at any DM and does not collapse at DM 0. It turns about the middle
  of the band in 1/f^2, which halves the sweep.
- FETCH's own axis (`fetch`) is an option and copies `your`: always 0 to
  twice the DM, turning about the top of the band, also where the bow-tie is
  wider than that or the DM is 0. Where the first and last row together sweep
  more than 1024 bins, the DM-time plane takes a longer time bin and is
  flagged. A wider axis at low DM would put the candidate off the middle row.
- Masks are exact per sample: a cutout that spans gulps with different masks
  counts each sample under its own gulp's mask.
- A running search keeps its recent data in host memory as 8-bit codes, also
  on a GPU: tens of seconds of a wide band do not fit beside the search on the
  device. This is the one exception to blocks staying on the device. The
  codes come down through a fixed pair of page-locked buffers; the first stage
  runs on the host and the rest on the device. Float waterfalls are quantised
  into the online cutout ring with zero-mean uniform RPDF dithering keyed on
  `(channel, sample)` (bit-identical on CPU and GPU) so coarsely quantised
  inputs do not accumulate coherent rounding bias across wide pulses. The ring
  is sized for the slowest candidate the search can report.
- Both online and offline cutouts record `data_zerodm_time` (`(N, ntime)` in
  consolidated shards, `(ntime,)` per candidate): the pre-zero-DM,
  pre-excision clipped band-mean time series captured from `RFICleaner` /
  `DeviceRfi` in a 1-channel host ring with the same time pyramid and aligned
  to `data_freq_time`, so broadband zero-DM RFI removed from the planes remains
  visible in `frost-plot` and `frost-view`.
- `frost cutout` keeps float data, on the device for a GPU run, and reads the
  input once. It cleans whole gulps at the search's gulp boundaries, so masks
  and replaced samples are the search's.
- All beams of a run share one `CutoutPlan` and one set of files. Each beam
  has its own ring. Cutouts are made one beam at a time after the beams have
  searched a gulp. Position, source, input file and start time are kept per
  beam (`beams` group), never as an attribute of a shared file.
- Files hold up to 24576 candidates in fixed-size, uncompressed datasets,
  written a chunk of 32 candidates at a time under a temporary name and
  renamed when complete. One file per candidate is an option, for tools
  that want it: 10^5 small files are a burden on a shared file system.
- A file says how to read its planes: bands cut out, DM axis and pivot, and the
  candidate's row and time bin. A per-candidate file describes the band it
  shows: `fch1`, `nchans` and `tcand` are those of a sub-band. `dm_opt` and
  `snr_opt` are -1, since nothing is measured again on the cutout.
- `subband_level` follows from the channel range alone, so that a search and
  `frost cutout`, which reads `.cand` files, record the same.
- Binary16 is described to HDF5 field by field, because HDF5 names it only
  from 1.14. Values saturate at 65504, so no infinity is written.
- One process-wide lock covers every libhdf5 call, those of HDF5 input
  included: libhdf5 is often built without thread safety. It is never held
  while waiting for a buffer.
- A live input never waits for the disk: when every buffer is in use, cutouts
  are dropped and counted. File input waits.
- Plots, vetting and FETCH are a separate Python package, `python/`
  (`frost-tools`). frost itself stays free of Python, and the package installs
  on a laptop without a compiler. Loose scripts beside the binary would share
  no code and fail on missing imports at run time.
- `frost-view` serves a page to a browser instead of opening windows: it
  works through an SSH tunnel and needs neither X11 nor Qt. It reads the
  planes from the cutout files, so no plots have to be made first.
- The measured DM curve of a plot follows the pulse along the lean of the
  `fetch` axis, in a window as wide as the pulse. The expected curve is that
  of Cordes & McLaughlin (2003) with their constant for a Gaussian pulse,
  which is within 0.07 of a top-hat's too.
- `frost-fetch` prepares its input exactly as FETCH does, so its
  probabilities are those of FETCH on per-candidate files.

## Baseband search

- Coherent search of raw voltages is the `frost baseband` subcommand, with
  its own options. Bare `frost` stays the intensity search and its CLI is
  unchanged. An intensity-only setting (CLI or configuration file) is an
  error in baseband mode (`PipelineConfig::validate_baseband()`), and an
  intensity run refuses a non-default `[baseband]` table.
- The search is dmt's `CohFDMTBoxcar` with skewed input. An incoherent first
  pass is not part of the first version.
- `--sideband` and `--tsamp` are required. Headers do not record the
  sideband, and the time resolution sets the cost and the science, so
  neither has a default.
- psrio reads the voltages in recorded order into a ring in host memory, the
  same on every backend, using a background double-buffered reader thread by
  default (`async_io`, matching the intensity search's prefetch while keeping
  GPU compute at one thread). Each search block takes each subband from its own
  dispersion offset. On a GPU the block is uploaded once, on the pipeline's
  explicit stream (dmt's host-memory `execute` takes no stream). Blocks
  overlap, so a raw sample is uploaded more than once: an exception to the
  intensity rule in "Platform". A ring in device memory may come later.
- The last, short block is searched with `CohFDMTBoxcar::execute_tail()`,
  not zero-padded (unlike the intensity search's `drain()`).
- Channel zaps by index (`--zap-chans`, `--kill-file`) are refused: plan
  channels depend on `--tsamp`. `--zap-freqs` become sky-frequency notches
  on every block, which leave dmt's noise tables unchanged.
- A DM that two coarse trials compute is written by the trial that owns it
  (`CohFDMTPlan::get_row_owned()`). The owned rows are numbered without gaps,
  so DM adjacency in clustering spans coarse seams, and DMs come from
  `get_dm(k, r)` in double precision.
- RFI is found on a zero-DM view of each stretch of voltages (dmt's
  `BasebandFilterbank`, on the search backend) by the unchanged
  `RFICleaner`, on the host on every backend: a GPU run downloads the view.
  This is an exception to the rule in "Platform" that every RFI strategy
  runs on the device. Inside
  `CohFDMTBoxcar` the channels are already aligned at a coarse DM, so a
  zero-DM burst is smeared there; the view is the only place it is a spike.
- The view has the search's channels (`n_v` = `n_p` for any `n_p` in
  `[1, 4096]`), always. Both `BasebandFilterbank` and `CohFDMTPlan` use the
  same edge-aligned channel grid, so view channels map 1-to-1 to search
  channels.
- Channel RFI follows a two-pass model per search block: the analysis runs
  ahead, and each block gets one channel mask, all channels flagged in the
  data that block reads (per subband, its own read window). `CohFDMTBoxcar`
  refills its noise tables from the fine FDMT histogram (~0.5 ms per change at
  6144 channels and 6629 DM trials), so blocks default to `min_useful_fraction`
  0.5, falling back to 0.25 (with a warning) when device or host memory cannot
  hold 0.5. Planning uses `CohFDMTBoxcar::estimate_plan()` without allocating
  engine buffers; on GPU runs, cgroup-aware host memory may shorten the block
  from 0.5 to 0.25 and warns if even 0.25 exceeds 90% of available host memory
  (never refusing on host memory alone, matching the intensity search).
  `frost baseband` exposes the view-applicable RFI options on the CLI
  (`--baseline-length`, `--rfi-broad`, `--rfi-thresh`, `--rfi-broad-boxcar-max`,
  `--rfi-moments`, `--rfi-iqrm`; dropout, mask growth and Kadane-spectrum in a
  configuration file) and turns `moments` and `iqrm` on by default at
  their standard thresholds (4.0 and 3.0) unless the CLI or configuration file
  sets them.
- Candidate caps (`max_cands_per_dm`, `max_candidates`) remain per block and
  are not scaled with block length. With 0.5 blocks on scan 0006, `--boxcar-max`
  128 has 0 drops and 1024 drops from 115k (at 0.9) to 755.
- The cleaner's time flags
  and the recorder's gaps are written over in the ring with noise matched to
  each subband's polarisations and components, in the sample encoding,
  before any block reads them: dmt takes no time mask, and zeros would bias
  its channel statistics. The noise is seeded per stream sample, so it does
  not depend on how the stream is read. Cell-level strategies, fills and
  transforms do not apply.
- `--boxcar-max` defaults to 128 output samples in baseband mode (4096 in
  the intensity search), unless the command line or the configuration file
  sets it. On the first 22.9 s of scan 0006 of AGBT24B_066_01 (DM 495-525,
  21.85 us), before channel RFI was masked, every value from 256 up
  overflowed the pending candidates, while pure noise of the same geometry
  was clean at 1024: wide boxcars picked up narrow-band RFI.
- `.cand` DMs are written with six decimals in both modes. Fine coherent
  trials can be closer than six significant digits. An intensity DM is the
  shortest decimal of its float trial, so 411.1 is written as 411.100000.

## Dependencies

- dmt and psrio are taken as they are. frost asks them only for bug fixes
  and API extensions; their speed, numerics and other behaviour are
  accepted, and frost adapts to them or mitigates in its own code.

## Packaging

- Installs are network installs: CMake fetches the pinned dependencies
  through CPM at configure time. Offline builds and builds against system
  copies of those dependencies are not supported install paths
  (`FROST_USE_SYSTEM_DEPS` stays a developer option), and frost is not
  published to a package-manager channel (conda-forge, Spack,
  distributions).
- `frost --help` gives each option one line with its default; explanations are
  in the CLI reference. A repeated option takes its last value and lists
  collect every value. RFI options start with `--rfi-`, as their keys are
  under `[rfi]`; device and memory keys are in `[device]`, since they apply to
  the RFI excision as well as the search.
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
- On GPU intensity runs, each raw block read by psrio is uploaded once, and RFI
  excision, normalization and the search all run on the device; the data
  block never comes back to the host, except as 8-bit codes for the cutouts
  of a running search (see "Cutouts"). Only reductions (per-sample series,
  per-channel sums, counts) are downloaded, for decisions made by the same
  host code as `RFICleaner`. Candidate processing and output stay on the
  host. Every RFI strategy, on every input sample type, runs on the
  device.
- Execution takes three explicit parameters matching `dmt::Exec`:
  `--device` (`cpu|cuda|hip`), `--nthreads` (default `1`), and
  `--device-id` (default `0`). User input supersedes `OMP_NUM_THREADS`. On
  `cuda` and `hip`, `nthreads` is ignored and fixed to `1` (values above `1`
  are clamped and logged) so GPU cluster jobs need only one CPU core; on
  `cpu`, `device_id` is ignored and OpenMP loops use `nthreads`.
- Several beams of one observation run in one process (`MultiBeamPipeline`,
  `--beam-files`, repeated `-k`) sharing one `FDMTBoxcar` engine on the
  selected device through dmt's `BeamState` (`kDevice` on GPUs, `kHost` on
  CPUs), with one common gulp length and per-beam RFI, input and
  post-processing. Beams run sequentially in turn on every backend (using
  all `nthreads` on CPU and 1 host thread on GPU). Each beam's candidates
  equal those of a run of its own. (If a library caller passes heterogeneous
  per-beam search plans, `MultiBeamPipeline` falls back to independent
  engines.)
- Device RFI parity with `RFICleaner::execute_normalized` (the CPU
  pipeline's path, which cleans in float): identical channel masks, time
  flags and counts, normalized output within `kFloatFillAbsTol`, and the
  same real-data candidates within 1% S/N.
