# Changelog

All notable changes to frost are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and frost uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a
minor release may change the command-line interface, the `.cand` format or
the library API.

## [Unreleased]

### Added

- `--cutouts` writes a dedispersed frequency-time and DM-time plane of every
  candidate up to 30 ms wide (`--cutout-width-max`, `0` for no limit;
  `--cutout-members-min` also filters by cluster size) to HDF5 during the
  search, along with `data_zerodm_time` (the pre-zero-DM band-mean time
  series) and the full band as a third plane for sub-band searches.
  `frost cutout` does the same afterwards from a `.cand` file. Online 8-bit
  cutout codes quantised from float32 waterfalls (`--waterfall-nbits 32`, the
  default) use zero-mean RPDF dithering (bit-identical on CPU and GPU) to
  eliminate coherent rounding bias on coarsely quantised inputs;
  `--waterfall-nbits 8` reuses the search's undithered 8-bit codes. The files
  can be read by FETCH; `--cutout-dtype fp16` halves their size and
  `--cutout-layout per-candidate` writes one file per candidate. See the
  Cutouts page of the user guide.
- Static channel zaps (`--zap-chans`, `--zap-freqs`, `--kill-file`) now feed
  into dmt's DM-grid generator as its `kill_mask`, avoiding unnecessary DM
  trials when band edges are masked.
- `--cand-format extended` (`output.cand_format = "extended"`) writes a `#`
  header and four derived columns (`mjd_top`, `width_s`, `bw_best_mhz`,
  `subband_level`) to `.cand` files while keeping the 23-column `standard`
  layout as the default. `frost cutout` and `frost coincide` accept both.
- `frost coincide` (and `frost::search::coincide_beams`) performs offline
  multi-beam coincidencing across `.cand` files, flagging events seen in more
  than `--max-beams` beams as RFI and optionally writing filtered per-beam
  `.cand` files for `frost cutout`.
- Python tools for the cutout files, in `python/` (`pip install ./python`):
  `frost-plot` draws diagnostic plots, `frost-view` sorts candidates into
  real, RFI and ambiguous in a browser, and `frost-fetch` runs FETCH on whole
  cutout files.

### Changed

- frost builds against psrio 0.7.7 (0.7.6 before) and dmt 0.10.0.
- `search.cand_sep_filter` now defaults to `6` (was `3`) to collapse off-DM
  width wings of bright pulses, paired with narrow-excess rescue in both
  within-plane clustering and sub-band merging (and an upward sub-band width
  guard) so narrow bursts near broad RFI are preserved.
- `run.toml` records the cutouts of a run as `cutout_*`.
- Multi-beam runs (`--beam-files`, repeated `-k`) now share one `FDMTBoxcar`
  search engine across beams through dmt's `BeamState`, cutting device and
  host search-engine memory while keeping identical per-beam candidates.
- Time-major 1-, 2-, and 4-bit search-mode PSRFITS now streams through the GPU
  pinned chunk ring and decodes on the device alongside 8- and 16-bit data,
  cutting host memory on multi-beam packed PSRFITS runs.

### Fixed

- PSRFITS samples that are read on the host (non-time-major layouts on a GPU,
  and every CPU run) took a third gulp of host memory, which the memory check
  did not count, so that a run of several beams could exceed the memory of
  its job. They are now read 64 MiB at a time, and that is counted.
- A sub-band search held the candidates of a narrow top band for a DM range
  far beyond `--dm-max`, up to minutes on ultra-wide bands. They are now
  written as soon as no other band can still report the same event.
- `run.toml` gives the start MJD of a PSRDADA input, from its `UTC_START`.
- `frost_tools.analytics.ridge_bins` now uses the median active channel
  frequency rather than the $1/f^2$ midpoint, tracking the DM-time peak
  accurately on ultra-wide bands such as Parkes UWL (704–4032 MHz).

## [0.3.0] - 2026-12-28

### Changed

- frost builds against dmt 0.10.0 (0.9.5 before) and psrio 0.7.6 (0.7.5
  before). CUDA builds need CMake 3.25.2.
- Configuration values must have their key's TOML type: a boolean is no
  longer read as a number, nor a number as a boolean, nor a float as an
  integer. A whole number is still a valid float.
- `frost baseband` refuses `output.beam` and the RFI settings it never used
  (`rfi.fill`, `rfi.zero_dm`, `rfi.zero_dm_degree`,
  `rfi.kadane_channel`).
- `--benchmark` takes only the device, threads, async I/O and verbosity from
  the command line and configuration file; no other option alters it.
- `--cluster-mode off|chain|seeded` (`search.cluster_mode`) replaces
  `--cluster`, `--cluster-mode` and `--subband-dedup`. `seeded` also selects
  the seeded sub-band merging; `off` replaces `--no-cluster`.
- Every run ends with the number of detections and candidates, the file and
  the strongest candidate. `-v` logs a short plan and a line per gulp, and
  prints the stage times (as `--profile` did) without realtime factors; other
  details move to `-vv`.
- Only the per-gulp limit `search.max_candidates` warns when it drops
  detections. Those dropped by `--max-cands-per-dm` are counted in `run.toml`
  and at `-vv`.
- `frost --help` groups the options by topic, one line each, with their
  defaults.
- An option given more than once takes its last value instead of failing.
- `--rfi-narrow` and `--rfi-broad` replace `--clean-narrow` and
  `--clean-broad`, `--rfi-thresh` replaces `--rfi-tol`, and
  `--no-per-gulp-files` replaces `--single-file`.
- Configuration files: `device`, `device_id`, `nthreads` (from `[dedisp]`) and
  `memory_limit_mib` are in a new `[device]` table, and `baseline_length` is in
  `[rfi]`.
- `--benchmark` searches the DM trials of `--dm-max-snr-loss 0.1` and keeps
  the brightest 16 detections per DM trial, as a search does, so its timings
  do not compare with those of 0.2.0 and its candidates are repeatable.
- Repeating `-k`/`--dada-key` searches several beams, as `--beam-dada-keys`
  did.
- These settings keep their configuration key but have no option any more:
  `--cand-sep-time`, `--cand-sep-filter`, `--cand-sep-dm`,
  `--cand-sep-dm-smear`, `--max-candidates`, `--max-pending-candidates`,
  `--rfi-fill`, `--rfi-seed`, `--rfi-dropout`, `--rfi-mask-grow`,
  `--rfi-kadane-channel`, `--rfi-kadane-spectrum`, `--dm-pulse-width`,
  `--subband-max-snr-loss`, `--trapezoid`, `--async-io` and `--beam`.

- Library: `<frost/config/config.hpp>` is `<frost/common/config.hpp>`, and
  `<frost/dedisp/dedisp.hpp>` is `<frost/pipeline/dedisp.hpp>`, in namespace
  `frost::pipeline`. `run_benchmark()` is in `<frost/pipeline/pipeline.hpp>`.
- Library: `RFICleaner::execute()` cleans float32 data in place; it no longer
  takes packed integers. `execute_normalized()` still reads every depth.

### Fixed

- CUDA builds work with CUDA 12.4.
- A multi-beam search warns when it shortens the default gulp or may run out
  of host memory, as a single-beam search does.
- `frost baseband` caps `--memory-mib` by the memory that is available, as
  the other searches do.
- `nsamps_gulp = 262144` in a configuration file is kept as given, not
  shortened like the default.
- `--config` both before and after `baseband` is an error; both files used
  to be ignored.
- `frost baseband` applies `-v` to library messages and warns when a GPU run
  ignores `--nthreads`.
- Sub-band rows with a non-finite DM are never merged.
- A GPU run takes any `--baseline-length` the CPU does, and channels with an
  extreme float32 scale no longer give NaN.
- A refused `--nsamps-gulp` is told one that fits, and a GPU run of raw
  PSRFITS keeps a longer default gulp when host memory is tight.

### Removed

- `--fswap` (`input.fswap`): it reversed the channels together with their
  frequencies, so it only renumbered channels. frost reads either order.
- `--profile`: `-v` prints the stage times.
- `--rfi-equalize` (`rfi.equalize`): the search calibrates every channel
  afterwards, so it changed nothing that was searched.
- `--max-giant-rate` (`search.max_giant_rate`): it dropped detections in
  arrival order, whatever their S/N.
- `--overflow-policy` (`search.overflow_policy`): the brightest detections
  are always kept.
- The 0.1 names `--dedisp-backend` (use `--device`) and `[input].sigproc_file`
  (use `files`).
- The switches of the single channel moments (`rfi.moments.mean`, `std`,
  `skewness`, `kurtosis`, `autocorr`) and `rfi.iqrm.radius`: all five are
  always used, and IQRM compares channels up to a tenth of the band apart.
- Legacy `--dm-tol` (`dedisp.dm_tol`) and `--dm-nbits` (`dedisp.dm_nbits` /
  `DedispConfig::dm_dtype` / `dm_dtype_from_nbits()`): DM trial spacing now
  always uses `--dm-max-snr-loss` in `(0, 1)`, and FDMT always writes float32.

- Library: the headers `search/merge.hpp`, `search/rate_limiter.hpp`,
  `prepare/spectra.hpp` and `utils/stats.hpp`; `estimate_host_memory()`,
  `check_host_memory()` (use `check_memory()`) and `max_gulp_within()`;
  `RFICleaner::config()` and its copying `execute(in, out)`;
  `data_frequency_axis()`; `RunProfile::dedisp_steps`;
  `SearchConfig::overflow_policy`; the unused types, `from_nbits()`, `to_nbits()`
  and `to_sample_type()` of `common/policies.hpp`; and helpers that only frost
  itself used.

## [0.2.0] - 2026-12-10

### Added

- `frost baseband`: coherent search of GUPPI RAW voltages with dmt's
  `CohFDMTBoxcar`, with RFI excision in a zero-DM filterbank view, matched
  noise for flagged and lost samples, asynchronous reads and memory
  planning. Candidates use the same clustering and `.cand` output.
- Search-mode PSRFITS input (`.sf`, `.fits`, `.sfits`), decoded to float32
  Stokes I; on CUDA/HIP, 8- and 16-bit data are decoded on the device.
- Several contiguous sigproc or PSRFITS files searched as one stream.
- `--beam-files` and `--beam-dada-keys`: several beams of one observation
  searched by one process on a shared device and memory budget.
- `--nthreads` (`dedisp.nthreads`): CPU thread count; GPU runs use one
  host thread.
- `--dm-max-snr-loss`: DM trials spaced by dmt's S/N-loss rule.
- `--coherent-dm DM|auto` and `--subband-max-snr-loss` for coherently
  dedispersed channels.
- `--overflow-policy keep_brightest|drop_new`.
- `--rfi-zero-dm poly`: removes a smooth polynomial across the band at
  every sample.
- `--waterfall-nbits 8`: an 8-bit cleaned waterfall for small GPUs (S/N
  changes by about 0.04σ).
- `--cluster-mode seeded`: clusters around the brightest detections,
  keeping bright pulsar pulses apart.
- A practical usage guide (`docs/user_guide/usage.md`).
- `-v` logs the planned FDMT path and the smallest `--memory-mib` that
  fits; `--profile` reports detections and drops per sub-band plane.
- A warning when a PSRFITS file's `NSTOT` leaves rows unread.

## [0.1.0] - 2026-11-12

The first release, 0.1.0.

### Added

- `frost`, one command-line search for channelised intensity data:
  sigproc and Breakthrough Listen HDF5 filterbanks, and PSRDADA ring
  buffers on Linux.
- RFI excision with narrow- and broad-band excision on by default, and
  opt-in dropouts, channel moments, IQRM, Kadane runs, zero-DM, zdot,
  equalisation, static zaps and sigproc kill files.
- Streaming FDMT search with boxcar or trapezoid matched filters through
  dmt 0.8.0, on the full band and optionally on half and quarter
  sub-bands.
- Friends-of-friends candidate clustering, sub-band merging, and a
  23-column tab-separated `.cand` format.
- TOML configuration files, memory planning, stage profiles, `run.toml`
  provenance and a fixed synthetic benchmark.
- Experimental CUDA and HIP backends.
- `frost --version` with source revisions and build settings.
- Installation of the CLI with `cmake --install`; the library, headers and
  CMake package are opt-in with `FROST_INSTALL_LIBRARY`.
- User documentation on Read the Docs, and a conda `environment.yml`.
- The frost logo (a snowflake of FDMT merge trees), tagline lockup and
  favicon, generated reproducibly by `docs/logo-src/make_logo.py`.

[Unreleased]: https://github.com/pravirkr/frost/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/pravirkr/frost/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/pravirkr/frost/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/pravirkr/frost/releases/tag/v0.1.0
