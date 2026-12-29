# Changelog

All notable changes to frost are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and frost uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a
minor release may change the command-line interface, the `.cand` format or
the library API.

## [Unreleased]

## [0.4.0] - 2026-12-30

### Added

- `--cutouts` and `frost cutout`: dedispersed frequency-time and DM-time
  planes of each candidate in HDF5 files that FETCH can read, during the
  search or afterwards from a `.cand` file.
- `frost coincide`: matches candidates across the `.cand` files of several
  beams and flags events seen in many beams as RFI.
- `--cand-format extended`: a header line and four more `.cand` columns
  (`mjd_top`, `width_s`, `bw_best_mhz`, `subband_level`). The 23-column
  format stays the default.
- Python tools for cutout files, in `python/`: `frost-plot`, `frost-view`
  and `frost-fetch`.

### Changed

- psrio 0.7.7 (was 0.7.6).
- Several beams share one search engine, which takes less memory.
- 1-, 2- and 4-bit PSRFITS are decoded on the GPU, as 8- and 16-bit data
  are.
- `search.cand_sep_filter` defaults to `6` (was `3`), so the off-DM wings
  of a bright pulse stay in its cluster. A narrow burst inside broad RFI
  keeps a row of its own.
- Channels zapped with `--zap-chans`, `--zap-freqs` or `--kill-file` no
  longer count when the DM trials are spaced.

### Fixed

- PSRFITS data decoded on the host use less memory, and the memory check
  counts all of it.
- Sub-band searches of ultra-wide bands no longer hold back candidates of a
  narrow top band for minutes.
- `run.toml` gives the start MJD of a PSRDADA input.

## [0.3.0] - 2026-12-28

### Changed

- dmt 0.10.0 (was 0.9.5) and psrio 0.7.6 (was 0.7.5). CUDA builds need
  CMake 3.25.2.
- `--cluster-mode off|chain|seeded` replaces `--cluster`, `--no-cluster` and
  `--subband-dedup`.
- `--rfi-narrow`, `--rfi-broad` and `--rfi-thresh` replace `--clean-narrow`,
  `--clean-broad` and `--rfi-tol`; `--no-per-gulp-files` replaces
  `--single-file`; repeated `-k` replaces `--beam-dada-keys`.
- Configuration file only, no longer options: `--cand-sep-*`,
  `--max-candidates`, `--max-pending-candidates`, `--rfi-fill`,
  `--rfi-seed`, `--rfi-dropout`, `--rfi-mask-grow`, `--rfi-kadane-*`,
  `--dm-pulse-width`, `--subband-max-snr-loss`, `--trapezoid`, `--async-io`
  and `--beam`.
- Configuration files: `device`, `device_id`, `nthreads` and
  `memory_limit_mib` move to `[device]`, and `baseline_length` to `[rfi]`.
  Values must have their key's TOML type.
- `frost baseband` refuses `output.beam` and the RFI settings that it never
  used.
- Every run ends with a summary of its candidates. `-v` logs a line per gulp
  and the stage times; other details move to `-vv`.
- `frost --help` groups the options by topic. An option given twice takes its
  last value.
- `--benchmark` ignores all search options; its timings do not compare with
  those of 0.2.0.
- Library: `<frost/config/config.hpp>` is now `<frost/common/config.hpp>`,
  `<frost/dedisp/dedisp.hpp>` is `<frost/pipeline/dedisp.hpp>`, and
  `RFICleaner::execute()` cleans float32 data in place.

### Fixed

- CUDA builds work with CUDA 12.4.
- Multi-beam and baseband searches check and report memory as single-beam
  searches do.
- An explicit `nsamps_gulp = 262144` is kept, and a refused `--nsamps-gulp`
  is told one that fits.
- `--config` given both before and after `baseband` is an error; both files
  used to be ignored.
- Sub-band rows with a non-finite DM are never merged.
- GPU runs take any `--baseline-length` the CPU does, and extreme float32
  channel scales no longer give NaN.

### Removed

- `--fswap`, `--rfi-equalize`, `--max-giant-rate` and `--overflow-policy`,
  with their configuration keys, and `--profile` (use `-v`).
- `--dm-tol` and `--dm-nbits`: DM trials always follow `--dm-max-snr-loss`,
  and FDMT always writes float32.
- `--dedisp-backend` (use `--device`) and `[input].sigproc_file` (use
  `files`).
- `rfi.iqrm.radius` and the switches of single channel moments
  (`rfi.moments.mean`, `std`, `skewness`, `kurtosis`, `autocorr`).
- Library: `search/merge.hpp`, `search/rate_limiter.hpp`,
  `prepare/spectra.hpp`, `utils/stats.hpp`, `check_host_memory()` (use
  `check_memory()`) and other unused helpers.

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

[Unreleased]: https://github.com/pravirkr/frost/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/pravirkr/frost/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/pravirkr/frost/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/pravirkr/frost/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/pravirkr/frost/releases/tag/v0.1.0
