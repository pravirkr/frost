# Changelog

All notable changes to frost are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and frost uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a
minor release may change the command-line interface, the `.cand` format or
the library API.

## [Unreleased]

### Removed

- Legacy `--dm-tol` (`dedisp.dm_tol`) and `--dm-nbits` (`dedisp.dm_nbits` /
  `DedispConfig::dm_dtype` / `dm_dtype_from_nbits()`): DM trial spacing now
  always uses `--dm-max-snr-loss` in `(0, 1)`, and FDMT always writes float32.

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

[Unreleased]: https://github.com/pravirkr/frost/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/pravirkr/frost/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/pravirkr/frost/releases/tag/v0.1.0
