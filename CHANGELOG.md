# Changelog

All notable changes to frost are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and frost uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a
minor release may change the command-line interface, the `.cand` format or
the library API.

## [Unreleased]

### Added

- `frost baseband`: coherent search of GUPPI RAW voltages with dmt's
  `CohFDMTBoxcar`, with its own options. Pass every bank's files of a scan;
  `--sideband` and `--tsamp` are required, `--freq-range` keeps only the
  subbands in range, `--boxcar-max` defaults to 128, and `--async-io` reads
  ahead on a background thread by default. The candidates go through the same
  clustering and `.cand` output, and `--provenance` records the stream and
  the search plan (`[baseband]` configuration table). RFI is found in an
  edge-aligned zero-DM view of the voltages with the search's channels
  (`n_p` in `[1, 4096]`), by the view-applicable `[rfi]` channel and time
  strategies (`moments` and `iqrm` on by default, configurable via CLI flags
  or TOML): flagged times and samples the recorder lost are replaced with
  matched noise, and flagged channels are masked per search block. Blocks
  default to 50% new output (falling back to 25% with a warning when device
  or host memory cannot hold them), planned without allocating engine buffers.
- `--nthreads` (`dedisp.nthreads`, default `1`): explicit OpenMP thread
  count on `--device cpu`, overriding `OMP_NUM_THREADS`. On `cuda` and
  `hip`, `nthreads` is fixed to `1` (values above `1` are clamped with a
  warning) and multi-beam runs step through beams on one host thread, so GPU
  jobs need only one CPU core.
- `--beam-files` (and `--beam-dada-keys` for PSRDADA rings): several
  beams of one observation searched by one process, one search per beam on a shared device and memory budget, each
  writing to `<output-dir>/beam<k>`; frost reports each gulp cycle's wall
  time for real-time checks.
- Search-mode PSRFITS input (`.sf`, `.fits`, `.sfits`), decoded directly to
  calibrated float32 Stokes I without requantising (streaming raw 8- and 16-bit
  bytes directly to the GPU for on-device decode on CUDA/HIP; users who want
  8-bit or lower-bit input requantise with `psrio digifil` first).
- Automatic DM-binned spatial indexing in within-plane clustering (`chain` and
  `seeded`), giving identical cluster labels with an order-of-magnitude
  speedup on high-DM-count RFI-heavy bands on 1 host core.
- Automatic sub-band gulp floor now keeps at least four calibration windows
  (`4 * baseline_length`) unless memory requires shrinking to `floor_gulp`,
  sub-band post-processing skips narrow sub-band planes (`subband_level > 0`)
  with fewer than 25% active channels, `--rfi-iqrm` masks deep out-of-band
  receiver rolloff (< 5% of passband 90th-percentile RMS), and startup warns
  when `--rfi-broad-boxcar-max > 1` exceeds 25% of the minimum-DM dispersion
  sweep.
- Several contiguous sigproc or PSRFITS files searched as one stream:
  repeat `--file` or list the files after it.
- `--dm-max-snr-loss`: space DM trials by dmt's S/N-loss rule, which
  models every channel and coherent dedispersion (now the default).
- `--coherent-dm DM|auto` for coherently dedispersed channels (`auto`
  reads PSRFITS `CHAN_DM` or sigproc `refdm`), and `--subband-max-snr-loss`
  to search only the sub-band DM trials needed at that loss. `run.toml`
  records the input's reference DM and the coherent DM used.
- `--overflow-policy keep_brightest|drop_new`: which detections are kept
  when a candidate capacity is reached. `keep_brightest` now uses dmt's
  soft-floor logarithmic width split (`width^2 <= boxcar_max` vs wider) per
  DM row so wide-boxcar red noise cannot evict narrow bursts while lending
  unused slots across bands.
- Tightened `CandidatePostprocessPlan::estimate_memory()` and capped the
  automatic `max_pending_candidates = 0` ceiling at `min(max_candidates,
  1048576)`, cutting inflated sub-band host memory estimates ~3-4x while
  preserving explicit `--max-pending-candidates` overrides.
- `--rfi-zero-dm poly` (`--rfi-zero-dm-degree`, default 8): removes, at
  every time sample, a smooth polynomial fit across the band. It also
  removes broadband fluctuations whose spectral shape changes with time,
  which zdot cannot; on Parkes UWL these made noise add up along
  dispersion sweeps.
- `--waterfall-nbits 8` hands the search the cleaned waterfall as 8-bit
  codes (8 per noise sigma, clipped beyond 16 sigma) instead of float32,
  for small GPUs. On a GPU each block is cleaned straight into codes, a
  chunk at a time. A depth-4 Parkes UWL search then runs with
  `--memory-mib 7168` (5.7 GiB of device memory; float32 needs at least
  10308), and at 10240 it is twice as fast as float32 near its minimum. Each detection's S/N
  moves by about 0.04 sigma (the UWL FRB: 53.97 instead of 54.02), so
  rows near the threshold can differ. The default stays float32.
- Practical usage guide (`docs/user_guide/usage.md`) covering receiver-agnostic
  flag recipes and tuning rules for RFI, sub-bands, coherent DM, and concurrent
  GPU batch runs.
- `-v` logs the FDMT path FDMTBoxcar planned (chunk and search latency)
  and the smallest `--memory-mib` that plans at the gulp; a refused memory
  limit names it too. `--profile` adds a table of detections and drops per
  searched plane for a sub-band search.
- A PSRFITS file whose `NSTOT` is shorter than its rows is reported:
  frost reads only `NSTOT` samples, as the standard says, and now warns how
  much of the file it leaves out (CryoPAF files with `NSTOT` 65536 held
  20 times more).
- `--cluster-mode seeded` clusters each plane around its brightest
  detections (each takes those within the clustering tolerances of
  itself) instead of friends-of-friends. On a bright pulsar the default
  chains successive pulses through their DM wings and writes few of them;
  seeded clustering keeps them apart, at the cost of more rows. It selects
  `--subband-dedup seeded`. The default stays `chain`.

### Changed

- `.cand` DMs (columns 6 and 20) are written with six decimals.
- **Breaking (results):** DM trials are spaced by dmt's S/N-loss rule at
  `--dm-max-snr-loss 0.1` by default (provisional, to be calibrated with
  injections) instead of `--dm-tol`, which now applies only with
  `--dm-max-snr-loss 0`. On Parkes UWL (704–4032 MHz) the old rule could
  lose up to 16% S/N between trials; the new grid has about 20% more
  trials there. Its last trial is `--dm-max` (the old rule could overshoot
  it), so a DM range under one sample of delay is refused.
- **Breaking (results):** a full candidate buffer keeps the brightest
  detections (`--overflow-policy keep_brightest`, `--max-cands-per-dm 16`;
  was the first ones and 4096). Under the old policy a finer DM grid on
  Parkes UWL dropped an FRB.
- **Breaking (library and configuration):** `InputConfig::sigproc_file`
  is now `files`, a list. The TOML key `sigproc_file = "x.fil"` is still
  read as one file; `run.toml` records `files`.
- "Pending candidate capacity exceeded" now also names the remedies for a
  bright periodic source: a longer `--nsamps-gulp` or `--cluster-mode
  seeded`. The user guide documents both for bright pulsar fields, and
  recommends ranking candidates on `snr_best` and `dm_best`.
- `--subband-levels` accepts any depth the channel count allows (it was
  limited to 2): depth 4 searches 57 planes, down to sixteenths of the band.
- **Breaking (configuration):** a CPU run uses 1 thread unless `--nthreads`
  (`dedisp.nthreads`) asks for more; `OMP_NUM_THREADS` no longer sets the
  thread count.
- Within-plane host clustering runs in parallel across sub-band planes when
  `--nthreads` > 1 on CPU, producing the same candidates in the same order
  as a single thread.
- A sub-band search with `--overflow-policy keep_brightest` raises
  `--max-candidates` to `--max-cands-per-dm` detections for every DM row
  each plane searches, so the call-wide limit no longer drops detections the
  per-trial stores kept (depth 4 on Parkes UWL dropped up to 591k per
  call). With the default gulp, a sub-band search keeps 262144 when that fits
  within half the memory pool, and otherwise shortens toward
  `max(floor_gulp, 4 * baseline_length)` (shrinking to the dispersion-delay
  floor when memory is tight).
- On a GPU, every RFI strategy now runs on the device, on every input
  sample type including float32: each block is copied to the device once
  and never comes back to the host. Device RFI masks and flags the same
  channels and samples as the CPU cleaner and cleans in float like it. On
  a Parkes UWL file with the recommended options a GPU run takes half the
  time and 2.8 GB of host memory instead of 16 GB, with the same
  candidates.
- Sub-band searches need a gulp less memory: the end of input no longer
  stages a gulp of zeros on the host and the device. A depth-4 Parkes UWL
  search now runs with `--memory-mib 12288` (10.0 GB of device memory,
  2.3 GB of host memory; it needed 16 GiB, with 5.9 GB of host memory at
  the end of input). Startup is faster too: about 2 s instead of 12 s
  before the first gulp.
- GPU runs check host memory as well as device memory. The default gulp is
  shortened until both fit (host memory includes the job's cgroup limit),
  instead of the job being killed when RFI excision runs on the host. An
  explicit `--nsamps-gulp` is kept, with a warning.
- The dedispersion engine's memory budget is the device (or host) memory
  available, or `--memory-mib`, less frost's own buffers. It was a fixed
  10 GiB without `--memory-mib`, and the whole limit on top of frost's
  buffers with it. `-v` logs what the engine allocated.
- A refused memory limit names frost's own share and what FDMTBoxcar
  needs, instead of a total that left FDMTBoxcar out.
- Sub-band rows are aligned in time at any DM between the two rows' DMs
  before merging, instead of the wider row's DM only. A Parkes UWL FRB
  whose 1536–3200 MHz emission fits a DM 3.6 higher was written as two
  rows; it is now one.
- Memory planning uses dmt's exact estimate of the dedispersion engine
  instead of a conservative bound (8.0 GiB against 1.1 GiB used on Parkes
  UWL). A full-band UWL search now runs within `--memory-mib 10240`.
- Pinned upstream dependencies to `dmt v0.9.5` (device-only GPU memory budget
  with unified `MemoryBudgetError`, kill masks without a staging copy,
  `chan_dm` plans, `generate_dm_grid()`, `FDMTBoxcar::estimate_memory()` and
  `estimate_minimum_memory()`, `OverflowPolicy::kKeepBrightestByWidth`,
  `RawCandidate::flags`, and the coherent baseband engines `CohFDMTBoxcar` and
  `BasebandFilterbank`) and `psrio v0.7.5` (`pread` bounded read-ahead,
  multi-file time sorting, GUPPI RAW baseband streaming and stitching, and raw
  PSRFITS calibration/sample streaming).

### Fixed

- Sub-band rows of one pulse are merged when the engine reports them in
  different gulps. A narrow sub-band times a pulse at its own lowest
  frequency, up to one dispersion delay before the full band, and was
  written as a separate row, such as a 95σ row 2.3 s before a UWL FRB.
  Rows that a later detection could join are held until it cannot.
- Broad-band excision with `--rfi-broad-boxcar-max` above 1 normalises each
  boxcar width by its own measured noise. It assumed white noise, and on
  Parkes UWL data at width 64 it replaced about a third of every gulp,
  halving an FRB's S/N (27.4σ, now 52.4σ). frost now warns when RFI
  excision replaces more than 5% of a gulp's time samples.
- A run no longer fails at the first gulp whose RFI mask changes ("per-call
  kill masks need ... more, over max_memory_bytes"): the memory each
  changed mask needs is planned and reserved before the search starts.
- Channels railed at one value with rare excursions (2-bit PSRFITS after
  requantisation, such as GPS bands) no longer reach S/N 1e14: the
  bandpass scale stopped at the rounding residue of identical samples.
  Its estimate now stops at the last clip with a real spread.
- A flagged time sample refilled from a sample in another calibration
  window is carried over in noise units. It copied the raw level, which
  input with per-row scales (PSRFITS `DAT_SCL`) turned into cells of
  hundreds of sigma.
- A CUDA build no longer links the bundled `libpsrdada` against the CUDA
  runtime, so an installed `frost` starts without the CUDA library path.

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

[Unreleased]: https://github.com/pravirkr/frost/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pravirkr/frost/releases/tag/v0.1.0
