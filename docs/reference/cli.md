# CLI reference

```text
frost [OPTIONS]
```

Pass exactly one of `--file`, `--beam-files`, `--dada-key`, `--beam-dada-keys` or
`--benchmark`. Every other
option has a default. Options override the values of a `--config` file;
the *Key* column names the [configuration file](../user_guide/configuration.md)
key each one sets. Each switch also has a negated form, such as
`--no-fswap`, which is useful to override a configuration file.

`frost --help` prints the same list. A test in frost's suite checks that
every option it prints is documented on this page. The coherent search of
raw voltages is a subcommand with its own options: see
[Baseband search](#baseband-search).

## General

| Option | Default | Key | Description |
|---|---|---|---|
| `-h`, `--help` | | | Print the options and exit. |
| `--version` | | | Print the version, source revisions and build settings, and exit. |
| `--config FILE` | | | Load settings from a TOML file. Command-line options override it. |
| `-v`, `--verbose` | warnings only | `verbosity` | `-v` logs memory planning and one line per gulp; `-vv` adds stage timings. |
| `--benchmark` | | | Run the fixed synthetic benchmark and print its profile. |

## Input

| Option | Default | Key | Description |
|---|---|---|---|
| `--file PATH...` | | `input.files` | Input files in time order: one or more contiguous sigproc (`.fil`) or search-mode PSRFITS (`.sf`, `.fits`, `.sfits`) files, or one Breakthrough Listen HDF5 (`.h5`, `.hdf5`) filterbank. Repeat the option or list several paths. |
| `--beam-files PATH...` | | | One beam's input files, as for `--file`. Repeat the option once per beam to search several beams of one observation in one process; beam *k* writes to `<output-dir>/beam<k>`. |
| `--psrfits-nbits N` | `8` | `input.psrfits_nbits` | Bits searched from PSRFITS: `8` requantises the calibrated Stokes I, `32` keeps float32. |
| `--psrfits-rescale-clip X` | `0` | `input.psrfits_rescale_clip` | Sigma clip of the 8-bit PSRFITS rescale statistics; `0` uses the plain mean and variance. |
| `--input-beam N` | `0` | `input.beam` | 0-based beam of a multi-beam HDF5 file. Ignored otherwise. |
| `-k`, `--dada-key KEY` | | `input.dada_key` | PSRDADA ring-buffer key, hexadecimal, with or without `0x` (Linux). |
| `--beam-dada-keys KEY...` | | | PSRDADA keys, one per beam, searched as several beams of one observation in one process, as `--beam-files` does. |
| `--fswap`, `--no-fswap` | off | `input.fswap` | Reverse the channel order, searching the mirrored DM sweep. |

See [Inputs](../user_guide/inputs.md).

## Output

| Option | Default | Key | Description |
|---|---|---|---|
| `--output-dir DIR` | `.` | `output.output_dir` | Directory for `.cand` files and `run.toml`; created if needed. |
| `--per-gulp-files`, `--single-file` | single file | `output.per_gulp_files` | Write one `<utc>_<beam>.cand` per gulp instead of one `candidates.cand`. |
| `--beam N` | from the input | `output.beam` | 1-based beam number in per-gulp file names. |
| `--provenance`, `--no-provenance` | off | `output.provenance` | Write the effective settings and run metadata to `run.toml`. |
| `--profile`, `--no-profile` | off | `profile` | Print the stage profile at the end of the run. |

See [Candidates](../user_guide/candidates.md) and [Memory and
performance](../user_guide/resources.md).

## Gulps and memory

| Option | Default | Key | Description |
|---|---|---|---|
| `--nsamps-gulp N` | `262144` | `nsamps_gulp` | Samples per gulp. The default may be shortened to fit memory; an explicit value is not. |
| `--memory-mib N` | `0` (automatic) | `memory_limit_mib` | Memory budget in MiB: host RAM on a CPU run, device memory on a GPU run. |
| `--async-io`, `--no-async-io` | on | `async_io` | Read the next gulp while searching the current one. |
| `--baseline-length S` | `2.0` | `baseline_length` | Calibration and RFI window, seconds. |

## Device

| Option | Default | Key | Description |
|---|---|---|---|
| `--device NAME` | `cpu` | `dedisp.device` | `cpu`, `cuda` or `hip`. |
| `--dedisp-backend NAME` | | `dedisp.device` | Alias of `--device`. |
| `--nthreads N` | `1` | `dedisp.nthreads` | OpenMP threads on `cpu` (overrides `OMP_NUM_THREADS`; ignored and fixed to 1 on `cuda` and `hip`). |
| `--device-id N` | `0` | `dedisp.device_id` | GPU ordinal for `cuda` or `hip` (ignored on `cpu`). |

See [GPU runs](../user_guide/gpu.md).

## RFI excision

| Option | Default | Key | Description |
|---|---|---|---|
| `--clean-narrow`, `--no-clean-narrow` | on | `rfi.narrow.enabled` | Narrow-band (per-sample) excision. |
| `--clean-broad`, `--no-clean-broad` | on | `rfi.broad.enabled` | Broad-band (DM 0, per time sample) excision. |
| `--rfi-tol SIGMA` | `5.0` | `rfi.narrow.threshold`, `rfi.broad.threshold` | Threshold of both narrow- and broad-band excision. |
| `--rfi-broad-boxcar-max N` | `1` | `rfi.broad.boxcar_max` | Widest DM-0 boxcar the broad-band excision searches. |
| `--zap-chans START END` | | `rfi.zap_chans` | Mask channels `START` to `END`, inclusive. Repeatable. |
| `--zap-freqs LO HI` | | `rfi.zap_freqs` | Mask channels within `LO` to `HI` MHz, inclusive. Repeatable. |
| `--kill-file FILE` | | | Sigproc kill file: one `1` (keep) or `0` (kill) per channel, in stored order. Merged into `rfi.zap_chans`. |
| `--rfi-fill MODE` | `neighbour` | `rfi.fill` | Replacement for flagged data: `neighbour`, `mean` or `noise`. |
| `--rfi-seed N` | `24301` | `rfi.seed` | Seed for random replacement. |
| `--rfi-zero-dm MODE` | `off` | `rfi.zero_dm` | Zero-DM filter: `off`, `subtract`, `zdot` or `poly`. |
| `--rfi-zero-dm-degree K` | `8` | `rfi.zero_dm_degree` | Polynomial degree in frequency of `--rfi-zero-dm poly`, at most 64. |
| `--rfi-equalize`, `--no-rfi-equalize` | off | `rfi.equalize` | Rewrite every channel to a common level and noise. |
| `--rfi-dropout`, `--no-rfi-dropout` | off | `rfi.dropout.enabled` | Flag blanked or dropped spectra. |
| `--rfi-moments`, `--no-rfi-moments` | off | `rfi.moments.enabled` | Mask channels with outlying mean, noise, skewness, kurtosis or autocorrelation. |
| `--rfi-iqrm`, `--no-rfi-iqrm` | off | `rfi.iqrm.enabled` | Mask channels flagged by IQRM on their noise. |
| `--rfi-mask-grow N` | `0` | `rfi.mask_grow` | Widen moments and IQRM masks by `N` channels on each side. |
| `--rfi-kadane-channel`, `--no-rfi-kadane-channel` | off | `rfi.kadane_channel.enabled` | Flag long-lived runs along time in each channel. |
| `--rfi-kadane-spectrum`, `--no-rfi-kadane-spectrum` | off | `rfi.kadane_spectrum.enabled` | Flag wide runs across frequency in each spectrum. |

The thresholds of the opt-in strategies are set in a configuration file.
See [RFI excision](../user_guide/rfi.md).

## Dedispersion

| Option | Default | Key | Description |
|---|---|---|---|
| `--dm-min DM` | `0.0` | `dedisp.dm_min` | Lowest DM searched, pc cm⁻³. |
| `--dm-max DM` | `1000.0` | `dedisp.dm_max` | Highest DM searched, pc cm⁻³. |
| `--dm-tol F` | `1.25` | `dedisp.dm_tol` | Allowed smearing growth between DM trials (Levin spacing), above 1. Used only with `--dm-max-snr-loss 0`. |
| `--dm-pulse-width US` | `40.0` | `dedisp.dm_pulse_width` | Intrinsic pulse width assumed for DM spacing, microseconds. |
| `--dm-max-snr-loss F` | `0.1` | `dedisp.dm_max_snr_loss` | Space DM trials by dmt's S/N-loss rule at this loss, in (0, 1). `0` spaces them by `--dm-tol` instead. |
| `--coherent-dm DM` | `0` | `dedisp.coherent_dm` | DM the channels were coherently dedispersed to, or `auto` to read it from the input (PSRFITS `CHAN_DM`, sigproc `refdm`). |
| `--subband-max-snr-loss F` | `0` | `dedisp.subband_max_snr_loss` | With `--subband-levels`, search only the sub-band DM trials needed at this loss, in (0, 1). `0` searches every sub-band trial. |
| `--dm-nbits N` | `32` | `dedisp.dm_nbits` | Bits per dedispersed sample. FDMT writes float32, so only 32 is accepted. |

## Search

| Option | Default | Key | Description |
|---|---|---|---|
| `--boxcar-max N` | `4096` | `search.boxcar_max` | Widest matched filter, samples (at most 4096). |
| `--wtsp F` | `2.0` | `search.wtsp` | Width spacing: 2 doubles, 1 tries every width, 1.5 is geometric. |
| `--trapezoid`, `--no-trapezoid` | off | `search.use_trapezoid` | Use trapezoids (half-weight edges) for widths of 3 and more. |
| `--detect-thresh SNR` | `6.0` | `search.detect_thresh` | Detection threshold, S/N. |
| `--peak-mode MODE` | `per_width` | `search.peak_mode` | Peaks per above-threshold run: `per_width`, `across_widths` or `all`. |
| `--subband-levels N` | `0` | `search.subband_levels` | `0` full band; `1` also the halves (4 planes); `2` also the quarters (11 planes); each further level halves the bands again (3: 26 planes, 4: 57). |
| `--max-candidates N` | `131072` | `search.max_candidates` | Detections kept per engine call. |
| `--max-cands-per-dm N` | `16` | `search.max_cands_per_dm` | Detections kept per plane and DM trial. |
| `--overflow-policy P` | `keep_brightest` | `search.overflow_policy` | Detections kept when a capacity is reached: `drop_new` (the first ones, unspecified which) or `keep_brightest` (the brightest per plane and DM trial, then per call; needs `--max-cands-per-dm` of at most 1024). |
| `--max-giant-rate R` | `0` (off) | `search.max_giant_rate` | Cap on detections per minute of data, per plane. |
| `--waterfall-nbits N` | `32` | `search.waterfall_nbits` | Bits per sample of the calibrated waterfall FDMT searches: `32` (float) or `8` (codes `128 + 8 z`, clipped at ±16σ). `8` stores the waterfall in a quarter of the memory on a GPU, where it is cleaned into codes chunk by chunk (not with zero-DM `subtract`/`zdot` or `--rfi-equalize`, which keep the float block too, nor on a CPU), for small GPUs; each detection's S/N moves by about 0.04σ. |

See [The search](../user_guide/search.md).

## Clustering

| Option | Default | Key | Description |
|---|---|---|---|
| `--cluster`, `--no-cluster` | on | `search.cluster` | Cluster each plane's detections and merge sub-bands before writing. `--no-cluster` writes every detection. |
| `--cand-sep-time N` | `3` | `search.cand_sep_time` | Clustering tolerance in time, samples. |
| `--cand-sep-filter N` | `3` | `search.cand_sep_filter` | Clustering tolerance in width-trial index. |
| `--cand-sep-dm N` | `200` | `search.cand_sep_dm` | Clustering tolerance in DM trials. |
| `--cand-sep-dm-smear F` | `8.0` | `search.cand_sep_dm_smear` | Beyond adjacent trials, the DM tolerance in boxcar widths of smearing; `0` uses the trial count only. |
| `--subband-dedup MODE` | `transitive` | `search.subband_dedup` | How sub-band matches group: `transitive` or `seeded`. |
| `--cluster-mode MODE` | `chain` | `search.cluster_mode` | Clustering within each plane: `chain` (friends-of-friends) or `seeded` (the brightest detection takes those within the tolerances of it; no chaining). `seeded` selects `--subband-dedup seeded` unless given. |
| `--max-pending-candidates N` | `0` | `search.max_pending_candidates` | Detections held across gulps for unfinished clusters; `0` uses `--max-candidates`. Exceeding it is an error. |

See [Candidates](../user_guide/candidates.md).

## Baseband search

```text
frost baseband [OPTIONS]
```

`frost baseband` searches raw voltages coherently instead of an
intensity stream. It takes only the options in the table below and the shared
ones listed after it. An intensity-only option, on the command line or in a
`--config` file, is an error. `frost baseband --help` prints its list.

| Option | Default | Key | Description |
|---|---|---|---|
| `--file PATH...` | | `input.files` | GUPPI RAW files of one scan: every bank's files, in any order. Banks are joined in frequency and trimmed to their common time span. |
| `--sideband SIDE` | required | `baseband.sideband` | `upper` or `lower`. Headers do not record it; GBT Breakthrough Listen data are `lower`. The wrong one searches noise. |
| `--tsamp US` | required | `baseband.tsamp` | Target time resolution in microseconds. It is rounded to *n_p* subband samples, and the search has *n_p* channels per subband. The RFI view uses the same channels (*n_p* in `[1, 4096]`). |
| `--freq-range LO HI` | all subbands | `baseband.freq_range` | Search only the subbands whose centre lies in `LO`..`HI` MHz; the rest are not read. |
| `--zap-freqs LO HI` | | `rfi.zap_freqs` | Remove `LO`..`HI` MHz from every block before the channel statistics. Repeatable. |
| `--boxcar-max N` | `128` | `search.boxcar_max` | Widest matched filter, output samples (at most 4096). |
| `--rfi-moments`, `--no-rfi-moments` | on | `rfi.moments.enabled` | Mask channels with outlying temporal moments on the view (on by default in baseband). |
| `--rfi-iqrm`, `--no-rfi-iqrm` | on | `rfi.iqrm.enabled` | Mask channels flagged by IQRM on their standard deviation on the view (on by default in baseband). |

Shared with the intensity search: `--config`, `-v`, `--dm-min`, `--dm-max`,
`--baseline-length`, `--clean-broad`, `--rfi-tol` (broad-band threshold on the
view), `--rfi-broad-boxcar-max`, `--rfi-dropout`, `--rfi-mask-grow`,
`--rfi-kadane-spectrum`, `--device`, `--nthreads`, `--device-id`,
`--memory-mib`, `--wtsp`, `--peak-mode`, `--detect-thresh`,
`--max-candidates` and `--max-cands-per-dm` (per block), `--overflow-policy`,
`--max-pending-candidates`, `--cand-sep-time`, `--cand-sep-filter`,
`--cand-sep-dm`, `--cand-sep-dm-smear`, `--max-giant-rate`, `--cluster-mode`,
`--cluster`, `--output-dir`, `--provenance`, `--profile` and `--async-io`.

See [Baseband search](../user_guide/baseband.md).

## Exit status

`frost` exits with 0 on success. A run that fails prints
`frost: error: ...` to standard error and exits with 1; with
`--provenance`, `run.toml` records the failure. An unknown option or an
invalid value is reported before the run starts, with a non-zero status.
