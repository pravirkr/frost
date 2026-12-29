# CLI reference

```text
frost [OPTIONS]
```

Pass exactly one of `--file`, `--beam-files`, `--dada-key` or `--benchmark`.
Every other option has a default. Options override the values of a
`--config` file; the *Key* column names the
[configuration file](../user_guide/configuration.md) key each one sets.
Settings that are rarely changed have a key but no option. `frost --help`
prints the same list.

Every switch has a `--no-` form that turns it off: `--no-rfi-iqrm` for
`--rfi-iqrm`. An option given more than once takes its last value, so a
command can be changed by adding to its end. Options that take a list
(`--file`, `--beam-files`, `--dada-key`, `--zap-chans`, `--zap-freqs`) collect
every value.

Three subcommands have their own options: `frost cutout`, for
[cutouts of an earlier search](#cutouts-of-an-earlier-search),
`frost coincide`, for
[offline multi-beam coincidencing](#multi-beam-coincidencing), and
`frost baseband`, the coherent [search of raw voltages](#baseband-search).

## General

| Option | Default | Key | Description |
|---|---|---|---|
| `-h`, `--help` | | | Print the options and exit. |
| `--version` | | | Print the version, source revisions and build settings, and exit. |
| `--config FILE` | | | Load settings from a TOML file. Command-line options override it. |
| `-v`, `--verbose` | warnings only | `verbosity` | `-v` logs the plan and a line per gulp, and prints the stage times; `-vv` also logs memory details, and the RFI counts, RFI timings and candidates of every gulp. |
| `--benchmark` | | | Run the fixed synthetic benchmark and print its profile. |

## Input

| Option | Default | Key | Description |
|---|---|---|---|
| `--file PATH...` | | `input.files` | Input files in time order: one or more contiguous sigproc (`.fil`) or search-mode PSRFITS (`.sf`, `.fits`, `.sfits`) files, or one Breakthrough Listen HDF5 (`.h5`, `.hdf5`) filterbank. Repeat the option or list several paths. |
| `--beam-files PATH...` | | | One beam's input files, as for `--file`. Repeat the option once per beam to search several beams of one observation in one process; beam *k* (from 1) writes to `<output-dir>/beam<k>`. |
| `--input-beam N` | `0` | `input.beam` | 0-based beam of a multi-beam HDF5 file. Ignored otherwise. |
| `-k`, `--dada-key KEY` | | `input.dada_key` | PSRDADA ring-buffer key, hexadecimal, with or without `0x` (Linux). Repeat the option once per beam to search several beams, as `--beam-files` does. |

See [Inputs](../user_guide/inputs.md).

## Output

| Option | Default | Key | Description |
|---|---|---|---|
| `--output-dir DIR` | `.` | `output.output_dir` | Directory for `.cand` files and `run.toml`; created if needed. |
| `--per-gulp-files` | off | `output.per_gulp_files` | Write one `<utc>_<beam>.cand` per gulp instead of one `candidates.cand`. |
| `--provenance` | off | `output.provenance` | Write the effective settings and run metadata to `run.toml`. |
| `--cand-format NAME` | `standard` | `output.cand_format` | `.cand` column layout: `standard` (23 columns, no header) or `extended` (`#` header plus `mjd_top`, `width_s`, `bw_best_mhz`, `subband_level`). |

See [Candidates](../user_guide/candidates.md) and [Memory and
performance](../user_guide/resources.md).

## Device and memory

| Option | Default | Key | Description |
|---|---|---|---|
| `--device NAME` | `cpu` | `device.device` | `cpu`, `cuda` or `hip`. |
| `--nthreads N` | `1` | `device.nthreads` | OpenMP threads on `cpu` (overrides `OMP_NUM_THREADS`; ignored and fixed to 1 on `cuda` and `hip`). |
| `--device-id N` | `0` | `device.device_id` | GPU ordinal for `cuda` or `hip` (ignored on `cpu`). |
| `--memory-mib N` | `0` (automatic) | `device.memory_limit_mib` | Memory budget in MiB: host RAM on a CPU run, device memory on a GPU run. |
| `--nsamps-gulp N` | `262144` | `nsamps_gulp` | Samples per gulp. The default may be shortened to fit memory; an explicit value is not. |

See [GPU runs](../user_guide/gpu.md) and
[Memory and performance](../user_guide/resources.md).

## RFI excision

| Option | Default | Key | Description |
|---|---|---|---|
| `--baseline-length S` | `2.0` | `rfi.baseline_length` | Calibration and RFI window, seconds. |
| `--rfi-narrow` | on | `rfi.narrow.enabled` | Narrow-band (per-sample) excision. |
| `--rfi-broad` | on | `rfi.broad.enabled` | Broad-band (DM 0, per time sample) excision. |
| `--rfi-thresh SIGMA` | `5.0` | `rfi.narrow.threshold`, `rfi.broad.threshold` | Threshold of both narrow- and broad-band excision. |
| `--rfi-broad-boxcar-max N` | `1` | `rfi.broad.boxcar_max` | Widest DM-0 boxcar the broad-band excision searches. |
| `--zap-chans START END` | | `rfi.zap_chans` | Mask channels `START` to `END`, inclusive. Repeatable. |
| `--zap-freqs LO HI` | | `rfi.zap_freqs` | Mask channels within `LO` to `HI` MHz, inclusive. Repeatable. |
| `--kill-file FILE` | | | Sigproc kill file: one `1` (keep) or `0` (kill) per channel, in stored order. Merged into `rfi.zap_chans`. |
| `--rfi-zero-dm MODE` | `off` | `rfi.zero_dm` | Zero-DM filter: `off`, `subtract`, `zdot` or `poly`. |
| `--rfi-zero-dm-degree K` | `8` | `rfi.zero_dm_degree` | Polynomial degree in frequency of `--rfi-zero-dm poly`, at most 64. |
| `--rfi-moments` | off | `rfi.moments.enabled` | Mask channels with outlying mean, noise, skewness, kurtosis or autocorrelation. |
| `--rfi-iqrm` | off | `rfi.iqrm.enabled` | Mask channels flagged by IQRM on their noise. |

Dropout and Kadane flagging, mask growth, the fill mode and the thresholds of
the opt-in strategies are set in a configuration file.
See [RFI excision](../user_guide/rfi.md).

## Dedispersion

| Option | Default | Key | Description |
|---|---|---|---|
| `--dm-min DM` | `0.0` | `dedisp.dm_min` | Lowest DM searched, pc cm⁻³. |
| `--dm-max DM` | `1000.0` | `dedisp.dm_max` | Highest DM searched, pc cm⁻³. |
| `--dm-max-snr-loss F` | `0.1` | `dedisp.dm_max_snr_loss` | Space DM trials by dmt's S/N-loss rule at this loss, in (0, 1). |
| `--coherent-dm DM` | `0` | `dedisp.coherent_dm` | DM the channels were coherently dedispersed to, or `auto` to read it from the input (PSRFITS `CHAN_DM`, sigproc `refdm`). |

## Search

| Option | Default | Key | Description |
|---|---|---|---|
| `--boxcar-max N` | `4096` | `search.boxcar_max` | Widest matched filter, samples (at most 4096). |
| `--wtsp F` | `2.0` | `search.wtsp` | Width spacing: 2 doubles, 1 tries every width, 1.5 is geometric. |
| `--detect-thresh SNR` | `6.0` | `search.detect_thresh` | Detection threshold, S/N. |
| `--peak-mode MODE` | `per_width` | `search.peak_mode` | Peaks per above-threshold run: `per_width`, `across_widths` or `all`. |
| `--subband-levels N` | `0` | `search.subband_levels` | `0` full band; `1` also the halves (4 planes); `2` also the quarters (11 planes); each further level halves the bands again (3: 26 planes, 4: 57). |
| `--max-cands-per-dm N` | `16` | `search.max_cands_per_dm` | Detections kept per plane and DM trial. |
| `--waterfall-nbits N` | `32` | `search.waterfall_nbits` | Bits per sample of the calibrated waterfall FDMT searches: `32` (float), or `8` (codes `128 + 8 z`, clipped at ±16σ) to search on a small GPU; S/N changes by about 0.04σ. See [Memory and performance](../user_guide/resources.md#gulps-and-memory). |

See [The search](../user_guide/search.md).

## Clustering

| Option | Default | Key | Description |
|---|---|---|---|
| `--cluster-mode MODE` | `chain` | `search.cluster_mode` | Clustering of detections, within each plane and then across nested sub-bands: `chain` (friends-of-friends), `seeded` (the brightest detection takes those within the tolerances of it; no chaining) or `off` (write every detection). |

The tolerances are the `search.cand_sep_*` keys. See
[Candidates](../user_guide/candidates.md).

## Cutouts

| Option | Default | Key | Description |
|---|---|---|---|
| `--cutouts` | off | `cutout.enabled` | Write a cutout of every candidate to HDF5. |
| `--cutout-dir DIR` | `--output-dir` | `cutout.output_dir` | Directory of the cutout files; created if needed. |
| `--cutout-layout NAME` | `consolidated` | `cutout.layout` | `consolidated` (up to 24576 candidates per file) or `per-candidate`. |
| `--cutout-dtype NAME` | `fp32` | `cutout.dtype` | Pixel type: `fp32`, or `fp16` for half the size. |
| `--cutout-dmt-span NAME` | `zoomed` | `cutout.dmt_span` | DM axis of the DM-time plane: `zoomed` around the candidate, or `fetch` (0 to twice its DM). |
| `--cutout-snr-min SNR` | `0` | `cutout.snr_min` | Lowest S/N cut out (`snr_best`). |
| `--cutout-dm-min DM` | `0` | `cutout.dm_min` | Lowest DM cut out. |
| `--cutout-dm-max DM` | no limit | `cutout.dm_max` | Highest DM cut out. |
| `--cutout-width-max MS` | `30` | `cutout.width_max` | Widest pulse cut out, in ms (`0`: no limit). |
| `--cutout-members-min N` | `0` | `cutout.members_min` | Lowest cluster member count cut out (`0`: no limit). |
| `--cutout-max-per-gulp N` | no limit | `cutout.max_per_gulp` | Cut out only the brightest `N` candidates of each gulp. |
| `--cutout-ring-mib N` | automatic | `cutout.ring_mib` | Host memory for the recent data of each beam, MiB. |

See [Cutouts](../user_guide/cutouts.md).

## Cutouts of an earlier search

```text
frost cutout --file PATH... --cand PATH... [OPTIONS]
```

`frost cutout` cuts the candidates of a finished search out of its input.
`frost cutout --help` prints its options.

| Option | Default | Key | Description |
|---|---|---|---|
| `--file PATH...` | required | `input.files` | The files that were searched, in time order. |
| `--cand PATH...` | required |  | `.cand` files of the search. |
| `--provenance-file FILE` |  |  | `run.toml` of the search. Its RFI excision, gulp, baseline length and search range replace those of a `--config` file; options override them. |
| `--output-dir DIR` | `.` | `cutout.output_dir` | Directory of the cutout files; created if needed. |
| `--cutout-layout NAME` | `consolidated` | `cutout.layout` | `consolidated` (up to 24576 candidates per file) or `per-candidate`. |
| `--cutout-dtype NAME` | `fp32` | `cutout.dtype` | Pixel type: `fp32`, or `fp16` for half the size. |
| `--cutout-dmt-span NAME` | `zoomed` | `cutout.dmt_span` | DM axis of the DM-time plane: `zoomed` around the candidate, or `fetch` (0 to twice its DM). |
| `--cutout-dmt-exact` | off | `cutout.dmt_exact` | Sum every channel at every DM instead of sub-bands, at full time resolution. Slow, and only with `--cutout-dmt-span fetch`. |
| `--cutout-subbands NAME` | `best-full` | `cutout.subband_mode` | Bands cut out for a sub-band candidate: `best-full` (its own, and the full band), `best` or `full`. |
| `--cutout-snr-min SNR` | `0` | `cutout.snr_min` | Lowest S/N cut out (`snr_best`). |
| `--cutout-dm-min DM` | `0` | `cutout.dm_min` | Lowest DM cut out. |
| `--cutout-dm-max DM` | no limit | `cutout.dm_max` | Highest DM cut out. |
| `--cutout-width-max MS` | `30` | `cutout.width_max` | Widest pulse cut out, in ms (`0`: no limit). |
| `--cutout-members-min N` | `0` | `cutout.members_min` | Lowest cluster member count cut out (`0`: no limit). |
| `--rfi-off` | off |  | Excise nothing: only calibrate, and leave out the zapped channels. |

Shared with the search:

- **General:** `--config`, `-v`/`--verbose`
- **Input:** `--input-beam`
- **Device and memory:** `--device`, `--nthreads`, `--device-id`,
  `--memory-mib`, `--nsamps-gulp`
- **RFI excision:** every option of the search

See [Cutouts](../user_guide/cutouts.md).

## Multi-beam coincidencing

```text
frost coincide --cand BEAM0.cand BEAM1.cand ... [OPTIONS]
```

`frost coincide` merges candidates from two or more beams' `.cand` files
(standard or extended) without dispersion-delay shifting and flags events
seen in more than `--max-beams` beams as RFI. `frost coincide --help`
prints its options.

| Option | Default | Key | Description |
|---|---|---|---|
| `--cand FILE...` | required | | Candidate files, one per beam (at least 2). |
| `--tstart-mjd MJD...` | aligned | | Observation start MJD per beam (same count as `--cand`), used to align beams that started at different epochs. |
| `--tsamp SEC` | inferred | | Sampling interval in seconds; inferred from the `.cand` files when omitted. |
| `--max-beams N` | `3` | | Flag events seen in more than `N` distinct beams as RFI (`0`: group without RFI flagging). |
| `--time-tol-s SEC` | automatic | | Arrival-time tolerance in seconds (`0`: scale by boxcar width via `are_coincident`). |
| `--dm-tol DM` | automatic | | DM tolerance in pc cm⁻³ (`0`: physical DM-smear tolerance across the overlapping band). |
| `--snr-min SNR` | `0` | | Ignore input candidates with `snr_best` below `SNR`. |
| `--output-dir DIR` | `.` | | Directory for `coincident.cand` (and per-beam files when `--write-per-beam` is set). |
| `--keep-rfi` | off | | Include rows flagged as RFI (`rfi = 1`) in `coincident.cand`. |
| `--write-per-beam` | off | | Also write filtered `beam_BB_<stem>.coinc.cand` files (standard 23-column format, ready for `frost cutout`) for each input beam. |
| `-v`, `--verbose` | warnings only | | Log coincidence summary (`-vv` for details). |

See [Candidates](../user_guide/candidates.md#multi-beam-coincidencing).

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
| `--rfi-moments` | on | `rfi.moments.enabled` | Mask channels with outlying temporal moments on the view (on by default in baseband). |
| `--rfi-iqrm` | on | `rfi.iqrm.enabled` | Mask channels flagged by IQRM on their standard deviation on the view (on by default in baseband). |

Shared with the intensity search:

- **General:** `--config`, `-v`/`--verbose`
- **Output:** `--output-dir`, `--provenance`, `--cand-format`
- **Device and memory:** `--device`, `--nthreads`, `--device-id`,
  `--memory-mib`
- **RFI excision:** `--baseline-length`, `--rfi-broad`, `--rfi-thresh`
  (broad-band threshold on the view), `--rfi-broad-boxcar-max`
- **Dedispersion:** `--dm-min`, `--dm-max`
- **Search and clustering:** `--wtsp`, `--detect-thresh`, `--peak-mode`,
  `--max-cands-per-dm` (per block), `--cluster-mode`

See [Baseband search](../user_guide/baseband.md).

## Exit status

`frost` exits with 0 on success. A run that fails prints
`frost: error: ...` to standard error and exits with 1; with
`--provenance`, `run.toml` records the failure. An unknown option or an
invalid value is reported before the run starts, with a non-zero status.
