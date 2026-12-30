# Cutouts

[From a search to sorted candidates](../getting_started/sorting.md) is a short
tutorial. This page has the details.

A cutout is the data around one candidate, dedispersed at its DM and ready to
look at or to classify. frost writes two planes of 256 by 256 pixels per
candidate to HDF5:

- **frequency-time**: the pulse is a straight line at time bin 128;
- **DM-time**: the bow-tie, with the candidate at DM row 128 and time bin 128.

A search with [sub-bands](search.md) cuts a candidate out in the band it was
strongest in, and adds the frequency-time plane of the full band as a third
one.

## During a search

```bash
frost --file obs.fil --dm-max 2000 --cutouts --output-dir out
```

This writes `out/candidates_cutouts_0000.h5` next to `out/candidates.cand`,
one row for every candidate. `--cutout-dir` puts the cutouts elsewhere.

frost keeps the recent data of each beam in host memory for this, as 8-bit
samples: enough for the widest pulse at the highest DM until its candidate is
written. `-vv` logs how much. The memory plan includes it, so a default gulp
may become shorter. When it is too much, `--cutout-ring-mib` sets a limit;
candidates whose data have gone by then are left out and counted. A lower
`--dm-max`, `--boxcar-max` or gulp shrinks it as well.

By default, candidates wider than 30 ms (`--cutout-width-max`, `0` for no
limit) are skipped, which also bounds the host ring memory on wide-boxcar
searches. On a busy band, choose what is cut out (for example,
`--cutout-members-min 3` drops isolated 1-2 detection noise clusters):

```bash
frost --file obs.fil --cutouts --cutout-snr-min 8 --cutout-dm-min 20 \
      --cutout-width-max 30 --cutout-members-min 3 --cutout-max-per-gulp 500
```

Beams searched together share one set of files. The `beam_id` column tells
them apart, and the `beams` group holds the header of each.

A search of a live PSRDADA ring never waits for the disk: if cutouts are made
faster than they are written, the excess is dropped and counted. With
`--provenance`, `run.toml` records all counts and times as `cutout_*` in its
`[run]` table.

## After a search

`frost cutout` cuts the candidates of a `.cand` file out of the same input:

```bash
frost cutout --file obs.fil --cand out/candidates.cand \
             --provenance-file out/run.toml --output-dir cutouts
```

`--provenance-file` takes the RFI excision, gulp and search range from the
`run.toml` of the search (`--provenance`), so the data are cleaned as they
were searched. Without it, give the RFI options again. `--rfi-off` shows the
data without any excision, only calibrated and with the zapped channels out.

The input is read once, and only where there are candidates. This path keeps
full float precision, and on a GPU it does all the work there. Its cutouts can
differ from those of the running search in the last 1/8 sigma of each sample,
because the search keeps 8-bit samples.

## Shape and DM range

A time bin is a power of two of samples, chosen so that the pulse is two to
four bins wide (`tfactor_ft`). The DM axis has two forms:

- `--cutout-dmt-span zoomed` (default) covers the DM offsets that disperse the
  pulse by up to 128 bins across its band. The bow-tie fills the plane
  whatever the DM. Below DM 0 the axis is continued mathematically.
- `--cutout-dmt-span fetch` always covers 0 to twice the candidate's DM, as
  [FETCH](https://github.com/devanshkv/fetch) was trained on. The rows line up
  at the top of the band, so the bow-tie leans: rows below the candidate's DM
  are late, rows above it early. At DM 0 every row is the same.

  At a high DM and short pulse the sweep becomes thousands of bins long. Where
  twice the candidate's dispersion delay across its band exceeds 1024 bins, the
  DM-time plane takes a longer time bin (`tfactor_dmt`). A pulse shorter than
  that bin loses S/N in this plane: about the square root of its width over
  `tfactor_dmt` is left. The frequency-time plane is not affected.
  `--cutout-dmt-exact` (`frost cutout`) keeps the short bin and sums every
  channel at every DM instead, which is slow.

Sub-bands move by whole time bins from row to row, so rows next to each
other can be equal: in a `zoomed` plane, rows 127 to 129 are.

Every plane has its median subtracted and is divided by its standard
deviation. Pixels without data (masked channels, beyond the ends of the
input) are 0. In the frequency-time plane, frequency falls along the last
axis: column 0 is the top of the band. A band of fewer than 256 channels is
stretched to 256 columns.

## The files

By default, up to 24576 candidates share a file, and more continue in
`candidates_cutouts_0001.h5`. A file has its final name only when it is
complete; one still being written, or left by an interrupted run, ends in
`.tmp`. `candidates_cutouts.manifest` lists the files of the run.

| Dataset | Shape | |
|---|---|---|
| `data_freq_time` | (N, 256, 256) | candidate, time, frequency |
| `data_dm_time` | (N, 256, 256) | candidate, DM, time |
| `data_freq_time_full` | (N, 256, 256) | the full band; only with sub-bands |
| `data_zerodm_time` | (N, 256) | pre-zero-DM band-mean time series aligned to `data_freq_time` |
| `candidates/*` | (N) | one dataset per column |
| `beams/*` | (beams) | one dataset per column, one row per beam |
| `masks/*` | | channel masks of the gulps the cutouts span |
| `geometry/*` | (channels) | channel frequencies and static mask, in stored order |

`candidates` has every column of the [`.cand` file](candidates.md), with
`time` and `time_best` named `time_s` and `time_best_s`, and:

| Column | |
|---|---|
| `cand_uid` | unique number within the run |
| `source_row_idx` | row of the candidate in the `.cand` file, from 0 (of its beam's file) |
| `cand_id` | name, as per-candidate files use it |
| `beam_id` | beam, from 1 |
| `subband_level` | depth of the band the candidate was strongest in: 0 is the full band, 1 a half, 2 a quarter; 255 is none of these |
| `tcand_s`, `mjd_top` | pulse centre at the top edge of the full band: seconds from the start, and MJD |
| `tfactor_ft`, `tfactor_dmt` | samples per time bin of each plane |
| `tsamp_ft_out_s`, `tsamp_dmt_out_s` | the same in seconds |
| `dm_min`, `dm_max` | DM of the first and last row of the DM-time plane |
| `dm_pivot_mhz` | frequency at which all rows of the DM-time plane line up |
| `dmt_extrapolated` | 1: below DM 0; 2: beyond the DM range searched; 4: coarser time bin; added together |
| `masked_frac` | masked share of the frequency-time plane |
| `saturated_samples` | clipped 8-bit samples in it (running search) |
| `mask_epoch_begin`, `mask_epoch_end` | range of `masks/gulp_epoch` it spans |

The attributes of the file give what all candidates share, among them the bands
cut out (`subband_mode`), the DM axis (`dmt_span_mode`) and where the candidate
is in every plane (`cand_time_bin`, `cand_dm_row`).

`beams` has one row per beam searched, with `beam_id` as in `candidates`:
`source_name`, `rawdatafile`, `tstart_mjd`, the position (`src_raj` and
`src_dej` as HHMMSS.s and DDMMSS.s, `ra_deg`, `dec_deg`, `gl_deg`, `gb_deg`) and
the pointing at the start (`az_start`, `za_start`). `mjd_top` counts from the
start of the candidate's own beam. What all beams share is in the attributes of
the file.

`masks/dynamic_masks` packs one bit per channel in stored order, 1 for
masked, as `numpy.packbits` does. Each gulp has a row in `gulp_beam_id`,
`gulp_epoch`, `gulp_start_sample` and `gulp_mask_id` (the row of
`dynamic_masks`).

```python
import h5py
import numpy as np

with h5py.File("out/candidates_cutouts_0000.h5") as f:
    best = np.argmax(f["candidates/snr_best"][:])
    freq_time = f["data_freq_time"][best].T  # (frequency, time) to plot
    dm_time = f["data_dm_time"][best]
    dm = f["candidates/dm_best"][best]
```

`--cutout-dtype fp16` halves the size; numpy reads it as `float16`. The files
are not compressed, since noise does not compress.

`--cutout-layout per-candidate` writes one file per candidate instead, with
the dataset and attribute names that FETCH and `your` use. `fch1`, `foff`,
`nchans` and `tcand` describe the band of `data_freq_time`, also for a
sub-band; `mjd_top` is at the top of the full band. `dm_opt` and `snr_opt` are
-1, as in files that `your` has not optimised. This layout suits up to about a
thousand candidates; many small files are slow to write and a burden on shared
file systems.

## Plots

The [Python tools](../getting_started/installation.md#python-tools) read all
of these files. Each command takes a manifest, `.h5` files of either layout, a
directory of them (`--recursive` for its subdirectories) or a CSV catalogue: a
table whose rows name a file (`h5_path`) or a row of one (`shard` and
`shard_idx`), such as those that `frost-fetch` and `frost-view` write.

```bash
frost-plot show out/candidates_cutouts.manifest --index 0 --save first.png
frost-plot batch out/candidates_cutouts.manifest --out-dir plots \
           --snr-min 8 --top 200 --html-gallery
```

A plot shows the planes with

- the pulse profile, and the window the spectrum is taken from;
- the spectrum in and outside the pulse. A line that is there all the time
  stands out in the second;
- the masked channels. Pixels without data are grey;
- the S/N against DM, measured along the bow-tie, and what a dispersed pulse
  of the same width and band would give (dashed; Cordes & McLaughlin 2003).
  Broad-band RFI is much flatter than that;
- the full band, with a bar on its right edge along the band of the other
  panels.

When the DM-time plane has a longer time bin, its time axis is longer too, and
says so. `batch` chooses by S/N, DM, beam and sub-band, by FETCH score
(`--fetch-csv` with `--prob-min` or `--min-votes`), by label (`--labels-db`
with `--labels real,ambiguous`) and by a repeater's DM (`--repeat-dm 411.1`,
within 5%). `--html-gallery` adds `gallery.html`, a page of thumbnails to sort.
`--workers` sets the number of processes. `frost-plot batch --help` lists
everything.

## Sorting candidates

```bash
frost-view out/candidates_cutouts.manifest
```

opens the candidates in a browser at `http://localhost:8765`, to be sorted into
real, RFI and ambiguous with the keys `1`, `2` and `3`. `?` lists the other
keys. On a remote machine, run the `ssh -N -L` command it prints on your own
computer first; it only accepts connections from its own machine.

Labels and notes are stored at once in `frost_labels.sqlite` beside the input
(`--labels-db` for another place), by candidate name, so a later session goes
on where the last one stopped. The CSV link exports them, for
`frost-plot batch --labels-csv` and `frost-fetch unpack --labels-csv`.

`S` saves the plot of a candidate, in the colour map on screen, to
`frost_plots` beside the input, or to `--png-out-dir`.

Files that other programs made may not record the edges of the whole band. A
CSV catalogue can give them, in MHz, as `full_f_low` and `full_f_high`.

`--fetch-csv` adds FETCH scores to filter and sort by. `--png-dir DIR` sorts a
directory of PNG plots of any program instead.

## FETCH

`frost-fetch` runs [FETCH](https://github.com/devanshkv/fetch) on whole cutout
files, without a file per candidate, in a Python environment that has it:

```bash
frost-fetch predict out/candidates_cutouts.manifest --models a b c \
            --out-dir fetch --export-accepted
```

It writes `results_a.csv` and so on as FETCH does, and `fetch_summary.csv` with
all probabilities and the number of models that accept each candidate
(`votes`). `--export-accepted` also writes candidates with at least
`--min-votes` votes to files of their own. Make the cutouts with
`--cutout-dmt-span fetch`, the DM axis FETCH was trained on.

`frost-fetch unpack` writes chosen candidates to per-candidate files for other
tools (`--top`, `--snr-min`, `--labels-csv`).
