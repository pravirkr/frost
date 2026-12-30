# Candidates

## From detections to rows

One pulse is detected at many neighbouring times, DM trials and widths,
and in several sub-band planes. Before writing, frost reduces these to one
row per event, in two passes:

1. **Clustering within each plane.** Detections are grouped
   friends-of-friends: two belong together when they are within
   `cand_sep_time` samples (default 3), `cand_sep_filter` width trials
   (default 6) and `cand_sep_dm` DM trials (default 200) of each other.
   Beyond adjacent DM trials, they must also be within
   `cand_sep_dm_smear` (default 8) boxcar widths of dispersive smearing in
   DM. This physical tolerance keeps a fine DM grid from joining unrelated
   events. A second pass lets a bright cluster absorb weaker clusters on its
   DM wings. Each cluster is written as its brightest detection, with
   `members` counting the detections it holds; when that winner is broad
   and a much narrower member exceeds what the broad peak could produce by
   the detection threshold, that narrow member is also kept as its own row.
2. **Merging sub-bands.** With `--subband-levels` above 0, rows from
   different planes are merged when their bands nest and they line up on
   one dispersion curve in time, DM and width (a narrower sub-band can be
   at most one width step wider than its containing band). Each sub-band's
   times refer to its own lowest frequency, so they are shifted to the
   wider band's before comparing, at any DM between the two rows' DMs: a
   burst whose emission in part of the band fits a slightly different DM
   still merges. The row keeps the widest band's coordinates and adds those
   of the strongest member; as in Pass 1, a much narrower member with
   excess S/N over a broad strongest member is also kept.

A narrow-band row that matches two wide-band rows joins them into one. This
keeps the row count low, but a weak event close to a bright one in time and
DM can be absorbed.

The tolerances are set in the `[search]` table of a
[configuration file](configuration.md). `--cluster-mode off` skips both
passes and writes every detection.

### Bright periodic sources

A bright pulse is detected far from its own DM: its DM wings reach
further the brighter it is, and for a pulsar with S/N in the hundreds the
wings of successive pulses overlap in time and DM. Friends-of-friends
clustering then chains successive pulses into one cluster, and
sub-band merging joins them through sub-band rows, so most
pulses of such a source are not written.

`--cluster-mode seeded` clusters each plane around its brightest
detections instead: the brightest detection not yet taken takes every
remaining detection within the clustering tolerances of itself (not of
its other members), and so on. It uses the same tolerances as the default,
so within a plane it never joins detections the default keeps apart; it only splits
chains. Pulses a period apart stay apart, at the cost of more rows: far
DM wings beyond the tolerances become rows of their own. Sub-bands are
merged the same way: rows are placed widest and brightest first, and each
joins the first group it matches, so groups never merge.

The engine's per-DM capacity (`--max-cands-per-dm`) is a separate limit:
it keeps each DM trial's brightest detections per search call, and a
bright source fills it with its own wings, so a larger value is needed to
write every pulse. `--peak-mode across_widths` keeps one detection per
excursion instead of one per width, so the same capacity holds more
pulses.

For a field with a bright pulsar, use both:
`--cluster-mode seeded --peak-mode across_widths`. This writes more of the
pulsar's pulses and clusters much faster, but writes several times as many
rows. Keep the defaults for FRB searches: seeded clustering writes a bright
burst as several rows. Do not use `across_widths` with the default clustering
in such a field: it can join a burst to the pulsar's wing cluster.

With `--subband-levels` and a short gulp (the default shortens it when
262144 samples is heavy for the memory pool), a bright pulsar keeps
chained clusters open across many short gulps; frost then stops
with "Pending candidate capacity exceeded". Set a longer gulp (for
example `--nsamps-gulp 65536`) or use seeded clustering.

### Events across gulp boundaries

A pulse near the end of a gulp may continue into the next one. frost holds
unfinished clusters until no later detection can join them, then writes
them. `search.max_pending_candidates` bounds how many detections are held
(default 0, meaning the same as `max_candidates` but at most 1048576);
exceeding it stops the run with an error rather than dropping candidates.

Sub-band rows wait longer. A narrow sub-band times a pulse at its own
lowest frequency, up to one dispersion delay before the full band does,
so the full-band row of the same pulse can come a gulp later. In a
sub-band search, rows are held until no wider band can still report a
match, so narrow-band candidates are written up to that delay later.
These held rows count towards `search.max_pending_candidates`.

## Output files

By default frost writes all candidates of a run to
`<output-dir>/candidates.cand`. With `--per-gulp-files` it writes one file
per gulp, named after the gulp's start time (UTC) and the beam number, for
example `2026-11-12-13:53:51_01.cand`. This suits live searches, where
candidates should reach disk while the stream runs.

```{important}
An existing file of the same name is overwritten. Use one output directory
per run.
```

## The `.cand` format

Each row is one candidate, with 23 tab-separated columns and no header.
The first nine follow the common single-pulse layout; the rest describe the
band of the detection and its strongest sub-band member.

| # | Column | Meaning |
|---|---|---|
| 1 | `snr` | Detection S/N |
| 2 | `samp_idx` | Sample index of the pulse at the bottom edge of the band, counted from the start of the input |
| 3 | `time` | `samp_idx * tsamp`, seconds (a [baseband search](baseband.md#candidates) adds the time of output sample 0) |
| 4 | `filter_idx` | Width-trial index (width `2^filter_idx` samples at the default `--wtsp`) |
| 5 | `dm_idx` | DM-trial index |
| 6 | `dm` | DM (pc cm⁻³), six decimals |
| 7 | `members` | Number of detections merged into this row |
| 8, 9 | `begin`, `end` | First and last above-threshold sample |
| 10, 11 | `f_low`, `f_high` | Frequency edges (MHz) of the band searched |
| 12, 13 | `chan_begin`, `chan_end` | Inclusive channel extent of that band, in stored order |
| 14 | `snr_best` | S/N of the strongest associated sub-band row |
| 15, 16 | `chan_begin_best`, `chan_end_best` | Channel extent of that row |
| 17 | `n_extents` | Number of distinct channel extents associated |
| 18 | `samp_idx_best` | Strongest member's sample index |
| 19 | `time_best` | Strongest member's time (s) |
| 20 | `dm_best` | Strongest member's DM |
| 21 | `width_best` | Strongest member's width (samples) |
| 22, 23 | `f_low_best`, `f_high_best` | Strongest member's frequency edges (MHz) |

Without sub-band merging, columns 14–23 repeat the row's own values and
`n_extents` is 1. Columns 18–23 give the strongest member's position in its
own frequency plane. For a narrow-band burst they can differ from the
wide-band row in columns 1–13, and are usually the better estimate of its
time and DM.

To rank or threshold candidates, use `snr_best` (column 14) and `dm_best`
(column 20). Columns 1–13 describe the widest band of the group, whose S/N
carries the fewest trials; near a bright pulsar that band can hold only a weak
DM wing, far from the pulse's own DM.

### Times

`samp_idx` counts samples from the start of the input. It marks the end of
the matched filter's window, at the pulse's arrival at the bottom edge of
the searched band. To convert it to an absolute time, add `time` to the
observation's start time, which `--provenance` records in `run.toml`
(`input.start_mjd`).

### Extended `.cand` format

With `--cand-format extended` (or `output.cand_format = "extended"`), frost
writes a `#`-prefixed tab-separated header line and appends four derived
columns after column 23:

| # | Column | Meaning |
|---|---|---|
| 24 | `mjd_top` | Top-of-band MJD of the strongest member's pulse centre (`0` if start MJD is unavailable) |
| 25 | `width_s` | Strongest member's boxcar width in seconds (`width_best * tsamp`) |
| 26 | `bw_best_mhz` | Strongest member's bandwidth in MHz (`f_high_best - f_low_best`) |
| 27 | `subband_level` | Sub-band tree depth (`0` full band, `1` half, `2` quarter, `255` unknown) |

`frost cutout` and `frost coincide` accept both standard (23-column) and
extended (27-column) `.cand` files.

## Multi-beam coincidencing

`frost coincide` merges `.cand` files from two or more beams of an
observation, groups detections that overlap in frequency and satisfy the
coincidence predicate (`search::are_coincident`), and flags events seen in
more than `--max-beams` distinct beams (default 3) as RFI. Candidate times
are compared as recorded (without cross-beam dispersion-delay shifting):
in sub-band searches each row is timed at its own band's bottom edge, so
detections of the same event in different sub-bands with different lower
edges will not match when their dispersion offset exceeds the time
tolerance.

It writes `<output-dir>/coincident.cand` with a `#` header containing the
23 standard columns of the brightest beam's detection followed by four
coincidence columns: `beam_id` (0-based brightest beam), `nbeams` (distinct
beam count), `rfi` (`0` or `1`), and `beams` (comma-separated sorted beam
indices). By default RFI-flagged events are omitted from `coincident.cand`;
pass `--keep-rfi` to retain them. Pass `--write-per-beam` to also write
filtered standard 23-column `beam_BB_<stem>.coinc.cand` files for each
beam, which can be fed directly into `frost cutout`.

## Reading the file

Any tool that reads tab-separated text works. In Python, for example:

```python
import pandas as pd

columns = [
    "snr", "samp_idx", "time", "filter_idx", "dm_idx", "dm", "members",
    "begin", "end", "f_low", "f_high", "chan_begin", "chan_end",
    "snr_best", "chan_begin_best", "chan_end_best", "n_extents",
    "samp_idx_best", "time_best", "dm_best", "width_best",
    "f_low_best", "f_high_best",
]
cands = pd.read_csv("out/candidates.cand", sep="\t", names=columns)
print(cands.sort_values("snr_best", ascending=False).head())
```
