# Candidates

## From detections to rows

One pulse is detected at many neighbouring times, DM trials and widths,
and in several sub-band planes. Before writing, frost reduces these to one
row per event, in two passes:

1. **Clustering within each plane.** Detections are grouped
   friends-of-friends: two belong together when they are within
   `--cand-sep-time` samples (default 3), `--cand-sep-filter` width trials
   (default 3) and `--cand-sep-dm` DM trials (default 200) of each other.
   Beyond adjacent DM trials, they must also be within
   `--cand-sep-dm-smear` (default 8) boxcar widths of dispersive smearing in
   DM. This physical tolerance keeps a fine DM grid from joining unrelated
   events. A second pass lets a bright cluster absorb weaker clusters on its
   DM wings. Each cluster is written as its brightest detection, with
   `members` counting the detections it holds.
2. **Merging sub-bands.** With `--subband-levels` above 0, rows from
   different planes are merged when their bands nest and they line up on
   one dispersion curve in time, DM and width. Each sub-band's times refer
   to its own lowest frequency, so they are shifted to the wider band's
   before comparing, at any DM between the two rows' DMs: a burst whose
   emission in part of the band fits a slightly different DM still merges.
   The row keeps the widest band's coordinates and adds those of the
   strongest member.

`--subband-dedup` chooses how sub-band matches form groups:

- `transitive` (default): a narrow-band row that matches two wide-band rows
  joins them into one. This keeps the row count low, but a weak event close
  to a bright one in time and DM can be absorbed.
- `seeded`: rows are placed widest and brightest first, and each joins the
  first group it matches. Groups never merge, so distinct events stay
  apart, at the cost of more rows from the DM wings of bright pulses.

`--no-cluster` skips both passes and writes every detection.

### Bright periodic sources

A bright pulse is detected far from its own DM: its DM wings reach
further the brighter it is, and for a pulsar with S/N in the hundreds the
wings of successive pulses overlap in time and DM. Friends-of-friends
clustering then chains successive pulses into one cluster, and
`transitive` sub-band merging joins them through sub-band rows, so most
pulses of such a source are not written.

`--cluster-mode seeded` clusters each plane around its brightest
detections instead: the brightest detection not yet taken takes every
remaining detection within the clustering tolerances of itself (not of
its other members), and so on. It uses the same tolerances as the default,
so within a plane it never joins detections the default keeps apart; it only splits
chains. Pulses a period apart stay apart, at the cost of more rows: far
DM wings beyond the tolerances become rows of their own. Seeded
clustering needs `--subband-dedup seeded` and selects it unless given.

The engine's per-DM capacity (`--max-cands-per-dm`) is a separate limit:
it keeps each DM trial's brightest detections per search call, and a
bright source fills it with its own wings, so a larger value is needed to
write every pulse. `--peak-mode across_widths` keeps one detection per
excursion instead of one per width, so the same capacity holds more
pulses.

For a field with a bright pulsar, use both:
`--cluster-mode seeded --peak-mode across_widths`. On CryoPAF beams with
S/N ~300 pulsars this wrote 1.3-1.7 times as many of the pulsar's pulses
as the defaults, clustered 10-20 times faster and kept injected bursts at
least as well, but wrote 3.6-7.5 times as many rows. Keep the defaults for
FRB searches: seeded clustering writes a bright burst as several rows (a
Parkes UWL FRB at S/N 54 gave about ten rows above S/N 40). Do not use
`across_widths` with the default clustering in such a field: it can join a
burst to the pulsar's wing cluster.

With `--subband-levels` and a short gulp (the default shortens it when
262144 samples is heavy for the memory pool), a bright pulsar keeps
chained clusters open across many short gulps; frost then stops
with "Pending candidate capacity exceeded". Set a longer gulp (for
example `--nsamps-gulp 65536`) or use seeded clustering.

### Events across gulp boundaries

A pulse near the end of a gulp may continue into the next one. frost holds
unfinished clusters until no later detection can join them, then writes
them. `--max-pending-candidates` bounds how many detections are held
(default 0, meaning the same as `--max-candidates` but at most 1048576);
exceeding it stops the run with an error rather than dropping candidates.

Sub-band rows wait longer. A narrow sub-band times a pulse at its own
lowest frequency, up to one dispersion delay before the full band does,
so the full-band row of the same pulse can come a gulp later. In a
sub-band search, rows are held until no wider band can still report a
match, so narrow-band candidates are written up to that delay later.
These held rows count towards `--max-pending-candidates`.

## Output files

By default frost writes all candidates of a run to
`<output-dir>/candidates.cand`. With `--per-gulp-files` it writes one file
per gulp, named after the gulp's start time (UTC) and the beam number, for
example `2026-11-12-13:53:51_01.cand`. This suits live searches, where
candidates should reach disk while the stream runs.

An existing file of the same name is overwritten.

## The `.cand` format

Each row is one candidate, with 23 tab-separated columns and no header.
The first nine follow the common single-pulse layout; the rest describe the
band of the detection and its strongest sub-band member.

| # | Column | Meaning |
|---|---|---|
| 1 | `snr` | Detection S/N |
| 2 | `samp_idx` | Sample index of the detection, counted from the start of the input |
| 3 | `time` | `samp_idx * tsamp`, seconds (a [baseband search](baseband.md#candidates) adds the time of output sample 0) |
| 4 | `filter_idx` | Width-trial index |
| 5 | `dm_idx` | DM-trial index |
| 6 | `dm` | DM (pc cm⁻³), six decimals |
| 7 | `members` | Number of detections merged into this row |
| 8, 9 | `begin`, `end` | First and last above-threshold sample |
| 10, 11 | `f_low`, `f_high` | Frequency edges (MHz) of the band searched |
| 12, 13 | `chan_begin`, `chan_end` | Inclusive channel extent of that band, in the order frost reads channels (after `--fswap`) |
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
carries the fewest trials; near a bright pulsar that band can be a weak DM
wing far from the pulse's own DM, for example S/N 19 at DM 218 for a pulse
of S/N 236 at DM 478.

### Times

`samp_idx` counts samples from the start of the input. It marks the end of
the matched filter's window, at the pulse's arrival at the bottom edge of
the searched band. To convert it to an absolute time, add `time` to the
observation's start time, which `--provenance` records in `run.toml`
(`input.start_mjd`). The `.cand` file itself has no absolute time column.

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
print(cands.sort_values("snr", ascending=False).head())
```
