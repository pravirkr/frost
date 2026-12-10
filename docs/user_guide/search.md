# The search

frost dedisperses each gulp with the Fast Dispersion Measure Transform
(FDMT, Zackay & Ofek 2017), convolves every DM trial with matched filters
of increasing width, and keeps peaks above a threshold. The search engine is
[dmt](https://github.com/pravirkr/dmt)'s `FDMTBoxcar`.

## DM trials

`--dm-min` and `--dm-max` (default 0 and 1000 pc cm⁻³) bound the search.
frost spaces the trials so that the S/N lost between two neighbouring
trials stays small:

- `--dm-max-snr-loss F` (default 0.1) is the largest fractional S/N loss
  of a pulse halfway between two trials, using dmt's model of every channel
  (dispersion across the band, smearing inside each channel, sampling and
  the widths searched). Smaller values mean more, finer trials. The default
  is provisional and will be calibrated with injected pulses.
- `--dm-pulse-width` (default 40 µs) is the intrinsic pulse width assumed
  when spacing the trials.

The trials end at `--dm-max`, so the DM range must span at least one
sample of dispersion delay across the band; frost refuses a smaller range.
Raise `--dm-max` for distant sources. The number of trials grows with the
range and the band, and so do run time and memory.

`--dm-max-snr-loss 0` uses the earlier rule instead (Levin 2012), with
`--dm-tol` (default 1.25) as the allowed smearing growth between trials.
It evaluates the smearing at the band centre, so on wide bands it can lose
more than intended (up to 16% on Parkes UWL at 704–4032 MHz), and it
ignores coherent dedispersion. Its last trial may lie beyond `--dm-max`.

### Coherently dedispersed data

Some backends coherently dedisperse each channel to a fixed DM before
writing it (PSRFITS `CHAN_DM`, sigproc `refdm`). Near that DM, a pulse is
no longer smeared inside a channel, so it is narrower and the trials must
be finer to keep it:

- `--coherent-dm DM` tells frost the DM the channels were dedispersed to,
  and `--coherent-dm auto` reads it from the input. The default is 0,
  which treats the data as ordinary filterbank data. frost logs the input's
  value when it records one and the option is 0.
- With a coherent DM, the matched filters in each channel cover only the
  remaining smearing, `|DM - coherent DM|`, which keeps S/N near that DM.
- The default DM grid then places more trials near the coherent DM. The
  `--dm-tol` rule does not model coherent dedispersion and is far too
  coarse there (frost warns).

Candidate times still refer to the arrival time at the bottom edge of the
band. A peak can move by a sample, because the matched filters in each
channel change.

```bash
frost --file obs.sf --dm-min 100 --dm-max 1100 --coherent-dm auto
```

## Widths

Each DM trial is convolved with filters 1, 2, 4, … samples wide, up to
`--boxcar-max` (default and maximum 4096):

- `--wtsp` sets the spacing of widths: 2 doubles each time, 1 tries every
  width, and values in between (1.5) give a geometric spacing.
- `--trapezoid` uses trapezoids, whose two edge samples carry half weight,
  for widths of 3 and more. They suit pulses that fall between samples or
  have soft edges, and cost about 5% S/N on flat pulses aligned with the
  samples. Boxcars are the default.

The noise of every DM and width is known exactly from the transform, so the
S/N of every trial is on the same scale without any measured correction.

## Threshold and peaks

`--detect-thresh` (default 6) is the S/N threshold, applied to every DM,
width and sub-band alike.

A pulse stays above threshold for several samples. `--peak-mode` chooses
which samples become detections:

- `per_width` (default): one peak per above-threshold run, for each width.
- `across_widths`: one peak per run, over all widths together.
- `all`: every sample above threshold. This can produce a very large
  number of rows.

## Sub-band search

A burst that is bright in only part of the band is diluted when the whole
band is summed. `--subband-levels` also searches parts of the band:

| Level | Planes searched | Total |
|---|---|---|
| `0` (default) | the full band | 1 |
| `1` | the full band, both halves, and the half straddling the middle | 4 |
| `2` | also the four quarters and the three quarters straddling their boundaries | 11 |
| `3` | also the eighths and the seven eighths straddling their boundaries | 26 |
| `4` | also the sixteenths and the fifteen straddling their boundaries | 57 |

Each further level `d` adds `2^d` bands and the `2^d - 1` bands straddling
their boundaries. The deepest level is one short of the FDMT tree's depth:
12 for 6656 channels, 9 for 1024; frost says so if a level is too deep.

All planes use the same `--detect-thresh`. Searching more planes also means
more trials, and so more false detections from noise at a given threshold;
frost does not yet correct for this.

`--subband-max-snr-loss F` makes sub-band searches cheaper: each
sub-band searches only the DM trials it needs at that S/N loss (a narrow
band needs far fewer than the full band) instead of every trial the
transform computes. The full band is never pruned. Narrow sub-bands can
lose up to about 1.5 times `F`.

A burst detected in several planes is merged into one row (see
[Candidates](candidates.md)), which records both the widest band that
detected it and the band where it was strongest.

```bash
frost --file obs.fil --dm-max 2000 --subband-levels 2
```

## Rate limit

`--max-giant-rate R` caps the detections kept from each plane at `R` per
minute of data. Once a gulp exceeds the cap in a plane, frost drops that
plane's remaining detections for the gulp and logs a warning. Detections
are dropped in engine order, not by S/N, so this is a guard against RFI
storms, not a way to choose the best candidates. It is off by default.

## Capacities

Two limits bound the memory used for detections:

- `--max-candidates` (default 131072) per engine call, over all planes;
- `--max-cands-per-dm` (default 16) per plane and DM trial.

With `keep_brightest` (below) and `--subband-levels` above 0, frost raises
`--max-candidates` to the DM rows searched over all planes (narrow
sub-bands search fewer) times `--max-cands-per-dm`, and logs it, so the call-wide limit does not drop
detections the per-trial stores kept. A larger value you set is kept.

When a gulp produces more, the extra detections are dropped and frost warns
once with the counts. `--overflow-policy` chooses which survive:

- `keep_brightest` (default): each plane and DM trial keeps its
  `--max-cands-per-dm` brightest detections using a soft-floor logarithmic
  width split (`width^2 <= boxcar_max` vs `width^2 > boxcar_max`, reserving
  half the per-trial slots for narrow detections and half for wide ones while
  lending unused slots across bands so wide-boxcar red noise cannot evict
  narrow bursts), and the call keeps the `--max-candidates` brightest of
  those. The result is deterministic. The per-trial store is held in memory,
  so `--max-cands-per-dm` must be at most 1024.
- `drop_new`: the first ones found are kept. Which those are depends on
  the order the engine works in, so a bright burst can be dropped while
  RFI elsewhere in the gulp is kept.

 Persistent overflow usually means unexcised RFI or a
threshold that is too low; see [RFI excision](rfi.md).
