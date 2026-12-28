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
  the widths searched). Smaller values mean more, finer trials.
- `dedisp.dm_pulse_width` (default 40 µs; a configuration key) is the
  intrinsic pulse width assumed when spacing the trials.

The delay across the band at `--dm-max` must be at least half a sample; frost
refuses a smaller one. Raise `--dm-max` for distant sources. The number of trials grows with the
range and the band, and so do run time and memory.

### Coherently dedispersed data

Some backends coherently dedisperse each channel to a fixed DM before
writing it (PSRFITS `CHAN_DM`, sigproc `refdm`). Near that DM, a pulse is
no longer smeared inside a channel, so it is narrower and the trials must
be finer to keep it:

- `--coherent-dm DM` tells frost the DM the channels were dedispersed to,
  and `--coherent-dm auto` reads it from the input. The default is 0,
  which treats the data as ordinary filterbank data. With `-v`, frost prints the
  input's value when it records one and the option is 0. Some recorders leave
  the header field empty: check `coherent_dm` in `run.toml` or the log, and
  give the DM yourself if so.
- With a coherent DM, the matched filters in each channel cover only the
  remaining smearing, `|DM - coherent DM|`, which keeps S/N near that DM.
- The DM grid then places more trials near the coherent DM.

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
  width, and values in between give a geometric spacing. `1.5` or `1.25`
  recovers about 5-8% of the S/N of a pulse midway between two powers of 2, for
  more search time.
- `search.use_trapezoid = true` (a configuration key) uses trapezoids, whose
  two edge samples carry half weight, for widths of 3 and more. They suit pulses that fall between samples or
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
more trials, and so more false detections from noise: raise `--detect-thresh`
if weak candidates are a problem. A plane left with fewer than 25% of its
channels unmasked is not reported.

`dedisp.subband_max_snr_loss = F` (a configuration key) makes sub-band
searches cheaper: each sub-band searches only the DM trials it needs at that S/N loss (a narrow
band needs far fewer than the full band) instead of every trial the
transform computes. The full band is never pruned. Narrow sub-bands can
lose up to about 1.5 times `F`.

A burst detected in several planes is merged into one row (see
[Candidates](candidates.md)), which records both the widest band that
detected it and the band where it was strongest.

```bash
frost --file obs.fil --dm-max 2000 --subband-levels 2
```

## Capacities

Two limits bound the memory used for detections:

- `--max-cands-per-dm` (default 16, at most 1024) per plane and DM trial and
  gulp;
- `search.max_candidates` (default 131072, a configuration key) per gulp, over
  all planes. A sub-band search raises it, so that it never drops what the
  first limit kept.

When a gulp produces more, the brightest detections are kept. A bright burst
or RFI fills the first limit in most searches, so what it drops is only
counted, in `run.toml` and at `-vv`; frost warns once when the second one drops
detections. Half of the slots of each DM trial are reserved for
narrow widths (`width^2 <= boxcar_max`) and half for wide ones, and unused
slots are lent across, so wide RFI cannot crowd out narrow bursts.

Persistent overflow usually means unexcised RFI or a threshold that is too
low; see [RFI excision](rfi.md).
