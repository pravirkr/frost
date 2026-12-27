# RFI excision

Before searching, frost cleans each gulp and calibrates every channel to
zero mean and unit noise. Two strategies are on by default; the others are
opt-in, each with its own switch: an option, or a key of the
[configuration file](configuration.md).

| Strategy | Finds | Default | Switch |
|---|---|---|---|
| Narrow-band excision | single bright samples in one channel | on | `--rfi-narrow` / `--no-rfi-narrow` |
| Broad-band excision | bright time samples across the band at DM 0 | on | `--rfi-broad` / `--no-rfi-broad` |
| Dead channels | channels that never change | always | — |
| Static masks | channels you name | none | `--zap-chans`, `--zap-freqs`, `--kill-file` |
| Dropouts | blanked or dropped spectra | off | `rfi.dropout.enabled` |
| Channel moments | channels with outlying statistics | off | `--rfi-moments` |
| IQRM | channels with outlying noise (Morello et al. 2022) | off | `--rfi-iqrm` |
| Kadane along time | weak, long-lived narrow-band RFI (Men & Barr 2024) | off | `rfi.kadane_channel.enabled` |
| Kadane across frequency | wide-band bursts of RFI in one spectrum (Men & Barr 2024) | off | `rfi.kadane_spectrum.enabled` |
| Zero-DM subtraction | common-mode RFI (Eatough et al. 2009) | off | `--rfi-zero-dm subtract` |
| zdot | common-mode RFI with per-channel gain (Men et al. 2019) | off | `--rfi-zero-dm zdot` |
| Polynomial zero-DM | broadband fluctuations of changing spectral shape | off | `--rfi-zero-dm poly` |

Each gulp is cleaned in three steps: measure every channel's level and noise
and mask bad channels; find and replace bad samples and time samples; then
apply the zero-DM transform and calibrate.

For dirty data a good first step beyond the default is channel masking:

```bash
frost --file obs.fil --dm-max 1000 --rfi-moments --rfi-iqrm
```

## Calibration

frost splits each gulp into windows of `--baseline-length` seconds
(default 2). In each window it measures every channel's level and noise
with a robust estimator that ignores outliers, and rescales the channel to
zero mean and unit noise. Masked channels are set to zero and excluded from
the search's noise model, so masking channels does not bias the S/N of the
remaining band.

## Default strategies

**Narrow-band excision** flags single samples more than `--rfi-thresh`
standard deviations (default 5) from their channel's level. It is skipped
for data with 4 or fewer bits, where a few quantisation levels make it
meaningless. A very bright burst with narrow scintles can reach the
threshold in single samples; on a clean band, `--rfi-thresh 6` to `7` avoids
clipping it.

**Broad-band excision** averages the cleaned band at DM 0, removes a
running baseline, and flags time samples whose band average is more than
`--rfi-thresh` standard deviations out. `--rfi-broad-boxcar-max N` also
searches that series with boxcars up to `N` samples wide, to catch wider
broad-band RFI (default 1, single samples only). Each width is compared with
its own measured noise, so slow gain fluctuations shared across the band do
not trip the wider boxcars.

Every flagged time sample is replaced in every channel, so a pulse that
crosses it loses that part of its signal. frost warns when a gulp has more
than 5% of its time samples replaced; `-vv` logs the counts of every gulp.

A wide `--rfi-broad-boxcar-max` can mistake a bright burst for zero-DM RFI and
erase it when the burst sweeps the band in only a few milliseconds, as it does
at high frequencies, in narrow bands and at low DMs. Keep the default there.
When `--dm-min` is above 0, frost warns at startup if the widest boxcar
exceeds 25% of the dispersion sweep at `--dm-min`.

`--rfi-thresh` sets the threshold of both.

## Replacing flagged data

The key `rfi.fill` chooses what replaces flagged samples:

- `neighbour` (default): a flagged sample takes the value of a random clean
  sample in a nearby channel at the same time; a flagged time sample takes,
  in each channel, the value at a random nearby clean time.
- `mean`: the channel's level.
- `noise`: Gaussian noise at the channel's level and noise.

Random choices depend only on `rfi.seed`, so a run is reproducible and
does not depend on the number of threads.

## Static masks

To mask channels you already know are bad:

- `--zap-chans START END` masks channels `START` to `END`, inclusive and
  0-based. Repeat it for several ranges.
- `--zap-freqs LO HI` masks every channel within `LO` to `HI` MHz. Repeat it
  for several ranges. Prefer it for masks reused across observations with
  different channel counts.
- `--kill-file FILE` reads a sigproc kill file: one line per channel in the
  file's stored channel order, `1` to keep and `0` to kill. Blank lines and
  `#` comments are allowed. The file must list exactly as many channels as
  the input, and any other content is an error, so a file for a different
  receiver fails instead of masking the wrong channels.

```bash
frost --file obs.fil --zap-chans 0 15 --zap-chans 1000 1023 --zap-freqs 1420 1421
```

Channel numbers count channels in the order the file stores them.

## Opt-in strategies

Their thresholds are set in a [configuration file](configuration.md) under
`[rfi.<strategy>]`.

**Dropouts** (`rfi.dropout`) flags spectra whose spread across channels
is below `min_std_fraction` (0.1) of the gulp's typical spread, plus one sample
either side: blanked or dropped packets.

**Channel moments** (`--rfi-moments`) computes each channel's mean,
standard deviation, skewness, excess kurtosis and lag-1 autocorrelation
over the gulp, and masks a channel when any of them lies more than
`threshold` (4) inter-quartile ranges outside the middle half of all channels.
`kurtosis_max` adds an absolute limit on kurtosis (0, the default: none). Masks hold for the whole gulp.

**IQRM** (`--rfi-iqrm`, Morello et al. 2022) compares each channel's noise
with its neighbours' up to a tenth of the band away and masks high-noise
outliers (`threshold`, default 3). It also masks out-of-band receiver rolloff channels whose robust
noise drops below 5% of the passband's 90th-percentile noise.

`rfi.mask_grow = N` widens every channel masked by moments or IQRM by `N`
channels on each side. Static masks are not grown.

**Kadane along time** (`rfi.kadane_channel`, Men & Barr 2024) finds, in
each channel, the run of samples with the largest summed deviation, and
flags it if it is significant above `threshold` (7) and lasts at least
`min_duration` (0.05) seconds. It catches weak, slow narrow-band RFI that a
per-sample threshold misses.

**Kadane across frequency** (`rfi.kadane_spectrum`) finds, in each
spectrum, the most significant run of adjacent channels, and flags it if it
spans at least `min_bandwidth` (10) MHz, at the same `threshold`. When the run
covers more than `whole_band_fraction` (0.8) of the band, the whole spectrum is flagged.

## Transforms

**Zero-DM filtering** (`--rfi-zero-dm subtract`, Eatough et al. 2009)
subtracts the band average from every channel at each time. **zdot**
(`--rfi-zero-dm zdot`, Men et al. 2019) subtracts a per-channel fit of the
band average instead, which also removes common-mode RFI that reaches
channels with different gains. **Polynomial zero-DM** (`--rfi-zero-dm poly`)
subtracts, at each time, a smooth polynomial fit across the band (degree
`--rfi-zero-dm-degree`, default 8). It also removes broadband gain
fluctuations whose spectral shape changes with time, which zdot cannot. On
wide bands such as Parkes UWL (several GHz) these otherwise add up along
dispersion sweeps and make wide-width S/N too high; higher degrees remove more
of them, and more of low-DM or band-limited pulses.

As a rule, use `zdot` for bands up to about 1 GHz and `poly` for 2-3 GHz or
more. Degree 8 follows structure about an eighth of the band wide, so on a
narrow band it can fit and remove much of a band-limited burst; `zdot`, or a
degree of 2 to 4, does not.

```{warning}
All of them remove all signal at DM 0, so candidates near DM 0 become
meaningless. They also cost S/N for low-DM, wide pulses that sweep the band
in less than their own width.
```

Transforms need data with at least 8 bits per sample.

## Short gulps

The final gulp of a file can be short. A gulp of fewer than 64 spectra is
too short to measure channel statistics, so it reuses the calibration and
masks of the previous gulp. An input that is that short from the start is
calibrated with its own mean and noise, and transforms are skipped.

## Developer details

The algorithms, their statistics and the order of the passes are described
in [`docs/rfi.md`](https://github.com/pravirkr/frost/blob/main/docs/rfi.md)
in the repository.
