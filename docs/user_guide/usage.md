# Practical usage and recommended settings

Every `frost` option has a safe default, so a basic search needs only an input
and a DM range. In practice, optimal sensitivity and false-alarm control depend
on the observing frequency, instantaneous bandwidth, RFI environment, and
whether the data were coherently dedispersed. This page gives receiver-agnostic
recipes and rules of thumb for choosing flags.

## Recommended starting point

For a general GPU search of channelised intensity data (`.fil`, `.sf`/`.fits`,
or `.h5`) for both broadband and band-limited bursts:

```bash
frost \
  --file obs.fits \
  --device cuda \
  --dm-min 100 --dm-max 1000 --dm-max-snr-loss 0.05 \
  --subband-levels 3 --boxcar-max 512 \
  --rfi-zero-dm zdot --rfi-moments --rfi-iqrm \
  --profile --provenance -v \
  --output-dir out
```

Key defaults relied on here:

- **`--nsamps-gulp` is omitted:** frost automatically keeps the `262144`-sample
  gulp whenever it fits comfortably within the memory pool, falling back to a
  shorter gulp only when memory is tight.
- **`--rfi-broad-boxcar-max` is `1` (default):** excises single-sample
  broadband spikes without risking self-zapping of short dispersion sweeps.
- **`--profile --provenance -v`:** logs memory estimates, effective gulp size,
  stage timings, per-plane drops, and writes the full effective configuration
  and input metadata to `out/run.toml`.

For CPU runs, omit `--device cuda` and pass `--nthreads N`.

## Choosing `--rfi-zero-dm` by bandwidth

Zero-DM transforms suppress common-mode broadband RFI across the band, but the
right choice depends strongly on instantaneous bandwidth:

| Receiver bandwidth | Recommended `--rfi-zero-dm` | Rationale |
|---|---|---|
| Narrow to moderate (`≲ 1 GHz`) | `zdot` (or `poly --rfi-zero-dm-degree 2`) | Removes common-mode RFI with per-channel gain scaling while preserving band-limited and broad (`≳ 4–5 ms`) pulses. |
| Ultra-wideband (`≳ 2–3 GHz`) | `poly` (default degree `8`) | Removes time-varying broadband spectral ripples across wide bands that otherwise accumulate along dispersion sweeps and inflate wide-boxcar S/N. |
| Very low-DM searches (`DM ≲ 20 pc cm⁻³`) | `off` (or `zdot` with caution) | Any zero-DM filter attenuates pulses whose in-band dispersion sweep is comparable to or shorter than their pulse width. |

Why degree matters on moderate bandwidths: `--rfi-zero-dm poly` with its
default degree `8` fits 9 parameters per spectrum—a characteristic spectral
scale of roughly `BW / 8`, with extra freedom at the band edges. On a sub-GHz
band, a broad band-limited burst sitting near one edge of the band spans a
similar fraction of the channels at any given instant, so a high-degree
polynomial can fit and subtract a large fraction of the burst's flux. Using
`--rfi-zero-dm zdot` (or lowering `--rfi-zero-dm-degree` to `2–4` if gentle
slope detrending is needed) avoids attenuating such bursts while keeping
broadband RFI well controlled.

## Setting `--rfi-broad-boxcar-max` by dispersion sweep

Broad-band excision searches the zero-DM band average with boxcars up to
`--rfi-broad-boxcar-max` samples (default `1`). Wide broad-band boxcars help
catch multi-millisecond impulsive broadband RFI, **but only when the minimum
real dispersion sweep across the active band is much wider than the boxcar**.

- **High observing frequencies (`≳ 2.5–3 GHz`), narrow bands, or low
  `--dm-min`:** keep `--rfi-broad-boxcar-max 1`. At high frequency, even a
  moderate-DM burst sweeps the entire band in only a few milliseconds; a wider
  zero-DM boxcar (e.g., `32–64` samples) will mistake bright bursts for
  zero-DM RFI and severely attenuate or erase them.
- **Lower frequencies (`≲ 2.5 GHz`) with large dispersion sweeps:** raising
  `--rfi-broad-boxcar-max` (e.g., `16–64`) can further suppress broadband
  impulsive RFI, provided the widest boxcar stays well below the minimum-DM
  dispersion sweep.

At startup, frost computes the minimum-DM dispersion sweep across the active
band and logs a warning whenever `--rfi-broad-boxcar-max > 1` exceeds 25% of
that sweep. If you see that warning, lower `--rfi-broad-boxcar-max` (usually
back to `1`).

## Channel masking, band rolloff, and static zaps

- Start with **`--rfi-moments --rfi-iqrm`** on any observation with narrowband
  or intermittent RFI.
- **Out-of-band receiver rolloff:** `--rfi-iqrm` automatically flags dead or
  deeply attenuated rolloff channels whose robust noise falls below 5% of the
  passband's 90th-percentile noise. Sub-band planes left with fewer than 25%
  active channels are skipped automatically so masked band edges do not
  generate spurious sliver detections.
- **Static zaps (`--zap-freqs` / `--kill-file`):** if a receiver has a gradual
  rolloff skirt above the 5% cutoff or persistent, wide terrestrial bands
  (e.g., mobile/telecom or satellite allocations), mask them explicitly with
  `--zap-freqs LO HI` (repeatable) or `--kill-file`. Prefer `--zap-freqs` when
  reusing masks across setups with different channel counts.

## Coherently dedispersed inputs

For filterbanks whose channels were coherently dedispersed to a fixed DM:

- Pass **`--coherent-dm auto`** when the input header records the coherent DM
  (PSRFITS `CHAN_DM` or sigproc `refdm`), and keep **`--dm-max-snr-loss`**
  enabled (e.g., `0.05`–`0.1`) rather than `--dm-tol` so the DM grid refines
  properly near the coherent DM.
- **Verify the header metadata:** some recording pipelines record coherent DM
  only in free-form history entries and leave standard header fields unset
  (`refdm = 0`). Check `coherent_dm` in `run.toml` or the `-v` startup log,
  and pass **`--coherent-dm <DM>`** explicitly whenever the input does not
  populate the standard keyword.

## Sensitivity and candidate-budget tuning

- **Boxcar width spacing (`--wtsp`):** the default `2` (powers of two: 1, 2,
  4, …) gives the highest throughput. Setting `--wtsp 1.5` or `1.25` recovers
  roughly `5–8%` S/N for pulses whose width falls midway between powers of two,
  at a modest compute cost.
- **Narrow-band threshold (`--rfi-tol`):** the default `5.0` suits most data.
  On clean high-frequency bands where very bright (`≳ 50σ`), narrow
  scintillating bursts are expected, raising `--rfi-tol` to `6.0–7.0` prevents
  single-sample narrow-band excision from clipping the brightest spectral
  scintles.
- **Sub-band search depth (`--subband-levels`):** levels `2` (11 planes) or
  `3` (26 planes) capture band-limited bursts effectively. Higher levels
  increase the trials factor and weak noise crossings; raise `--detect-thresh`
  (e.g., `7`–`8`) or filter `snr_best` downstream if raw row volume matters.
- **Protection against wide-width RFI crowding:** when per-DM candidate caps
  are hit in strong RFI, frost splits each DM row's quota between narrow widths
  (`w² ≤ boxcar_max`) and wide widths so wide red-noise excursions cannot evict
  narrow bursts. Expect higher narrow-width row counts in severely RFI-affected
  bands when no static kill file is applied; use `snr_best`, `dm_best`, and
  `n_extents` (see [Candidates](candidates.md)) or a downstream classifier to
  prioritise candidates.

## Batch and multi-subband GPU runs

When processing many files or multi-subband receivers on a single GPU:

- Check **`Estimated device memory`** and **`Estimated host memory`** in the
  `-v` startup log of a representative run before choosing concurrency.
- On high-VRAM GPUs (e.g., 40–48 GiB), running **2 concurrent `frost`
  processes per GPU** often improves aggregate storage throughput while staying
  well inside both VRAM and host RAM budgets.
- Pair memory-heavy low-frequency sub-bands (many DM trials) with lightweight
  high-frequency sub-bands (few DM trials) in the same wave so peak VRAM and
  host RSS stay balanced.

## Quick-reference summary

| Scenario | Key flags beyond `--file`, `--dm-min`, `--dm-max`, `--output-dir` |
|---|---|
| General sub-GHz band (`≲ 2.5 GHz`, RFI present) | `--device cuda --dm-max-snr-loss 0.05 --subband-levels 3 --boxcar-max 512 --rfi-zero-dm zdot --rfi-moments --rfi-iqrm --rfi-broad-boxcar-max 64` *(only if 64 samples < 25% of min-DM sweep)* |
| High-frequency sub-GHz band (`≳ 2.5–3 GHz`) | `--device cuda --dm-max-snr-loss 0.05 --subband-levels 3 --boxcar-max 512 --rfi-zero-dm zdot --rfi-moments --rfi-iqrm --rfi-broad-boxcar-max 1` |
| Ultra-wideband receiver (`≳ 2–3 GHz` BW) | `--device cuda --dm-max-snr-loss 0.05 --subband-levels 3 --boxcar-max 512 --rfi-zero-dm poly --rfi-moments --rfi-iqrm --rfi-broad-boxcar-max 1` |
| Coherently dedispersed targeted search | Add `--coherent-dm auto` *(or explicit `--coherent-dm <DM>` if header unset)* |
| Maximum S/N on borderline or very bright bursts | Add `--wtsp 1.5` *(or `1.25`)* and optionally `--rfi-tol 6.0` on clean bands |
