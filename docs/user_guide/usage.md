# Recipes and tuning

Every option has a default, so a search needs only an input and a DM range.
What to change depends on the band, the RFI and whether the channels were
coherently dedispersed.

## Starting point

A GPU search of intensity data for broad-band and band-limited bursts:

```bash
frost --file obs.fits --device cuda \
      --dm-min 100 --dm-max 1000 --dm-max-snr-loss 0.05 \
      --subband-levels 3 --boxcar-max 512 \
      --rfi-zero-dm zdot --rfi-moments --rfi-iqrm \
      --provenance -v --output-dir out
```

On a CPU, leave out `--device cuda` and set `--nthreads N`. `-v` prints
the plan, memory and progress, and `--provenance` records every effective setting in
`out/run.toml`.

## What to change

| When | Change | Why |
|---|---|---|
| Band of 2-3 GHz or more | `--rfi-zero-dm poly` | [Transforms](rfi.md#transforms) |
| DM below about 20 pc cm⁻³ | `--rfi-zero-dm off` | Zero-DM filters also remove pulses that sweep the band in less than their own width |
| Large dispersion sweep (below about 2.5 GHz, high `--dm-min`) and impulsive RFI | `--rfi-broad-boxcar-max 16` to `64` | [Broad-band excision](rfi.md#default-strategies); keep `1` when the sweep at `--dm-min` is short |
| Persistent RFI bands or a gradual band edge | `--zap-freqs LO HI`, `--kill-file FILE` | [Static masks](rfi.md#static-masks) |
| Channels coherently dedispersed | `--coherent-dm auto`, or the DM itself | [Coherently dedispersed data](search.md#coherently-dedispersed-data) |
| Very bright, narrow bursts in a clean band | `--rfi-thresh 6` to `7` | [Default strategies](rfi.md#default-strategies) |
| Most S/N for every width | `--wtsp 1.5` or `1.25` | [Widths](search.md#widths) |
| A bright pulsar in the field | `--cluster-mode seeded --peak-mode across_widths` | [Bright periodic sources](candidates.md#bright-periodic-sources) |
| Too many weak candidates | `--detect-thresh 7` to `8`, or fewer `--subband-levels` | [Sub-band search](search.md#sub-band-search) |
| A small GPU | `--waterfall-nbits 8` | [Memory and performance](resources.md) |

## Many files on one GPU

Check the estimated device and host memory that `-v` prints for one file
before running several `frost` processes at once. On a GPU with 40-48 GiB,
two processes often use the storage better than one. Pair a low-frequency
band (many DM trials) with a high-frequency one, so that their memory peaks
balance.
