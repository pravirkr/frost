# Baseband search

`frost baseband` searches raw voltages with coherent dedispersion, rather
than an intensity stream. It reads GUPPI RAW files, such as those recorded by
Breakthrough Listen, and writes the same `.cand` rows as an intensity search:

```bash
frost baseband \
    --file BLP03/*_0003.*.raw BLP04/*_0003.*.raw \
    --sideband lower --freq-range 660 942 \
    --tsamp 5.46 --dm-min 36 --dm-max 42 --device cuda
```

The subcommand has its own options (see the [CLI reference](../reference/cli.md#baseband-search)).
An intensity-only option such as `--subband-levels` or `--nsamps-gulp` is an
error here, on the command line or in a configuration file.

## Input

Pass every bank's files of one scan to `--file`, in any order. frost groups
them into banks by observing frequency, orders each bank's files by packet
index, and joins the banks in frequency. Banks must be contiguous in
frequency. When one bank holds a block more than another, they are trimmed
to their common time span. The stream must be complex, dual-polarisation
voltages at 2, 4 or 8 bits.

`--freq-range LO HI` keeps only the subbands whose centre lies in that range.
Use it to drop empty subbands at the edges of the receiver's response.
Dropped subbands, and banks with no subband in range, are never read, so they
cost no read time, memory or search time.

Two settings are required:

- `--sideband upper|lower`. GUPPI headers record whether the subbands run up
  or down in frequency, but not whether each subband's spectrum is inverted.
  The wrong choice makes the search see noise. Breakthrough Listen data from
  the GBT are `lower`. A pulsar of known DM checks the choice.
- `--tsamp US`, the time resolution in microseconds. Each subband is split
  into *n_p* channels by a critically sampled filterbank, so the time
  resolution is *n_p* subband samples and the search has *n_p* channels per
  subband. frost rounds the target to an *n_p* that factors into 2, 3, 5 and
  7, and logs the result with `-v`. A finer resolution needs more coherent
  DM trials and more time.

## How a block is searched

frost reads the voltages into a ring buffer in host memory using a background
reader thread by default (`--async-io`, disable with `--no-async-io`). Each
search block takes every subband from its own offset in the ring: the offset
removes the dispersion delay at `--dm-min`. A block therefore spans only the
sweep of `--dm-max` minus `--dm-min`, however high the DM. dmt's
`CohFDMTBoxcar` then does three things:

1. dedisperses each subband coherently at a few coarse DMs;
2. dedisperses the channels of each coarse DM with FDMT, at fine DM steps;
3. searches every fine DM with boxcars up to `--boxcar-max` output samples
   (default 128, unlike the intensity search's 4096).

Each channel is normalised to zero mean and unit noise within a block. On a
GPU, each block is uploaded once and searched on the device. The last, short
block is searched as it is, without padding.

## RFI excision

Inside the search the channels are already dedispersed, so a broad-band
burst at zero DM is smeared over the sweep. frost therefore looks for RFI
in a zero-DM view of the voltages before they are searched:

1. Each stretch of voltages is channelised into a filterbank view with the
   search's own edge-aligned channels (*n_p* per subband, in `[1, 4096]`) and
   rows of about 0.5 ms, on the GPU for a GPU run.
2. The intensity search's RFI cleaner analyses the view, with the
   `[rfi]` strategies that flag channels or time samples: dead channels,
   `moments`, `iqrm` and `mask_grow` for channels, `broad`, `dropout` and
   whole-band `kadane_spectrum` for time. `frost baseband` turns `moments`
   and `iqrm` on unless the CLI or configuration file sets them, and exposes
   these view-applicable `--rfi-*` flags directly on the command line (see the
   [CLI reference](../reference/cli.md#baseband-search)). Cell-level excision,
   fills, zero-DM filtering and equalisation do not apply.
3. Flagged time samples, and samples the recorder lost, are overwritten in
   the ring with noise that matches each subband's polarisations in level
   and in the sample encoding (2, 4 or 8 bits), before any block reads them.
4. Each search block leaves out the channels the cleaner flagged in the
   data that block reads, subband by subband. The analysis therefore runs
   ahead of the search by a block and the largest subband offset.

Blocks default to at least 50% new output (the rest is the overlap the next
block reads again), balancing device and host memory against I/O copies and
per-block candidate capacity. If the device or host memory pool cannot hold
that, frost falls back to 25% with a warning. On scan 0006 of AGBT24B_066_01
(96 subbands of 64 channels, DM 495–525, 45.8 s, RTX 6000 Ada), about 14.5% of
the channels are masked on average and the full scan runs at 1.2x real time
(37.4 s wall, 2.7 GiB GPU engine, 4.4 GiB peak host RSS).

`--zap-freqs` removes frequency ranges from every block before the channel
statistics, at the search's own frequency resolution.

A switched calibration noise diode is not RFI: it changes the power of the
whole band about half of the time, and the search responds to its edges at
every DM.

## Candidates

Rows follow the [`.cand` format](candidates.md). Sample indices count output
samples at the plan's time resolution. The `time` column is seconds from the
first raw sample of the stream, for arrival at the bottom edge of the band.
DMs are those of the fine trials, computed in double precision. When two
coarse DMs overlap, each DM is reported by one of them only.

With `--provenance`, `run.toml` records the stream (subbands, banks, sampling
interval, band edges, sideband) and the plan (*n_p*, channels, coarse and fine
DM trials, block and stride, and the time of output sample 0).

## Memory

The ring holds the largest subband offset plus one block, one stride and
one RFI analysis block of voltages for every subband, plus one (or two with
`--async-io`) stride-sized read buffers. That grows with `--dm-min`, with the
bandwidth and with the block length. `-v` logs its size and the engine's
memory. frost plans the block through `CohFDMTBoxcar::estimate_plan()` without
allocating engine buffers, fitting both the engine and frost's own buffers into
90% of the memory pool (device memory on a GPU, host RAM on a CPU, or
`--memory-mib`). On GPU runs, frost also checks available host memory (cgroup
aware), shortening from 50% to 25% useful output before warning if host memory
is tighter than the GPU.
