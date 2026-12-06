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

frost reads the voltages into a ring buffer in host memory. Each search block
takes every subband from its own offset in the ring: the offset removes the
dispersion delay at `--dm-min`. A block therefore spans only the sweep of
`--dm-max` minus `--dm-min`, however high the DM. dmt's `CohFDMTBoxcar`
then does three things:

1. dedisperses each subband coherently at a few coarse DMs;
2. dedisperses the channels of each coarse DM with FDMT, at fine DM steps;
3. searches every fine DM with boxcars up to `--boxcar-max` output samples.

Each channel is normalised to zero mean and unit noise within a block. On a
GPU, each block is uploaded once and searched on the device. The last, short
block is searched as it is, without padding.

`--zap-freqs` removes frequency ranges from every block before the channel
statistics. The other RFI strategies of the intensity search do not apply to
raw voltages.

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

The ring holds the largest subband offset plus one block and one stride of
voltages for every subband. That grows with `--dm-min` and with the
bandwidth. `-v` logs its size and the engine's memory. dmt sizes the block to
fit the memory pool: the device on a GPU run, host RAM on a CPU run, or
`--memory-mib`. The pool keeps 10% headroom and also holds frost's buffers.
