# Inputs

frost reads one input per run: files (`--file`) or a PSRDADA ring buffer
(`--dada-key`). Readers come from
[psrio](https://github.com/pravirkr/psrio).

## Files

```bash
frost --file obs.fil --dm-max 1000
frost --file obs.h5 --dm-max 1000
frost --file obs_0001.sf obs_0002.sf obs_0003.sf --dm-max 1000
```

`--file` accepts:

- **sigproc filterbank** (`.fil`), with 1, 2, 4, 8 or 16-bit integer
  samples or 32-bit float samples;
- **search-mode PSRFITS** (`.sf`, `.fits`, `.sfits`), uncompressed;
- **Breakthrough Listen HDF5 filterbank** (`.h5`, `.hdf5`). frost
  recognises it by name or by content.

The sampling time, frequencies, start time and channel count come from the
file's header. Nothing about the observation is set on the command line.

### Several files

An observation split over several sigproc or PSRFITS files is searched as
one stream: give the files by repeating `--file` or listing them after
it; frost joins them in order of their start times. Every file must have
the same header as the first, and each must start one sample after the
previous one ends; a gap, an overlap or a
header mismatch is an error. Files of different formats do not join, and an
HDF5 filterbank is always searched on its own.

### Several beams in one process

Beams of one observation, such as those of a phased-array feed, can be
searched by one frost process: give each beam's files with its own
`--beam-files` option, in beam order.

```bash
frost --beam-files B00.sf --beam-files B01.sf --beam-files B02.sf \
      --device cuda --nsamps-gulp 65536 --output-dir run1
```

Each beam is searched exactly as a run of its own would search it, and
beam *k* writes its candidates (and `run.toml` with `--provenance`) to
`<output-dir>/beam<k>`. For live data, `--beam-dada-keys KEY...` takes one
PSRDADA ring-buffer key per beam instead. The beams must share the channel count, sampling
time and frequency axis. They share one device and split the memory limit
(`--memory-mib`, or the memory available) evenly with one gulp length: on a
GPU (`cuda` or `hip`) they run in turn on a single host thread, and on the
CPU `--nthreads` is shared out across the beams.
A beam that ends early stops while the others continue. At the end frost
prints the wall time of each gulp cycle (all beams), the figure to compare
with the gulp's duration for a real-time search.

### PSRFITS

frost decodes search-mode PSRFITS to calibrated Stokes I, applying
`DAT_SCL`, `DAT_OFFS`, `ZERO_OFF` and the channel weights `DAT_WTS`. By
default it then requantises the stream to 8 bits as it reads, as
`psrio digifil -b 8` would: each channel is rescaled every 10 s to a fixed
mean and spread. `--psrfits-rescale-clip X` leaves values more than X
standard deviations from a channel's mean out of its next statistics, so
bursts of RFI do not inflate the scale; the default, 0, uses the plain mean
and variance, as dspsr does. 8-bit samples take a quarter of the host
memory of float32.

`--psrfits-nbits 32` searches the calibrated float32 values instead. No
intermediate file is written either way.

frost reads the number of samples the `SUBINT` header's `NSTOT` declares,
as the PSRFITS standard says, even when the file holds more rows. When
`NSTOT` is shorter than the rows, frost warns with both counts: the rest of
the file is not searched until `NSTOT` is corrected in the file.

### Multi-beam HDF5 files

An HDF5 filterbank can hold several beams (or IFs) in one cube. frost
searches one beam per run, chosen with the 0-based `--input-beam`
(default 0):

```bash
for beam in 0 1 2 3; do
    frost --file cube.h5 --input-beam "$beam" --beam "$((beam + 1))" \
          --dm-max 1000 --output-dir "out/beam$beam"
done
```

`--input-beam` is ignored for sigproc files and PSRDADA.

## PSRDADA ring buffers

On Linux builds with PSRDADA (the default there), frost can search a live
stream:

```bash
frost -k dada --dm-max 2000 --per-gulp-files --output-dir out
```

`-k`/`--dada-key` takes the ring's hexadecimal key, with or without `0x`.
frost reads the observation from the ring's DADA header and searches until
the writer ends the stream. `--per-gulp-files` writes one `.cand` file per
gulp, so candidates appear on disk while the stream runs (see
[Candidates](candidates.md)).

To search several rings in one process, pass `--beam-dada-keys` (or run one
`frost -k` per ring).

## Float data

32-bit float samples must be finite. frost checks every sample before
searching and stops with an error naming the sample and channel if it finds
a NaN or infinity. It does not repair such data.

## Channel order and `--fswap`

frost searches positive DMs in the order the channels are stored, ascending
or descending frequency. `--fswap` reverses the channel order as frost reads
it, which searches the mirrored (negative) DM sweep.

Channel numbers in `--zap-chans` and `zap_chans` refer to channels as frost
sees them, after `--fswap`; kill files are mirrored to match, so one file
serves both orders. See [RFI excision](rfi.md#static-masks).

## Beam number in output names

`--beam` sets the 1-based beam number used in per-gulp output file names
(`<utc>_<beam>.cand`). The default, 0, takes the number from the input.
