# Memory and performance

## Gulps and memory

frost processes data in gulps of `--nsamps-gulp` samples (default 262144).
Longer gulps search more efficiently, but memory grows with the gulp, the
number of channels and the number of DM trials.

Before searching, frost estimates the memory it needs and compares it with
what is available:

- With the default gulp, if the estimate does not fit, frost shortens the
  gulp until it does and logs a warning with both sizes.
- A gulp you set with `--nsamps-gulp` is never shortened: if it does not
  fit, frost stops with an error before allocating anything.
- A sub-band search (`--subband-levels` above 0) with the default gulp keeps
  262144 samples only when that takes at most half of the memory. Otherwise it
  shortens the gulp towards four baseline windows; `-v` shows the size.

The gulp is always kept longer than the largest dispersion delay plus the
widest filter. `-vv` logs the estimate by component (input, RFI, FDMT and
search, post-processing, reserve).

`--memory-mib N` sets the budget in MiB; it is capped by what is available.
It applies to the backend that runs the search: host RAM on a CPU run,
device memory on a GPU run. The dedispersion engine gets that budget less
frost's own buffers in the same memory.

`-vv` logs the smallest `--memory-mib` that works at the gulp, and a refused
limit names it too. A smaller budget makes the search slower, because it works
in smaller pieces, and can delay when candidates are written by up to the
dispersion delay.

`--waterfall-nbits 8` passes the cleaned data to the search as 8-bit codes (8
per noise sigma) instead of float32, which removes frost's largest GPU buffer.
S/N changes by about 0.04 sigma, so rows near the threshold can differ. It
saves nothing with `--rfi-zero-dm subtract` or `zdot`, or on a CPU run, where
the float data are kept beside the codes. With memory to spare, float32 is
faster.

A GPU run is also checked against the host memory available to the job
(including a batch-system cgroup limit, as under HTCondor or Slurm): raw
input, RFI summaries, plan tables and candidate post-processing stay in
host memory. With the default gulp, frost shortens the gulp until both fit.
A gulp set with `--nsamps-gulp` is kept, with a warning when its host
estimate is over the job's memory. `-v` prints both estimates.

## Speed

- On the CPU (`--device cpu`), `--nthreads N` sets the OpenMP thread count
  (default 1) and overrides `OMP_NUM_THREADS`. On `cuda` and `hip`, host
  threading is fixed to 1 so GPU cluster jobs need only one CPU core.
- frost reads the next gulp while the current one is searched. Setting
  `async_io = false` in a configuration file saves one gulp of input memory.
- A higher `--dm-max-snr-loss`, lower `--dm-max`, lower `--boxcar-max` or fewer
  sub-band levels all reduce work.
- A build tuned for the local CPU (the default) is faster than a portable
  one; see [Installation](../getting_started/installation.md).

## Measured examples

All on one NVIDIA RTX 6000 Ada (48 GB).

**Three phased-array beams in real time.** CryoPAF L-band, 2304 channels
at 227.8 µs, an S/N ~300 pulsar in every beam (the clustering worst case),
searched by one process:

```bash
frost --beam-files B00.sf --beam-files B01.sf --beam-files B02.sf \
      --device cuda --subband-levels 1 --dm-max 5000 --boxcar-max 256 \
      --nsamps-gulp 131072 --output-dir run1
```

Each 29.9 s gulp cycle of all three beams took at most 8.0 s (median
4.9 s) on 1 CPU core and 12.8 GiB of device memory; with `--dm-max 2000`,
at most 4.9 s (median 3.5 s). With 14.9 s gulps (`--nsamps-gulp 65536`)
and `--dm-max 2000`, at most 4.7 s (median 3.8 s).

**Parkes UWL at sub-band depth 4 and 5.** 6656 channels at 64 µs, 8-bit,
DM 100-1100, `--rfi-zero-dm poly --rfi-moments --rfi-iqrm
--rfi-broad-boxcar-max 64 --boxcar-max 128`, default gulp, 1 CPU core.
An 89.7 s file takes 40 s at `--subband-levels 4` (57 planes, 2.2× real
time) and 67 s at 5 (120 planes, 1.3× real time), with 17.7 and 18.0 GiB
of device memory; depth 5 needs `--memory-mib 10795` or more at this gulp.

**The same search in less device memory.** Peak device memory (from
`nvidia-smi`) and speed at depth 4 on a 17 s file, where fixed costs weigh
more:

| Waterfall | `--memory-mib` | Device memory | Real time |
|---|---|---|---|
| float32 | default | 17.7 GiB | 1.8× |
| float32 | 10752 | 9.3 GiB | 0.6× |
| 8-bit | default | 15.6 GiB | 1.8× |
| 8-bit | 10240 | 8.9 GiB | 1.1× |
| 8-bit | 8192 | 6.8 GiB | 0.9× |
| 8-bit | 7168 | 5.7 GiB | 0.8× |
| 8-bit | 5367 (minimum) | 4.8 GiB | 0.4× |

Float32 needs at least 10308 MiB here and 8-bit 5367 MiB; the search slows
sharply near those minima.

**Baseband voltages.** A 45.8 s GUPPI RAW scan from the Green Bank Telescope
(96 subbands of 64 channels, DM 495-525) takes 37.4 s (1.2× real time), with
2.7 GiB of device memory for the search and 4.4 GiB of host memory.

## What a run prints

Every run ends with the number of candidates and of the detections they come
from (peaks above the threshold, over all DM trials, widths and planes), the
candidate file and the strongest candidate.

`-v` logs the plan (input, search, device, estimated memory and gulp) and a
line for every gulp. After the search it prints a table of the time spent in
each stage: reading, RFI, the search (dedispersion and matched filtering),
clustering, and output (sub-band merging and writing). Percentages are of the
summed stage times, which can exceed the total wall time because frost reads
the next gulp during the search. A sub-band search also lists each plane with
its band and its detections. A multi-beam search logs the longest time a gulp
took on all beams; while that is below the gulp's own length, the search keeps
up with real time.

`-vv` is the same log with debug messages: memory by component, the samples
read and searched, detections dropped by the
[capacities](search.md#capacities), and the RFI counts, RFI timings and
candidates of every gulp.

## Provenance

`--provenance` writes `run.toml` in the output directory. It is written
when the run starts and updated when it ends, and records:

- `status` (`started`, `complete` or `failed`) and any error message;
- the command line (`argv`);
- `[build]`: frost's version and revision, the dmt and psrio revisions,
  compiler and build settings, as in `frost --version`;
- `[input]`: channel count, bits per sample, sampling time, frequencies and
  start time (MJD) of the input;
- `[config_effective]`: every setting after the command line and memory
  planning were applied, in [configuration file](configuration.md) format;
- `[memory_plan]` and `[memory]`: the estimate and the measured
  capacities;
- `[run]`: gulps, samples read and searched, candidates, dropped
  detections, threads and wall time.

Keep `run.toml` with the candidates: it is enough to repeat the search.

## Benchmark

```bash
frost --benchmark
```

runs a fixed synthetic observation (512 channels, 8-bit, 64 µs samples,
33 s, with one injected pulse at DM 100) through the whole pipeline and
prints its profile. The search settings are fixed, so results from
different machines and builds can be compared. `--device`, `--nthreads`,
`--device-id`, `-v` and the key `async_io` still apply.
