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
- A sub-band search (`--subband-levels` above 0) with the default gulp
  keeps 262144 when that fits within half the memory pool, and otherwise
  shortens toward `max(floor_gulp, 4 * baseline_length)` (shrinking further
  down to the dispersion-delay floor on tight pools) and logs the chosen
  size. Set `--nsamps-gulp` to fix a specific size.

The gulp is always kept longer than the largest dispersion delay plus the
widest filter. `-v` logs the estimate by component (input, RFI, FDMT and
search, post-processing, reserve).

`--memory-mib N` sets the budget in MiB instead of using what is available.
It applies to the backend that runs the search: host RAM on a CPU run,
device memory on a GPU run. The dedispersion engine gets that budget less
frost's own buffers in the same memory.

`-v` logs the smallest `--memory-mib` that plans at the gulp, with frost's
and FDMTBoxcar's shares, and the FDMT path FDMTBoxcar chose; a refused
limit names the smallest one too. A smaller budget makes the search
slower: FDMTBoxcar processes the gulp in smaller pieces (on Parkes UWL its
time doubles at twice the minimum and grows tenfold at the minimum), and on
the skewed-window path it
reports candidates later (its search latency, up to the band's dispersion
delay).

`--waterfall-nbits 8` passes the cleaned waterfall to the search as 8-bit
codes (8 per noise sigma) instead of float32. On a GPU this removes
frost's largest buffer: each block is cleaned straight into codes, a chunk
at a time. With `--rfi-zero-dm subtract` or `zdot`, or `--rfi-equalize`, and
on a CPU run, the float waterfall is kept beside the codes, so memory grows
rather than shrinks. S/N changes by about 0.04 sigma per detection, so rows near the
threshold can differ. When memory is not the limit, the dedispersion
search itself is slower on 8-bit codes (1% on Parkes UWL, 17-31% on
CryoPAF data); near float32's smallest budget 8-bit is faster. See [Running on a GPU](gpu.md) for measured budgets.

A GPU run is also checked against the host memory available to the job
(including a batch-system cgroup limit, as under HTCondor or Slurm): raw
input, RFI summaries, plan tables and candidate post-processing stay in
host memory. With the default gulp, frost shortens the gulp until both fit.
A gulp set with `--nsamps-gulp` is kept, with a warning when its host
estimate is over the job's memory. `-v` logs both estimates.

## Speed

- On the CPU (`--device cpu`), `--nthreads N` sets the OpenMP thread count
  (default 1) and overrides `OMP_NUM_THREADS`. On `cuda` and `hip`, host
  threading is fixed to 1 so GPU cluster jobs need only one CPU core.
- `--async-io` (on by default) reads the next gulp while the current one is
  searched. Turn it off with `--no-async-io` to save one gulp of input
  memory.
- A higher `--dm-max-snr-loss`, lower `--dm-max`, lower `--boxcar-max` or fewer
  sub-band levels all reduce work.
- A build tuned for the local CPU (the default) is faster than a portable
  one; see [Installation](../getting_started/installation.md).

## Measured examples

Both on one NVIDIA RTX 6000 Ada (48 GB), with the gulp cycle times frost
prints and `--profile`.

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
At depth 5, host clustering takes 39 s of the 67 s on 1 core.

## Profiles

`--profile` prints, at the end of the run, a table of the time spent in
each stage (read, RFI and its passes, FDMT and matched filtering,
clustering, sub-band merging, writing) with each stage's speed relative to
real time. Below it come the samples read and searched, the number of DM
trials, threads and candidates, memory capacities and any dropped
detections. For a sub-band search a table follows with each searched
plane's band and its detections, rows passed on, and detections dropped by
the per-DM and global capacities. `-vv` logs stage timings for every gulp.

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
`--device-id`, `--no-async-io` and `-v` still apply.
