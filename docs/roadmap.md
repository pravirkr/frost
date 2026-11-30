# Roadmap

Open issues and planned work for frost. Settled choices are in
[`decisions.md`](decisions.md).

## Target use cases

Both run today on one RTX 6000 Ada (numbers in
[Memory and performance](user_guide/resources.md#measured-examples)).

- **CryoPAF L-band commensal real-time search.** One process searches 3
  beams with a 15-30 s buffer at sub-band depth 1, DM 0-5000 (`--beam-files`
  or `--beam-dada-keys`), at most 0.12 of real time with 30 s gulps. Open:
  PSRDADA multi-beam input is tested only with rings the tests fill, not
  with live writers; one process's gulp cycles are somewhat longer than
  three separate processes' (same rows, less device memory); no clean
  false-alarm rate yet (every beam holds a pulsar).
- **Offline Parkes UWL search.** One beam, 8-bit, 64 µs, DM 100-1100, at
  sub-band depth 4 (2.2x real time) or 5 (1.4x). Open: host clustering is
  60% of the depth-5 time; clustering planes in parallel would be the next
  speed-up if one is needed.

## Science and correctness

### Sub-band trials factor from pure noise

`--subband-levels` 1, 2 and 4 search 4, 11 and 57 planes at one `--detect-thresh`.
Run signal-free observations (the controlled blank controls first, then real
off-source data) at depths 0 to 4, and measure raw and final candidate
rates per plane and in total as a function of threshold. Use the result to
choose between a documented single threshold, per-depth thresholds that hold
the total false-alarm rate, or a trials-corrected significance column.

### Kill-mask follow-ups

- **Recovery across changing masks.** Measure injection recovery at an equal
  false-alarm rate when the RFI mask changes every gulp. dmt scores the first
  `S + W - 1` endpoints after a change with the OR-mask variance; a
  measurable loss there would be reported to dmt as a bug.
- **GPU validation** of the masked device path.
- **Per-call candidate capacity across FDMT paths.** `max_cands_per_dm`
  bounds each DM row per FDMTBoxcar call. The skewed-window path searches
  sub-band rows late, by their lag, and drains in an extra call, so a
  saturated row keeps a different set of detections than on the tree path.
  frost's post-processing gives the same rows for the same raw detections
  whatever the call split (pinned by a small-budget test), so the
  differences come only from saturated rows: the depth-4 UWL burst gives
  1013 rows on the tree path and 1021 at `--memory-mib 12288`, with the
  same top rows, all differences at most 9 sigma, and 90 of the 94 follow
  from DM rows with at least `max_cands_per_dm` raw detections on either
  path (the rest from equal-S/N peaks reported a few samples apart and
  S/N differences of 1e-4). Choosing an FDMT path by memory therefore
  changes faint candidates near RFI. dmt keeps the cap per call, so this
  stays a known limitation.
- **Sub-band searches on 8-10 GB GPUs.** With `--waterfall-nbits 8` a
  depth-4 Parkes UWL search (DM 100-1100, shortest gulp 140288) plans from
  5367 MiB (float32: 10308) and runs at 7168 MiB in 5.7 GiB of device
  memory, but at 0.7-0.9x real time below 10 GiB (1.4x with the whole
  GPU): FDMTBoxcar slows near its minimum, and host clustering takes 7 s
  of the 17 s file. Remaining: re-measure packed against float input (it
  was 25-40% slower at a full budget on CryoPAF data with the previous dmt
  pin), and the raw block could stream through the device in pieces
  (another 0.9 GiB on UWL).
- **Bright periodic sources** (known limitation; the defaults stay, see
  `decisions.md`). On CryoPAF data with S/N ~300 pulsars in every
  beam, 26-50% of the pulses are written at gulp 65536 (13-17% at 262144).
  Two causes, separated on one gulp of 66 pulses: `max_cands_per_dm` per
  engine call (the pulsar gives ~2000 detections per DM row per gulp; at 16
  only 42 pulses keep a detection near their DM) and friends-of-friends
  clustering, which with `cand_sep_dm` 200 chains successive pulses through
  their wings at other DMs into one row (8 of 66 written at cap 128;
  `--cand-sep-dm 10` writes 59 at depth 0, but at sub-band depth 1 it lowers
  recovery: 53 -> 26 of 66 on the same gulp). A larger cap multiplies
  clustering time (up to 461 s per 605 s). A
  burst in the same gulp can be crowded out the same way. The opt-in
  `--cluster-mode seeded --peak-mode across_widths` writes 1.3-1.7 times as
  many pulses (J1752: 696 instead of 410 of about 1019) and clusters 10-20
  times faster, with 3.6-7.5 times the rows. With the default (shortest)
  sub-band gulp the pending store overflows on these sources and the run
  stops with a message naming a longer gulp or seeded clustering.
- **Post-processing estimate for sub-band searches.** The estimate charges
  about 1.8 KB per `max_candidates` + `max_pending_candidates` slot, and a
  depth-4 search raises `max_candidates` to 2.94M on Parkes UWL: 10.4 GB
  estimated, against 2.3 GB peak host memory measured (527k raw rows in
  the busiest call, 69k pending). The pending limit follows the raised
  `max_candidates` and is the largest term; a separate default needs
  measurements on longer, RFI-heavy data, since overflow is an error.
- Pending candidates can grow for as long as an excursion stays open;
  `max_pending_candidates` still fails explicitly. Decide whether long
  excursions need a splitting policy. On the skewed-window path the
  candidate frontier trails the stream by the search latency (up to the
  band's dispersion delay, about a floor gulp), so frost holds about one
  more gulp of raw rows: 258k peak pending instead of 69k on the UWL
  burst, a few tens of MB.

### Calibration

- **Calibration policy.** None of the tested estimated policies (current
  window, lagged, interpolated) is a universal replacement. Next, test
  longer or adaptive history with gain-stability checks, reliable cold
  start, and parameter-estimation uncertainty, against real recordings and
  RFI, using several independent blank-control partitions. Keep defaults
  unchanged until that evidence exists.
- **Cold starts and changing gains.** Cold starts below 64 samples use the
  block's own mean/std and skip transforms. On a gain ramp, DM-80 pulses
  come out about 7% low in S/N. An untracked tail gain doubling gives noise
  sigma 1.976 and 33 blank-control candidates versus 1 with known gain.
  Validate bandpass interpolation on reliable windows and define a policy
  for unmeasured tails and cold starts before claiming uniform sensitivity.
- **Gulp-boundary S/N.** A pulse within about `boxcar_max / 2` of an emit
  edge gets gulp-dependent S/N and can leave weak extra rows. Cross-gulp
  candidate carry handles later-closing widths; the remaining work is in
  the per-gulp calibration windows.

### Correlated noise and candidate localisation

- Zero-DM/zdot marginal normalization does not restore the independent-noise
  model. Controlled AR(1) input gives width-16 noise sigma 2.547 and about
  1600 blank-control candidates across 16 runs. Mean-filled spectra have
  zero noise; neighbour and noise replacement have different correlation
  properties. Extend the study to measured receiver statistics, combined
  drift and correlation, unmeasured windows and real recordings before
  changing defaults.
- Some raw sub-band matches end with grouped coordinates outside the truth
  gate although their strongest S/N is retained. Strongest-member
  coordinates fix six of seven such cases; in the seventh (masked) case the
  strongest member itself lies outside the gate, and an RFI stress case has
  the reverse. Review grouping uncertainty and both sub-band dedup modes
  with these fixtures.
- **Default RFI on red-noise-heavy data.** With narrow/broad excision,
  clustering can absorb a real injected pulse into a nearby red-noise event;
  moments+IQRM recover it. Compare both at a matched false-alarm rate on
  more real data before revisiting the default.
- `.cand` has no absolute arrival-time column. Run provenance (`run.toml`)
  records the start time but is not a substitute.
- **Wide-width noise calibration.** dmt's S/N assumes white noise. On
  Parkes UWL with `--rfi-zero-dm poly` (degree 8) the boxcar S/N spread is
  1.06 at width 32 but 1.6–2.3 at widths 512–4096 (correlated noise finer
  in frequency than the polynomial), so wide-width candidates are less
  significant than their S/N says. Heimdall divides each width by its
  measured RMS; FDMTBoxcar does not expose its dedispersed data. frost
  could measure the spread per width itself, by dedispersing a few DMs of
  the cleaned waterfall it already holds, or from the per-width count of
  noise candidates, and then rescale or annotate wide-width S/N. Changing
  the reported S/N or adding a `.cand` column needs a decision first.

### Short-input summary and capacity

On `tests/cpp/data/benchmark_J0540_decimated.fil` (9765 samples) with
`--dm-max 1000`, `frost` prints `searched 0` yet writes 28 candidates, and
warns that FDMTBoxcar dropped 934973 candidates globally. Find out whether
the summary's searched count misses samples searched at end of input
(`drain()`), and why a file this short overflows the candidate capacity.

### DM grid and coherent DM calibration

DM trials default to dmt's S/N-loss grid at `--dm-max-snr-loss 0.1` and a
full candidate buffer keeps the brightest detections. The 0.1 is
provisional. On a Parkes UWL file (6656 channels, 64 µs, coherently
dedispersed to DM 413), `--coherent-dm auto` raised an FRB at DM 411 from
28.7 to 29.9σ, while the `--dm-tol` grid can lose up to half the S/N under
the coherent model. `--coherent-dm` stays a user choice (default 0).

- Calibrate `--dm-max-snr-loss` with injections over DM, width and band
  (S/N recovered against trials and run time), with and without a coherent
  DM, including DMs far from it.
- Pass static channel zaps to the grid as its `kill_mask`.
- In sub-band planes pruned by `--subband-max-snr-loss`, searched DM rows
  are not adjacent in `dm_idx`, so clustering's adjacent-trial rule and
  `cand_sep_dm` (counted in trials) behave differently there; check that
  clusters do not split (none did on the UWL burst).
- `cand_sep_dm` (200 trials) was chosen for the Levin grid; check it on the
  denser default grid.

### Validation before performance or sensitivity claims

Record executable revisions, full effective configuration, input hashes,
truth catalogues, hardware, compiler flags and raw results. Choose
acceptance bounds before running.

1. **Recovery at matched false-alarm rate.** Paired injected and
   signal-free recordings over a grid in DM, fluence, width, fractional
   bandwidth, spectral shape, scattering and intra-channel smearing.
   Include quantization, masked channels, drift and correlation, real RFI,
   both channel orders, different gulp alignments and end of input. Report
   binomial uncertainty and misses. Select thresholds on separate controls
   and account for sub-band trials.
2. **Significance and localisation.** Null distributions per
   DM/width/plane, false events per observing hour after full reduction,
   S/N relative to a known-noise reference, and time, DM, width and band
   errors for both coordinate sets.
3. **Throughput and bounded resources.** End-to-end sustained samples/s,
   latency distribution, peak host/device memory and behaviour under
   candidate storms, including reading, cleaning, transfers, clustering and
   output, with warm-up and repeated trials.
4. **Operational behaviour.** Long streams, short final gulps, malformed
   input, output failure, memory and pending-capacity exhaustion, and
   restarts. Validate the installed library consumer and CLI.

## GPU validation

`FROST_GPU=AUTO|CUDA|HIP|OFF` selects the toolchain. FDMTBoxcar and every
RFI strategy, on every input sample type, run on the device; candidate
processing and output stay on the host.

- Run the `[gpu][parity]` pipeline and normalization tests on CUDA hardware
  for the current FDMTBoxcar path, including warm tails, masks and `drain()`.
- Renew compute-sanitizer coverage on the current device path.
- Build and test CUDA (12.2 minimum) and HIP by hand on real hardware (CI
  stays CPU-only, see `decisions.md`); HIP has not been compiled yet.
- Share CPU/GPU behaviour fixtures so parity tests exercise the same
  contracts on both backends.
- Move toward a shared RFI execution core for host and device: the
  decisions are shared, but each strategy's per-sample work is still
  written twice (lib/cpu and lib/cuda).
- Re-measure GPU throughput on the fused engine.

## Performance

Measure before optimising; none of these is known to be the current
bottleneck on the fused engine.

- Host clustering of large red-noise candidate counts per gulp is a
  significant cost of GPU runs at `--subband-levels 2`. Device clustering
  or a DM-binned neighbour search would remove it.
- `SubbandDedupPlan` compares all pairs per gulp, and within-plane
  clustering is quadratic inside a dense time window (a broadband burst at
  every DM and width). Windowing on aligned time would bound both.
- GPU runs use pageable host copies and do not overlap the next gulp's
  FDMT/RFI with the current search. Non-default host RFI uploads a block
  per gulp.
- The bandpass stage (remedian seed plus clipped refinement) is about 70%
  of default cleaning time.
- xsimd is already a dependency but unused. Apply it to a CPU kernel only
  after that kernel is measured to be hot.

## Packaging

frost installs from source over the network: CPM fetches the pinned
dependencies, `environment.yml` provides the system ones, and a plain
`cmake --install` installs the CLI (`FROST_INSTALL_LIBRARY` adds a
self-contained library prefix). frost also works as a CPM subproject. The
user documentation is a Sphinx site for Read the Docs. Still to do:

- **Reproducible pins.** `URL_HASH` on every downloaded dependency archive;
  a more reliable source for PSRDADA than SourceForge git. dmt is pinned to
  the untagged `main` commit that carries `VERSION 0.9.0`, and psrio to a
  `main` commit after 0.6.0; re-pin both to their next release tags.
- **Read the Docs pull-request builds.** Enable them on the `frost` project,
  so documentation changes are checked without CI minutes.
- **GitHub social preview.** Upload `social-preview.png` from
  `uv run docs/logo-src/make_logo.py --exports` in the repository settings.
- **Untested install paths.** CI runs neither shared-library builds
  (`frostInstall.cmake` and `frostConfig.cmake.in` have shared-only paths)
  nor the `add_subdirectory`/CPM consumer path, and `environment.yml` is
  checked only by hand (on macOS). Cover them in the existing CI jobs where
  that costs few minutes; otherwise check by hand before a release.

## Future capabilities

### Multi-beam coincidencing

Match candidates across beams as a mode of the `frost` binary, reusing
`search::are_coincident`. This is a different problem from in-pipeline
sub-band association, which matches frequency planes of one beam; do not
fold the dispersion-delay shift into the cross-beam match. It needs a
network transport and a multi-beam candidate-buffering design. An offline
mode that merges several beams' `.cand` files and flags events seen in many
beams as RFI would cover most offline use. Multi-beam RFI rejection belongs
here too.

Several beams already run in one process (`--beam-files`,
`--beam-dada-keys`), each with its own search; candidates are not yet
matched across beams.

### Baseband search

psrio reads GUPPI RAW through `psrio::formats::guppi::RawReader`, but frost
does not yet channelise, dedisperse or search voltages. This needs design
work: coherent versus incoherent dedispersion, channelisation (PFB) and
detection, what RFI excision means for voltages, and whether the intensity
pipeline is reused after detection. Write a design before starting.

### Injection mode

Promote the test fixture `tests/cpp/support/fake_filterbank.hpp` into an
`--inject` mode: inject a grid of pulses (DM, width, fluence) into real
data and report completeness and S/N recovery. The current controlled study
is a regression fixture, not a user injection mode or a survey completeness
estimate.

### Candidate cutouts

For each merged candidate, write the dedispersed time series and a
dedispersed dynamic-spectrum cutout to HDF5 (via the existing HighFive
dependency), for machine-learning classifiers and human vetting. Cutouts
come before a richer candidate format.

### Richer candidate output

The first nine `.cand` columns follow the common single-pulse layout,
followed by frequency/channel extents, strongest-member S/N and extent, and
strongest-member coordinates. An optional extended format could add MJD, DM
range, width in seconds and a per-candidate RFI score.

### Further RFI methods

- Generalised spectral kurtosis on averaged spectra, once the accumulation
  and shape metadata are available and quantization and prior processing
  are accounted for. The existing temporal excess-kurtosis channel test is a
  different statistic.
- An interpolated bandpass instead of a per-window step.
- A switchable lagged calibration and/or per-channel streaming exponential
  baseline filter. First measure burst self-fitting versus gain-tracking
  lag, long-pulse attenuation and covariance with matched blank and
  injection controls.
- Per-sub-block channel masks instead of per-gulp masks.
- More of the RFI suite on the device: moments, IQRM, Kadane, dropout, noise
  fill, zero-DM, zdot and equalisation currently run on the host.

### Input and workflow

- A downsampling workflow.

## Longer term

- Floating-point per-channel variance weights and masks that change within
  a gulp (dmt extensions).
- A noise model that accounts for time/channel covariance introduced by
  RFI transforms, replacement and red noise.
