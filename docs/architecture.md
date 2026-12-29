# Architecture

This is the authoritative description of how the frost repository is
organised and the rules every change must follow. A change that needs to
break a rule updates this file in the same change.

## Layout

frost is one C++20 library (`frost::frost`) and one command-line
application (`applications/frost.cpp`, target `frost_app`, installed as
`frost`). FDMT, matched filtering and peak finding belong to
[dmt](https://github.com/pravirkr/dmt); input readers belong to
[psrio](https://github.com/pravirkr/psrio).

```text
include/frost/<domain>/*.hpp    installed public API, identical on CPU/CUDA/HIP
lib/
  internal/                     all private C++ headers
  common/                       finiteness, version, configuration parsing and validation
  output/                       candidate writer, cutouts, provenance
  pipeline/                     orchestration, DM/FDMT plans, input, memory, profile, benchmark
  search/                       clustering, merging, sub-band dedup
  prepare/                      shared RFI configuration, kill-file and host decisions
  cpu/*.cpp                     CPU implementations (RFI, bandpass, cutouts)
  cuda/*_cuda.cu, *.cuh         CUDA/HIP implementations and toolkit helpers
applications/
  frost.cpp                     the single CLI
  report.cpp, report.hpp        its log and end-of-run summary
cmake/
  CPM.cmake                     vendored CPM 0.43.1, byte-identical to upstream
  frostBuildInfo.cmake          build metadata header generation
  frostCompilerOptions.cmake    host compiler policy and coverage
  frostGPU.cmake                GPU toolchain selection and options
  frostDependencies.cmake       pinned dependencies
  frostInstall.cmake            installation and package exports
  FindPSRDADA.cmake, *.in       PSRDADA lookup; build-info and package templates
scripts/
  check_architecture.sh         mechanical boundary checks
  ci_static_analysis.sh         pre-commit, architecture and clang-tidy runner
  ci_lint_job.sh                parallel ci-tidy build and static analysis
tests/
  cpp/api/                      public API and CLI tests
  cpp/internal/                 white-box tests and device kernels
  cpp/support/                  shared fixtures
  consumer/                     external public-target smoke project
docs/
  architecture.md, decisions.md developer documents, not published
  rfi.md, roadmap.md
  conf.py, requirements.txt     Sphinx site for Read the Docs (.readthedocs.yaml)
  index.md, getting_started/,   user documentation of the frost CLI
  user_guide/, reference/
  logo-src/make_logo.py         logo generator; writes _static/logo/
python/                         frost-tools: plots, viewer and FETCH for cutout files
environment.yml                 conda environment with the system dependencies
CHANGELOG.md                    release notes (Keep a Changelog)
CITATION.cff                    software citation
```

## Boundaries

- Public headers are included as `<frost/...>`. They never include private
  headers, CUDA, HIP or Thrust, and never change declarations through
  backend macros.
- Private headers live in `lib/internal/` (with device-only `.cuh` headers in
  `lib/cuda/`) and are included by quoted repository-root paths
  (`"lib/internal/rfi_kernels.hpp"`, `"lib/cuda/gpu_utils.cuh"`). CPU and GPU
  code share representations through `lib/internal/` without including each
  other's backend headers.
- The private include root is a `PRIVATE` requirement of the library.
  White-box tests get it through `frost::internal`, which is never installed
  or exported. Downstream users link `frost::frost` only.
- API tests never include `lib/...` headers or use backend macros.
- `scripts/check_architecture.sh` (also run by pre-commit and the
  `architecture` CTest case) enforces these rules. The test build compiles
  every public header standalone against the public link interface
  (`frost_public_headers`).

## Code

**Public API** (`include/frost/`): C++20, `std::span` on the host and
`dmt::DeviceSpan` for device memory, and `frost::DataType` instead of ad-hoc
bit depths. Errors are exceptions (`std::runtime_error`,
`std::invalid_argument`). Public classes carry a short comment on intent.

**Inner kernels** (`lib/cpu/`, `lib/cuda/`, `lib/internal/`):
as low-level as the hot path needs (raw pointers, `__restrict__`, OpenMP,
lookup tables). Do not hand-optimise code that is not hot.

- Parallelism is OpenMP on the CPU and kernels in `lib/cuda/*.cu` for the
  one selected GPU toolchain. No `std::execution`, TBB or other runtimes.
- Device code is additive behind the private `FROST_ENABLE_GPU` macro and
  never replaces the CPU path.
- Every pipeline component is a plan: a class constructed once (allocation,
  validation, planning) and driven by `execute()` per gulp or call.
- A class with a `std::unique_ptr<Impl>` declares, and defines out of line,
  its destructor and move operations. Copy is disabled unless needed.
- `Pipeline` constructs `dmt::algorithms::FDMTBoxcar` directly, and
  `BasebandPipeline` constructs `dmt::algorithms::CohFDMTBoxcar` directly. No
  dedispersion wrapper or engine hierarchy.
- CPU-only plans are implemented directly in `lib/cpu/`, without a
  forwarding facade.
- New user-facing capability is a CLI11 option on `frost`, never a new
  executable, and is documented in the user docs (see Documentation). A
  search of a different kind of input with its own options is a CLI11
  subcommand, as `frost baseband` is: its options never reach the intensity
  search. No
  Python bindings or Python dependency; building, testing and running
  frost never need Python. The documentation build and the logo generator
  (`docs/logo-src/make_logo.py`) are the only exceptions. `python/` is a
  separate package that only reads cutout files (see "Python tools").
- A new stage has its public header in `include/frost/<domain>/`, backend-
  neutral code in `lib/<domain>/`, and `lib/cpu/<name>_cpu.cpp` /
  `lib/cuda/<name>_cuda.cu` when needed.

**Large components.** An `Impl` that grows past about 1000 lines is split
into a few files grouped by adjacent stages, sharing one private header that
declares the whole `Impl`. Templates called across translation units have
explicit instantiations in their defining file and `extern template` in the
header. CUDA relocatable device code is not used: each `.cu` file keeps its
kernels together with the `Impl` methods that launch them, and `__device__`
helpers shared across files are `inline` in a `.cuh`.

**Naming** (`.clang-tidy` `readability-identifier-naming`): types
`CamelCase`; functions, variables, members and namespaces `lower_case`;
private/protected members `m_`; constants `kCamelCase`; macros
`UPPER_CASE`. Include order: own header, standard library, third-party,
`<frost/...>`, private `"lib/..."`, local test helpers.

## Numerics

Release builds use `-O3 -ffast-math` and, by default, `-march=native`.

- Finiteness is checked on integer bit patterns (`frost::is_finite`), never
  with `std::isfinite`. Sample bytes and configuration values are validated
  at ingress, before any floating-point load; NaN/Inf is rejected, never
  repaired. Only finite, calibrated data reaches dmt.
- Expressions that must be exactly zero for equal inputs use
  contraction-safe forms (`(a - b) * (a + b)`, not `a*a - b*b`).
- Integer sizes and counts never go through `std::pow` or `std::log`.
- Variances are centred and accumulated in double.
- Integer tolerances and geometry saturate or are validated before use.
- Arguments are validated before any plan state or output changes.
- Exact-float test assertions only target values exact by construction.
  Run Release tests: these bugs often hide in Debug.

## Data contract with dmt

- frost passes float32 shaped `(1, nchans, nsamps)`, time contiguous per
  channel, frequency ascending. Descending input is reversed during
  normalisation, and masks are reversed with it.
- Active channels have zero mean and unit noise; masked channels are zero;
  dmt's `noise_sigma` is one.
- With `--waterfall-nbits 8` the same waterfall goes as packed 8-bit codes
  (`lib/internal/rfi_shared.hpp`, one quantiser for host and device):
  `input_mean` 128, `noise_sigma` in code units, masked channels and
  padding at 128. `engine::boxcar_config` sets these for the engine and the
  planner alike. On a device, `DeviceRfi::codes_to_fdmt` cleans the block
  straight into codes, one time chunk at a time with a halo of the
  time-fill radius (`codes_chunk`), so no whole float waterfall exists;
  zero-DM subtract and zdot need whole-window output moments and
  clean the float block first. Codes are those of the float path, cell for
  cell (device test).
- Each gulp's channel mask goes to `FDMTBoxcar::execute(waterfall,
  kill_mask)`. Static zaps are the constructor mask; a gulp whose mask
  equals it passes an empty span.
- Result views are consumed before the next engine call.
- Baseband (`frost baseband`): frost passes CohFDMTBoxcar raw voltages in
  recorded order (`FTPRI`, one group per stitched band, `descending` when the
  channel width is negative), each subband from its own read offset. dmt
  normalises the channels. Candidates of DM rows a coarse trial does not own
  are dropped before post-processing.

## Memory

- `memory_limit_mib` / `--memory-mib` limits only the selected backend's
  pool (host RAM on CPU, device memory on CUDA/HIP); zero means automatic.
  A GPU run is also checked against available host memory (cgroup aware),
  which the limit does not change: it may shorten a default gulp, but never
  refuses a run, and an explicit gulp over it only warns. Units are MiB
  (2^20 bytes).
- dmt's `max_memory_bytes` is the pool (limit, or available memory) less
  10% headroom and frost's own buffers in that pool at the planned gulp
  (`engine_memory_budget`). dmt chooses its path inside it; `drain()` at
  end of input allocates nothing beyond it.
- `minimum_memory()` (`FDMTBoxcar::estimate_minimum_memory()` plus frost's
  own buffers and headroom) gives the smallest `--memory-mib` that plans at
  a gulp; a refused budget names it, and `-vv` logs it with the planned
  FDMT path, chunk and search latency.
- FDMTBoxcar's share is `FDMTBoxcar::estimate_memory()` with the plan,
  configuration, constructor mask and budget the engine will get, so it is
  exact and allocates nothing. Planning never constructs an engine. frost's
  own device buffers are exact; host estimates are worst cases (full
  candidate buffers, cluster and dedup scratch).
- The budget is checked before constructing `FDMTBoxcar` or allocating large
  workspaces.
- An explicit gulp that does not fit fails; the default gulp may shrink but
  stays longer than the maximum delay plus the widest boxcar.
- All candidate storage is bounded. Exceeding pending capacity throws;
  exceeding `max_candidates` in a gulp warns once. Trimming each DM trial to
  its `max_cands_per_dm` brightest detections is normal near a bright source:
  it is counted in the profile and `run.toml` and logged at `-vv`.
- Estimates are reported separately from measured capacities (`-vv`).

## Configuration and provenance

- TOML parsing is strict. `PipelineConfig::validate()` runs from both the
  CLI and the `Pipeline` constructor.
- Every configuration field round-trips through `to_toml_string` /
  `from_toml_string`; a new field updates the all-fields round-trip fixture.
- Provenance (`--provenance`, `run.toml`) is opt-in, owned by the CLI, and
  records effective settings after overrides and gulp adjustment.

## Dependencies

Pinned in [`cmake/frostDependencies.cmake`](../cmake/frostDependencies.cmake).
No new third-party dependency without discussion first.

- System: OpenMP, HDF5, single-precision FFTW.
- CPM-pinned: dmt, psrio, PSRDADA (Linux, `FROST_WITH_PSRDADA`), fmt,
  spdlog, HighFive, toml++, CLI11, Catch2. Local checkouts are opt-in
  only (`-DCPM_dmt_SOURCE=/path/to/dmt`).
- Installs fetch dependencies over the network (`decisions.md`).
  `environment.yml` lists the system dependencies; CI does not test it.
- `cmake/CPM.cmake` is the unmodified CPM release, never downloaded at
  configure time; dmt and psrio reuse it through `CPM_PATH`, which their
  bootstraps check against the same SHA-256. Update it by replacing the file
  with a newer release; never edit it.
- `cmake --install` installs the `frost` CLI only (plus the shared
  `libpsrdada` it links on Linux). `FROST_INSTALL_LIBRARY` adds libfrost,
  the public headers and the CMake package; a shared build
  (`BUILD_SHARED_LIBS`) always does, since the CLI links it. With the
  library, `FROST_INSTALL_BUNDLED_DEPS` (default on) also runs the install
  scripts of the fetched packages the installed config needs: dmt, psrio,
  fmt and PSRDADA. A dependency newly exposed through public headers or
  `frostConfig.cmake` joins that list in `frostDependencies.cmake`. CI
  checks both installs: the CLI alone, and the library with the consumer
  project.
- frost behaves as a subproject: tests (`FROST_BUILD_TESTING`) and install
  rules (`FROST_INSTALL`) default to `PROJECT_IS_TOP_LEVEL`, and the build
  type and CPM settings it chooses never override a parent's cache.
- Optional: CUDA ≥ 12.2 or ROCm/HIP ≥ 6.2.
- Logging is spdlog; formatting is `fmt::format`.

## Build and test

[`CMakePresets.json`](../CMakePresets.json) is the source of truth for
configure flags; machine-specific settings go in an ignored
`CMakeUserPresets.json`. Sources are globbed with `CONFIGURE_DEPENDS`, so
reconfigure after adding or removing files. Never commit build output.

```bash
cmake --preset cpu && cmake --build --preset cpu && ctest --preset cpu
```

- Every change keeps `-DFROST_GPU=OFF` building and all CPU tests passing.
- Every new component gets Catch2 tests: `tests/cpp/api/` for the public
  contract, `tests/cpp/internal/` for private helpers. CTest names start
  with `api:` or `internal:`; GPU and parity tests are tagged `[gpu]` /
  `[parity]`.
- Tests assert intended behaviour with independent oracles, not whatever
  the implementation produces. When a synthetic fixture does not trigger
  the expected behaviour, suspect the fixture first.
- CTest runs tests in parallel with `OMP_NUM_THREADS=1`, so they never
  oversubscribe the cores; a test of threaded behaviour sets its own count.
- The `[calibration]` studies run one seed on a reduced grid by default,
  enough for every assertion on the full pipeline. Run them in full with
  more than one seed (`FROST_CALIBRATION_RECOVERY_SEEDS`,
  `FROST_CALIBRATION_STRESS_SEEDS`), or with `FROST_CALIBRATION_OUTPUT` set
  to a directory to write their CSV tables. Studies of anything frost does
  not ship are not kept in `tests/`.
- Format changed files only: `pre-commit run clang-format --files <files>`
  (clang-format 23.1.1). clang-tidy 23 runs from the `ci-tidy` preset
  (`scripts/ci_static_analysis.sh`); every suppression names a check and
  gives a reason.

## Python tools

`python/` holds `frost-tools`, a pure-Python package with its own version,
installed on its own (`pip install ./python`). CMake and CTest do not know of
it.

- It works on frost's files and never calls frost or its library. A change to
  the cutout files (`lib/output/cutout_hdf5.cpp`) updates
  `python/src/frost_tools/schema.py` and the files its tests write
  (`python/tests/conftest.py`).
- Only `schema.py` knows how files are laid out. `analytics.py` computes every
  curve, for `frost-plot` and `frost-view` alike.
- It needs numpy, h5py, matplotlib and scipy, nothing else. pygedm is optional.
  tensorflow and FETCH are imported only by `frost-fetch predict`.
- `frost-view` is the standard library's HTTP server and one HTML file
  without a build step, and listens on the loopback address only.
- Test it with `pytest python/tests`. CI runs those marked `core`, on the oldest
  supported Python and only when `python/` changes
  (`.github/workflows/python.yml`).

## Documentation

- The published site (Sphinx with MyST Markdown, built by Read the Docs
  from `.readthedocs.yaml`) documents the `frost` CLI: installation, usage,
  every option and the `.cand` format. It has no API reference; the public
  headers document the library, and `docs/reference/library.md` covers
  linking it.
- The developer documents in `docs/` (this file, `decisions.md`,
  `roadmap.md`, `rfi.md`) are excluded from the site in `docs/conf.py`.
  Site pages link to them by GitHub URL.
- A new or changed option updates `docs/reference/cli.md` and the user
  guide page it belongs to. The `api:` CTest case `[cli][docs]` fails when
  `frost --help` and `docs/reference/cli.md` disagree.
- The site builds without warnings:
  `sphinx-build -W -b html docs docs/_build/html` with the packages pinned
  in `docs/requirements.txt`. Read the Docs builds it, so it costs no CI
  minutes.
- The logo, tagline lockup and favicon in `docs/_static/logo/` are generated
  by `uv run docs/logo-src/make_logo.py` from pinned, hash-checked fonts.
  Change the script, not the SVGs.
- `README.md` is a landing page: what frost is, a quickstart, a short
  install and links into the site. Details belong in the site.

## Changes

- Work on a branch and open a pull request against `main`.
- Update [`decisions.md`](decisions.md) when a frozen choice changes and
  [`roadmap.md`](roadmap.md) when planned work or limitations change.

## Versions and releases

- `project(VERSION)` in `CMakeLists.txt` is the only version. The build
  info, `frost::build_info()`, `frost --version`, the shared library's
  `VERSION`/`SOVERSION` and `frostConfigVersion.cmake` all follow it.
- Before 1.0 any minor release may break the API and ABI: the soname is
  `MAJOR.MINOR` and `find_package(frost X.Y)` accepts only `X.Y.*`. From 1.0
  both follow the major version.
- The installed config requires at least the pinned dmt and psrio versions
  (`FROST_DMT_VERSION`, `FROST_PSRIO_VERSION`).
- A release bumps `project(VERSION)` (and `version` in `CITATION.cff`) on
  `main` and moves `CHANGELOG.md`'s Unreleased entries under the new
  version, then tags that commit `vX.Y.Z` and publishes it as a GitHub
  release. There are no separate
  tarballs or binaries (see [`decisions.md`](decisions.md)).
