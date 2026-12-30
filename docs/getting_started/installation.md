# Installation

frost builds from source. Configuring needs network access, because CMake
fetches frost's pinned dependencies (dmt, psrio, fmt, spdlog and a few
others) the first time. Releases are `vX.Y.Z` tags on
[GitHub](https://github.com/pravirkr/frost/releases).

## Requirements

- A C++20 compiler: GCC 11 or newer, or Clang 17 or newer.
- CMake 3.21 or newer (3.25.2 or newer for CUDA), and git.
- OpenMP, HDF5 and single-precision FFTW (`libfftw3f`).
- Optional, for GPU runs: CUDA 12.2 or newer, or ROCm/HIP 6.2 or newer. See
  [GPU runs](../user_guide/gpu.md).

Install the system packages first:

::::{tab-set}
:::{tab-item} Ubuntu / Debian
:sync: linux

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git pkg-config libhdf5-dev libfftw3-dev
```

Ubuntu 22.04, Debian 12 and newer ship GCC 11 or later.
:::
:::{tab-item} macOS (Homebrew)
:sync: macos

Apple's Clang has no OpenMP, so build with Homebrew's LLVM:

```bash
brew install llvm libomp cmake ninja pkg-config hdf5 fftw
export CC="$(brew --prefix llvm)/bin/clang" CXX="$(brew --prefix llvm)/bin/clang++"
```
:::
:::{tab-item} conda (no root)
:sync: conda

For clusters and other machines without root access, or with a system
compiler older than GCC 11, `environment.yml` in the repository provides the
compilers, CMake, HDF5, FFTW and OpenMP from conda-forge. In a clone of the
repository:

```bash
conda env create -f environment.yml   # or mamba / micromamba
conda activate frost
```

Then build as below, and install into the environment with
`--prefix "$CONDA_PREFIX"`.
:::
::::

## Build and install

```bash
git clone https://github.com/pravirkr/frost.git
cd frost
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFROST_BUILD_TESTING=OFF
cmake --build build -j
cmake --install build --prefix ~/.local
```

This installs one file, `~/.local/bin/frost` (on Linux also `libpsrdada`
beside it in `~/.local/lib`). Choose any prefix you like; make sure its
`bin/` is on your `PATH`.

Check the install:

```bash
frost --version
```

```text
frost 0.4.0
revision: 0e3e488036e72a673a9f1f62b7485e409a7111d0
dmt: 2e11c944caaf247915e0d1c4c585812589356d30
psrio: f1c6fbb3057024889fe94e1cd44fa0404ad78bb2
compiler: Clang 23.1.7
build: Release, GPU off, arch native
```

Include this output in bug reports.

## Build options

Pass these to the first `cmake` command as `-DNAME=VALUE`.

| Option | Default | Effect |
|---|---|---|
| `FROST_GPU` | `AUTO` | GPU toolchain: `AUTO` (CUDA, then HIP, else none), `CUDA`, `HIP` or `OFF`. |
| `FROST_ENABLE_NATIVE_ARCH` | `ON` | Tune Release builds for this machine's CPU (`-march=native`). |
| `FROST_CPU_ARCH` | empty | An explicit `-march` target instead, such as `x86-64-v3`. |
| `FROST_WITH_PSRDADA` | `ON` on Linux | Live PSRDADA ring-buffer input. |
| `FROST_BUILD_TESTING` | `ON` | Build the test suite (run it with `ctest --test-dir build`). |

```{important}
A Release build tuned with `-march=native` may crash with an illegal
instruction on an older or different CPU. To build one `frost` for several
machines, configure with `-DFROST_ENABLE_NATIVE_ARCH=OFF` or set
`FROST_CPU_ARCH` to the oldest CPU you need.
```

To run the test suite before installing, leave `FROST_BUILD_TESTING` on and
run `ctest --test-dir build -j 8`. Run it on a Release build: in Debug the
tests are very slow.

## Python tools

`frost-plot`, `frost-view` and `frost-fetch` plot, sort and classify the
[cutouts](../user_guide/cutouts.md#plots) of a search. They are a separate
Python package (Python 3.10 or newer) that does not need frost, so it also
installs on a laptop that only looks at the files. In a clone of the
repository:

```bash
pip install ./python
```

`pip install "./python[dm]"` adds pygedm, for the Milky Way's DM in the plots.
In a conda environment that has numpy, h5py, matplotlib and scipy already, add
`--no-deps` to leave them as they are.

## Updating

```bash
git pull
cmake --build build -j
cmake --install build --prefix ~/.local
```

CMake fetches new dependency pins on its own when `git pull` changes them.

## The C++ library

The default install is the CLI only. A few users embed frost in their own
C++ program; see [Using libfrost](../reference/library.md) for that.
