# GPU runs

```{note}
The CUDA backend is validated on NVIDIA hardware (CPU/GPU parity tests
and Compute Sanitizer `memcheck`/`racecheck`). The HIP backend has not
been compiled or tested on AMD hardware yet.
```

## Building with a GPU backend

One `frost` build supports the CPU and at most one GPU toolchain. With the
default `-DFROST_GPU=AUTO`, CMake uses CUDA when it finds `nvcc`, otherwise
HIP when it finds ROCm, otherwise neither. To require one:

::::{tab-set}
:::{tab-item} CUDA
:sync: cuda

Needs the CUDA Toolkit 12.2 or newer.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFROST_BUILD_TESTING=OFF -DFROST_GPU=CUDA
cmake --build build -j
cmake --install build --prefix ~/.local
```

`FROST_CUDA_ARCHITECTURES` (default `native`, the GPU in this machine)
selects the GPU architectures to compile for, such as `80;90`.
:::
:::{tab-item} HIP (AMD ROCm)
:sync: hip

Needs ROCm 6.2 or newer.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFROST_BUILD_TESTING=OFF -DFROST_GPU=HIP
cmake --build build -j
cmake --install build --prefix ~/.local
```

`FROST_HIP_ARCHITECTURES` (default `gfx90a;gfx942`) selects the GPU
architectures to compile for.
:::
::::

With `CUDA` or `HIP`, configuring fails if no GPU is visible. To build on a
machine without one, add `-DFROST_GPU_CHECK_DEVICE=OFF`.

`frost --version` shows the toolchain in its `build:` line.

## Running on a GPU

```bash
frost --file obs.fil --dm-max 1000 --device cuda --device-id 0
```

`--device` is `cpu` (default), `cuda` or `hip`; `--device-id` picks the GPU.
On `cuda` and `hip`, host OpenMP threading is fixed to 1 thread regardless of
`OMP_NUM_THREADS`, so a GPU job needs only one CPU core; passing `--nthreads`
above 1 logs a warning and uses 1.

On a GPU, each block read from the input is copied to the device once,
and RFI excision (every strategy, on any input sample type, float32
included), normalization and the search all run there; the data never
come back to the host. Only small summaries of each block (per-sample and
per-channel statistics) are copied back, for the masking decisions, which
use the same code as a CPU run. Clustering and output run on the host.

`--memory-mib` limits device memory on a GPU run, not host memory; host
memory is still checked against what the job may use (see
[Memory and performance](resources.md)).

### Device memory and speed

The table gives measured device memory (peak, as `nvidia-smi` reports it)
and speed on an NVIDIA RTX 6000 Ada for a depth-4 sub-band search
of a 17 s Parkes UWL file (704–4032 MHz in 6656 channels, 64 µs samples,
DM 100–1100, `--rfi-zero-dm poly --rfi-moments --rfi-iqrm
--rfi-broad-boxcar-max 64 --boxcar-max 128 --subband-levels 4`). Speed is
frost's own wall time relative to the data's duration, without startup.

| Waterfall | `--memory-mib` | Device memory | Real time |
|---|---|---|---|
| float32 | default | 17.7 GiB | 1.8× |
| float32 | 10752 | 9.3 GiB | 0.6× |
| 8-bit | default | 15.6 GiB | 1.8× |
| 8-bit | 10240 | 8.9 GiB | 1.1× |
| 8-bit | 8192 | 6.8 GiB | 0.9× |
| 8-bit | 7168 | 5.7 GiB | 0.8× |
| 8-bit | 5367 (minimum) | 4.8 GiB | 0.4× |

Float32 needs at least 10308 MiB here, 8-bit 5367 MiB (`-v` logs the
minimum for any input). With less memory FDMTBoxcar works in smaller
pieces: its share of the time was 2 times longer at 10240 MiB with 8-bit
(about twice that minimum) than with the whole GPU, 10 times longer at the
8-bit minimum, and 6 times longer for float32 at 10752 MiB, just above its
minimum.
