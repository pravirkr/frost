# GPU runs

```{note}
The CUDA backend is tested on NVIDIA GPUs. The HIP backend has not been
compiled or tested on AMD hardware yet.
```

## Building with a GPU backend

One `frost` build supports the CPU and at most one GPU toolchain. With the
default `-DFROST_GPU=AUTO`, CMake uses CUDA when it finds `nvcc`, otherwise
HIP when it finds ROCm, otherwise neither. To require one:

::::{tab-set}
:::{tab-item} CUDA
:sync: cuda

Needs the CUDA Toolkit 12.2 or newer and CMake 3.25.2 or newer.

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

RFI excision, calibration and the search run on the GPU for every input type;
clustering and output run on the host. `--memory-mib` limits device memory;
[Memory and performance](resources.md) explains how frost plans it, checks
host memory, and what a small GPU can search.
