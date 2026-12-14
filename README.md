# Waterfall

Waterfall is a real-time 3D fluid, spray and cloud simulation.

## Supported development platform

The primary supported development host is Linux on an NVIDIA GPU. The
application uses X11 or Wayland through GLFW and OpenGL 3.3 Core.

## Build

Configure and build the Eigen CPU variant. CUDA is not required:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/waterfall
```

To request the CUDA variant:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DWATERFALL_BUILD_CUDA=ON
cmake --build build-cuda --target waterfall_cuda -j
```

The CUDA target requires `nvcc` and targets Pascal `sm_60` and `sm_61`. The CUDA
backend implements water, inlet and spray simulation, including spray-source
density and velocity accumulation. Cloud advection and pressure projection
remain for a later sprint.

### CUDA 12.9 container build

The pinned build image is `nvidia/cuda:12.9.1-devel-ubuntu24.04`. It requires
Podman (default) or Docker and network access for CMake dependency fetching:

Podman is the default container engine; Docker can be selected with
`CONTAINER_ENGINE=docker ./build-container.sh`.

```bash
./build-container.sh
```

Build output is isolated in `build-cuda-container/`; the container is
build-only. Copy or run the resulting `build-cuda-container/build/waterfall_cuda`
binary on the Linux host. CUDA runtime and OpenGL interop require host NVIDIA
drivers and a display; do not treat the container as the runtime environment.

On a host with a supported NVIDIA GPU and driver, run the headless water and
spray comparisons with:

```bash
./run-waterfall.sh ./build-cuda-container/build/waterfall_cuda_check
```

The script uses the CUDA 12 runtime copied into the isolated build output,
which is useful when the host driver is installed without the matching toolkit.

Dependencies fetched by CMake: Eigen/libigl, GLFW 3.4, GLAD and Dear ImGui
1.91.9b.

## Regression baseline

The fixed 300-step Eigen baseline is recorded in `docs/baseline.txt`. Reproduce
it with:

```bash
./build/waterfall_baseline 300
```