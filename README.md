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

The CUDA target requires `nvcc`, targets Pascal `sm_60` and `sm_61`, and is
currently a stub backend that reports unavailable until Sprint 4 implements it.

### CUDA 12.9 container build

The pinned build image is `nvidia/cuda:12.9.1-devel-ubuntu24.04`. It requires
Docker and network access for CMake dependency fetching:

Podman is the default container engine; Docker can be selected with
`CONTAINER_ENGINE=docker ./build-container.sh`.

```bash
./build-container.sh
```

Build output is isolated in `build-cuda-container/`; the container is
build-only. Copy or run the resulting `build-cuda-container/build/waterfall_cuda`
binary on the Linux host. CUDA runtime and OpenGL interop require host NVIDIA
drivers and a display; do not treat the container as the runtime environment.

Dependencies fetched by CMake: Eigen/libigl, GLFW 3.4, GLAD and Dear ImGui
1.91.9b.

## Regression baseline

The fixed 300-step Eigen baseline is recorded in `docs/baseline.txt`. Reproduce
it with:

```bash
./build/waterfall_baseline 300
```