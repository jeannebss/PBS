# Waterfall

Waterfall is a fluid, spray and cloud simulation with separate Eigen/CPU and
CUDA backends. Both executables share one OpenGL renderer that shows the
simulation in a navigable 3D scene, and both backends collide against the same
shared scene geometry (`src/sim/SceneGeometry.h`).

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

The CUDA target requires `nvcc` and targets Pascal `sm_60` and `sm_61`. It
implements inlet and water simulation, spray, and the coupled cloud advection
and pressure projection.

### CUDA 12.9 container build

The pinned build image is `nvidia/cuda:12.9.1-devel-ubuntu24.04`. It requires
Podman (default) or Docker and network access for CMake dependency fetching:

Podman is the default container engine; Docker can be selected with
`CONTAINER_ENGINE=docker ./build-container.sh`.

```bash
./build-container.sh
```

Build output is isolated in `build-cuda-container/`; the container is
build-only. Run the resulting binary on the Linux host, where CUDA runtime and
OpenGL interop require host NVIDIA drivers and a display:

```bash
./run-waterfall.sh ./build-cuda-container/build/waterfall_cuda
```

The CPU application is `./build/waterfall`. Both applications require a
working X11 or Wayland session and an OpenGL 3.3 driver.

## Rendering

The renderer, used unchanged by both executables, visualizes occupied
cloud-grid cells as soft-edged,
translucent point sprites. Cells are sorted back-to-front and depth-tested
against the opaque terrain, water and spray. This is a cell-based cloud
visualization, not volumetric ray marching. Water and spray are drawn as
continuous, translucent screen-space surfaces reconstructed from the particles;
the "Water surface" checkbox switches both back to point sprites.

To record a video, tick "Record video" and untick it to stop. Every drawn
frame, without the panel, becomes one frame of a 30 fps H.264 file named
`waterfall_<date>_<time>.mp4` in the working directory. This needs `ffmpeg` on
the `PATH`. The panel shows the playback speed, 30 x substeps x timestep: with
a timestep of 0.002, 17 substeps per frame play at about real time. Resizing
the window ends the recording.

On a host with a supported NVIDIA GPU and driver, run the headless scene
collision, simulation, cloud and device-view checks with:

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

Check the backend-neutral scene bounds, generated mesh, normals and collision
queries without opening a window:

```bash
./build/waterfall_scene_check
```

Sprint 8 measurements on the development host (Intel Core i7-6700 and
GeForce GTX 1070, 8 GiB):

- The 300-step Eigen baseline took 9.486 seconds and peaked at 14,508 KiB of
  host resident memory.
- The complete CUDA checker, including its 50-step coupling scenario, took
  1.857 seconds, peaked at 151,312 KiB of host resident memory, and used up to
  102 MiB of GPU memory for the checker process.

These are different workloads and are not a CPU/GPU speed comparison. The CUDA
memory figure is the validated checker workload, not a measured capacity
limit for the full interactive simulation. Live rendering and CUDA/OpenGL
fallback performance have not yet been measured.
