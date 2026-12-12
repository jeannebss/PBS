# Waterfall

A physically based simulation of a waterfall: a 3D SPH fluid sheet flows off a
cliff, breaks up into a spray of droplets, and entrains a dense spray cloud
simulated on a collocated MAC grid with the stable-fluids scheme. Everything —
SPH, injection, draining, the spray pipeline, and the cloud's advection,
projection and convection — runs as CUDA kernels; the CPU only sends ImGui
commands and reads a 16-byte scalar block per frame for the HUD.

## Requirements

- CMake ≥ 3.20
- A C++20 compiler
- CUDA Toolkit (the simulation backend). On Arch Linux the toolkit is
  installed under `/opt/cuda`; the CMake build picks that up automatically, or
  set `CUDAToolkit_ROOT` / `CUDA_PATH`.
- A Pascal-generation NVIDIA GPU (target: GTX 1070, `sm_61`). The build
  compiles for `sm_60` and `sm_61` by default (`CMAKE_CUDA_ARCHITECTURES`).
- OpenGL 3.3 core or newer (GLFW creates the context).
- Linux with X11 or Wayland. GLFW 3.4 builds both backends and picks at
  runtime (Wayland when `WAYLAND_DISPLAY` is set, X11 otherwise).

The C++ side is CUDA-free by design and compiles on macOS as well; without a
CUDA toolkit the build links a stub and the app exits with an error message
instead of a missing-symbol crash.

## Build

```sh
cmake -B build
cmake --build build -j
./build/waterfall
```

Network access is needed at configure time: GLFW 3.4, glm 1.0.1 and
imgui 1.92.6 are fetched with CMake's FetchContent. The OpenGL loader (glad)
is vendored in `ThirdParty/glad`.

## Dependencies

| Dependency | Role | Source |
|---|---|---|
| CUDA | simulation kernels | system toolkit |
| GLFW 3.4 | window/context/input | fetched |
| glad | pre-generated OpenGL 3.3 loader | `ThirdParty/glad` |
| glm 1.0.1 | math (render side) | fetched |
| imgui 1.92.6 | immediate-mode GUI | fetched |

## Architecture

- `src/sim/Types.h` — the sim↔render data model: structs of device pointers
  plus live device counts. No particle data is copied to the CPU.
- `src/sim/SimDevice.h` — CUDA-free PIMPL interface to the device-side
  simulation (`SimDevice.cu` holds the CUDA implementation,
  `SimDeviceStub.cpp` the no-CUDA fallback).
- `src/sim/cuda/` — the kernels:
  - `SPHKernels` — density, pressure (gas EOS), forces, integration
  - `InjectorKernels` — flow prefill and steady inflow
  - `CompactKernels` — bitonic sort + compaction of the particle sets
  - `SprayKernels` — droplet spawn/integration/expiration
  - `GridKernels` — MAC stable-fluids step: advect (with a solid-cell
    treatment for the cliff), project (a single-block in-kernel conjugate
    gradient pressure solve, shared-memory fast path for grids up to
    ~2200 cells), convect
  - `SceneSDF` — analytic cliff/rock collision, shared by all kernels
- `src/render/` — OpenGL 3.3 point/quad rendering and the ImGui panel,
  reading the device pointers directly through CUDA-OpenGL interop buffers.
