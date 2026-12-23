# Waterfall Architecture

This document describes how Waterfall is organized: the folder structure, the
backend interface, the data boundaries between components, and the lifetime and
memory-safety rules that every consumer must follow. It also covers the
runtime flow, the build, and known differences between the CPU and CUDA
backends. It is a guide for changing the project. It does **not** claim that
the two backends are numerically identical.

> **Paths.** Source paths in this document use the **target folder layout**
> from [section 2](#2-folder-structure), in which each backend lives in its
> own folder. [Section 2.3](#23-current-to-target-mapping) maps every moved file
> to its current location. Files under `app/`, `render/` and `gpu_context/` do
> not move.

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [Folder structure](#2-folder-structure)
3. [The backend interface](#3-the-backend-interface)
4. [Data boundaries](#4-data-boundaries)
5. [Lifetime](#5-lifetime)
6. [Memory safety](#6-memory-safety)
7. [Runtime data flow](#7-runtime-data-flow)
8. [Component reference](#8-component-reference)
9. [Backend builds and runtime behavior](#9-backend-builds-and-runtime-behavior)
10. [Design rationale](#10-design-rationale)
11. [Known differences and risks](#11-known-differences-and-risks)
12. [Extension guidelines](#12-extension-guidelines)
13. [Glossary](#13-glossary)

---

## 1. Project at a glance

Sprint 1 replaces the previous embedded viewer with a direct GLFW/OpenGL 3.3
application. The window and ImGui controls own the frame loop, while the
Eigen-backed simulation packs particle positions into `xyz` float arrays
before upload. Both executables render the shared finite scene mesh through
one renderer, with a perspective orbit camera, water and spray sphere
impostors, and density-based transparent cloud cells. Both backends collide
against the same shared scene geometry (`sim/SceneGeometry.h`).

## Sprint 2 implementation audit

- SPH neighbor search: the Eigen backend rebuilds a 3D spatial hash each step
  and examines the nine neighboring cells in 3D (three in 2D).
- Cloud discretization: the Eigen backend uses a staggered MAC grid for face
  velocities and cell-centered pressure/density arrays.
- Pressure solve: the Eigen backend uses Eigen's sparse conjugate-gradient solver
  with 200 iterations and relative residual tolerance `1e-5`.

Baseline tolerance after 300 steps: each centroid component differs by at most
`2e-6`, maximum speed by at most `2e-6`, and cloud density total by at most
`2e-4`. Views remain borrowed and invalidated by `step` and `reset`.

Waterfall is a real-time 3D fluid and spray visualization. The simulation has
four coupled pieces:

1. A **water particle system** using smoothed particle hydrodynamics (SPH).
2. A continuous **inlet** that replenishes particles at the top of the cliff.
3. **Spray droplets** spawned from newly isolated water particles.
4. A **3D grid** representing the spray cloud and its air velocity.

The application is split into a frontend, a renderer, a small graphics/compute
context layer, and a replaceable simulation backend:

```text
main
 └─ App
     ├─ GLFW/ImGui ────────── window lifecycle, input and application controls
     ├─ Renderer ──────────── camera, terrain, particles and cloud
     │   └─ GpuContext/GL buffers
     └─ Simulation ────────── shared parameters and scene
         └─ SimulationBackend (interface)
             ├─ CpuBackend ── Eigen + C++ (always available)
             └─ SimDevice ─── CUDA implementation (optional build)
```

The CPU and CUDA programs are **separate executables**. Each links exactly one
implementation of `createSimulationBackend`. The rest of the app talks only to
the `Simulation` facade and the `SimulationView` data contract.

---

## 2. Folder structure

### 2.1 Target layout

Each backend owns one folder. The shared interface and shared data types sit
at the top of `sim/` and know nothing about any backend.

```text
src/
├─ main.cpp
├─ app/
│   ├─ App.h
│   └─ App.cpp
├─ render/
│   ├─ RenderParams.h
│   ├─ Renderer.h / Renderer.cpp
│   ├─ WaterSurface.h / WaterSurface.cpp   screen-space water and spray surfaces
│   └─ ShaderProgram.h / ShaderProgram.cpp shader compile/link helper
├─ gpu_context/
│   ├─ GpuContext.h / GpuContext.cpp
│   └─ CudaGLBuffer.h / CudaGLBuffer.cpp
└─ sim/
    ├─ SimulationBackend.h        interface + factory declaration
    ├─ Types.h                    SimulationView, FloatArrayView, MemorySpace
    ├─ Params.h                   shared parameters, constants, CFL estimate
    ├─ Scene.h                    host scene facade: bounds, queries, render mesh
    ├─ SceneGeometry.h            scene dimensions, SDF and collision queries (host + device)
    ├─ HostDevice.h               host/device annotation macros
    ├─ Simulation.h / Simulation.cpp   facade: owns Params + Scene + backend
    └─ backends/
        ├─ eigen/                 CPU backend, Eigen + C++, no CUDA
        │   ├─ CpuBackend.cpp
        │   └─ CpuBackendFactory.cpp
        └─ cuda/                  CUDA backend, no Eigen
            ├─ SimDevice.h        CUDA-free PIMPL class implementing the interface
            ├─ SimDevice.cu       device memory, stage dispatch, device views
            ├─ CudaBackendFactory.cpp
            └─ kernels/
                ├─ InjectorKernels.*
                ├─ SPHKernels.*
                ├─ CompactKernels.*
                ├─ SprayKernels.*
                ├─ GridKernels.*
                └─ CudaCommon.cuh
```

The current application keeps GLFW and ImGui lifecycle in `App::run()`; a
separate `Window` abstraction is not implemented. `App::run()` also records
video: while "Record video" is ticked, it reads each drawn frame back with
`glReadPixels`, before the panel is drawn, and pipes it to an `ffmpeg`
process that writes a 30 fps MP4. The requirement behind the
layout is **one folder per backend, and nothing outside a backend folder
depends on what is inside it.** The class names `CpuBackend` and `SimDevice`
can stay as they are; the executable is still called `waterfall_cpu`.

### 2.2 Dependency rules

```mermaid
flowchart TD
    main --> App
    App --> GLFW["GLFW / ImGui lifecycle"]
    App --> Renderer
    App --> Simulation
    App --> GpuContext
    Renderer --> Types["sim/Types.h"]
    Simulation --> Iface["sim/SimulationBackend.h"]
    Iface --> Types
    Iface --> Params["sim/Params.h, Scene.h"]
    Eigen["sim/backends/eigen"] -.implements.-> Iface
    Cuda["sim/backends/cuda"] -.implements.-> Iface
    Factory["linked factory (one per executable)"] --> Eigen
    Factory --> Cuda
```

| Folder | May include | Must not include |
| --- | --- | --- |
| `app/`, `render/` | `sim/Simulation.h`, `sim/Types.h`, `sim/Params.h`, `sim/Scene.h`, `gpu_context/` | `sim/backends/**`, CUDA headers, Eigen |
| `sim/` (top level) | Standard library only, plus `HostDevice.h` annotations | `sim/backends/**`, CUDA runtime headers, Eigen, OpenGL |
| `sim/backends/eigen/` | `sim/` top level, Eigen | CUDA, OpenGL, `render/`, `app/`, `sim/backends/cuda/` |
| `sim/backends/cuda/` | `sim/` top level, CUDA | Eigen, OpenGL, `render/`, `app/`, `sim/backends/eigen/` |
| `gpu_context/` | CUDA and OpenGL, CUDA only under `WATERFALL_HAS_CUDA` | `sim/backends/**` |

Inside the CUDA folder, only `.cu` files and `kernels/` include CUDA headers.
`SimDevice.h` stays CUDA-free so the factory file and anything including it
compile without `nvcc`.

### 2.3 Current-to-target mapping

| Current path | Target path |
| --- | --- |
| `src/sim/CpuBackend.cpp` | `src/sim/backends/eigen/CpuBackend.cpp` |
| `src/sim/CpuBackendFactory.cpp` | `src/sim/backends/eigen/CpuBackendFactory.cpp` |
| `src/sim/SimDevice.h` | `src/sim/backends/cuda/SimDevice.h` |
| `src/sim/SimDevice.cu` | `src/sim/backends/cuda/SimDevice.cu` |
| `src/sim/CudaBackendFactory.cpp` | `src/sim/backends/cuda/CudaBackendFactory.cpp` |
| `src/sim/cuda/*` | `src/sim/backends/cuda/kernels/*` |
| `src/sim/SimulationBackend.h`, `Types.h`, `Params.h`, `Scene.h`, `SceneGeometry.h`, `HostDevice.h`, `Simulation.*` | unchanged |

When the move happens, `CMakeLists.txt` needs one library per backend folder.
Only the executables link a factory.

---

## 3. The backend interface

The interface is defined in `sim/SimulationBackend.h`. It is the only way the
rest of the application reaches a simulation.

### 3.1 Operations

| Operation | Contract |
| --- | --- |
| `available()` | Reports whether the backend can run. Safe to call at any time. CPU: grid configuration is valid. CUDA: runtime, device and stream setup succeeded. The frontend shows a backend-unavailable error instead of running with empty data. |
| `reset(...)` | Rebuilds all backend state from the given parameters and scene: particle arrays, grid storage, solid masks and (CPU) the sparse matrix. **Invalidates every outstanding view.** |
| `step(...)` | Advances the simulation by one capped timestep following the [step order](#simulation-step-order). **Invalidates every outstanding view.** |
| `view()` | Returns a `SimulationView` of the current state. Never allocates a copy for the caller. Valid until the next `reset` or `step`. |

`Simulation` owns the shared `Params` and `Scene` and forwards these calls. It
adds no simulation logic.

### 3.2 Factory

```text
std::unique_ptr<SimulationBackend> createSimulationBackend(...);
```

The factory is declared next to the interface and **defined once per
executable**: `CpuBackendFactory.cpp` is linked into `waterfall_cpu`, and
`CudaBackendFactory.cpp` into `waterfall_cuda`. There is no runtime backend
switch and no `#ifdef` in `app/` or `render/`.

### 3.3 Data types

| Type | Role |
| --- | --- |
| `Params` | Plain data: physical constants, SPH kernel coefficients, timestep, capacities, CFL estimate. Usable from host and device code. |
| `Scene` | Backend-neutral bounds, analytic collision queries and finite render-mesh generation. |
| `SimulationView` | Borrowed, read-only description of positions, velocities, cloud density, counts and grid dimensions. |
| `FloatArrayView` | One contiguous float array: pointer, **length in floats**, and `MemorySpace`. |
| `MemorySpace` | `Host` or `ComputeDevice`. |

> The signatures above are described in terms of their contract. Treat
> `sim/SimulationBackend.h` and `sim/Types.h` as authoritative for exact
> parameter lists, and update this section whenever they change.

### 3.4 Scene geometry

The shared scene uses world axes `x` for horizontal flow, `y` for height and
`z` for depth. `Scene::bounds()` returns the finite render domain
`[0,4] x [0,3] x [0,1.6]`. `Scene::renderMesh()` returns an owned triangle mesh:
world-space `positions`, per-vertex `normals`, and 32-bit triangle `indices`.
The mesh contains the default basin/cliff terrain and the elliptical rock
obstacle; callers own the returned vectors. The renderer uploads this mesh
and its normals and draws it with indexed triangles and depth testing.

The application's initial camera (both executables) targets
`(2, kCliffTopY / 2, 0.8)` with yaw
`0.8` radians, pitch `0.4` radians and distance `8`. Its 45-degree perspective
projection updates with framebuffer aspect ratio. Left-drag orbits,
right-drag pans and the wheel zooms (distance clamped to `[2.2, 30]`). World
axes are `x` red, `y` green and `z` blue; terrain uses ambient-plus-directional
diffuse lighting.

The collision query uses the same finite terrain profile and rock shape,
extruded only across the scene's z bounds. It returns no terrain or rock
collision outside the finite x/y/z geometry bounds; the simulation's existing
box-boundary handling remains responsible for particle confinement. The swept
query stops a segment at its first solid crossing and keeps the rest of the
motion along the surface there (collide and slide). A segment that starts
inside a solid reports its end point instead, because the rock's distance is
not exact and a particle projected out of the rock can stay just inside it.
Stopping a particle at the crossing, which for a particle resting on a surface
is its start, would hold it in place while its velocity grows, and the CFL
limit would then shrink the time step for the whole scene. The scene's side
faces coincide with the box walls, and points exactly on them count as
outside, so water clamped onto a wall can still sink into the terrain there.

**One scene definition for both backends.** `sim/SceneGeometry.h` is the single
definition of the scene dimensions, the signed-distance function (terrain
profile polygon and rock ellipse, both extruded across the scene depth), the
finite-difference normal/projection query (`insideSolid`) and the swept
segment query (`segmentIntersectsSolid`). Its functions are templates over the
scalar type, annotated with `WATERFALL_HD` from `sim/HostDevice.h`, and use
only plain scalars and arrays. `Scene` (`sim/Scene.cpp`) instantiates them with
`double` and also builds its render mesh from the same constants; the CUDA
backend instantiates them with `float` in device code through thin `float3`
wrappers. There is no backend-specific copy of the scene. The inlet height
`Params::flowPos.y` is derived from `kCliffTopY`, so changing the cliff height
moves the water source with it. The CUDA backend
also exposes `queryDeviceSceneCollisions` for the comparison tool only.

### 3.5 What an implementation must guarantee

1. `view()` reflects the last completed `step` or `reset`. If work is
   asynchronous (CUDA), the backend is responsible for ordering so that the
   consumer never reads a half-updated array.
2. Particle positions and velocities are packed `xyz`, three floats per
   particle.
3. Counts are in particles. Array sizes are in floats.
4. No view field refers to memory the backend might free or reallocate before
   the next `step` or `reset`.
5. No backend issues OpenGL calls.

---

## 4. Data boundaries

What may cross each boundary, and what must stay behind it:

| Boundary | Crosses | Stays behind |
| --- | --- | --- |
| `App` → `Simulation` | `Params`, `Scene`, reset/step/view commands, playback state | Any backend type or choice |
| `Simulation` → backend | `Params`, `Scene`, commands | Window, renderer and GL state |
| Backend → renderer | `SimulationView` (borrowed): positions, cloud density, counts, grid dimensions, `MemorySpace` | `cudaStream_t`, device allocations as CUDA types, Eigen types, SPH intermediates, ping-pong buffers, neighbor structures, solver state |
| Renderer → OpenGL | Uploaded copies in GL buffers | Pointers into backend memory |
| CUDA device memory → GL buffer | Registered CUDA/OpenGL interop copy; on failure the renderer requests a host view | `CudaGLBuffer` checks map, copy and unmap results |

Rules that follow from this:

- **Backend-private data never appears in `Types.h`.** If the renderer needs
  something new, add it to `SimulationView` with its memory space and lifetime
  stated.
- **Shared plain data stays plain.** `Params`, `Scene` and the small vector type
  must remain usable from host and device code, so they contain no Eigen types
  and no CUDA runtime types.
- **Eigen `Vector3f` is an internal calculation type**, never an ABI, never a
  serialized layout, never a view field.
- **The renderer never learns which backend it is talking to.** It branches on
  `MemorySpace`, not on backend identity.

---

## 5. Lifetime

### 5.1 View lifetime

A `SimulationView` and every `FloatArrayView` inside it is **borrowed**.

| Event | Effect on a view |
| --- | --- |
| `view()` returns | Valid |
| Consumer finishes the frame's reads | Still valid until the next event below |
| `step()` called | **Invalid** |
| `reset()` called | **Invalid** |
| Backend destroyed | **Invalid** |

Consequences:

- Never store a view in a member, a cache or a deferred task.
- Never read a view after calling `step` or `reset`, even if the pointer
  appears to still work. Reallocation, ping-pong swaps and compaction can all
  change what it points to.
- Re-fetch with `view()` after every step. The renderer consumes its view
  synchronously within the frame.

### 5.2 Object ownership and construction order

```text
App
 ├─ Simulation     (App member; owns the backend)
 └─ run()
     ├─ GLFW window (creates and owns the current GL context)
     ├─ GpuContext  (initialized after the GL context exists)
     └─ Renderer    (initialized after GpuContext; owns GL resources)
```

- `main` only constructs `App` and calls `App::run()`.
- `App::run()` creates the GLFW context before initializing `GpuContext` and
  the renderer's interop buffers.
- `Simulation` owns its backend exclusively. Nothing else holds a backend
  pointer.
- The renderer owns all OpenGL objects, including buffers registered for
  CUDA/OpenGL interop. Registered resources must be released while the GL
  context is still valid.

### 5.3 Backend state lifetime

- CPU state lives in standard vectors and Eigen objects owned by `CpuBackend`.
- CUDA state lives in device allocations owned by `SimDevice`, including the
  particle and grid arrays and the ping-pong buffers.
- Both are rebuilt by `reset`. Anything derived from grid topology (grid
  storage, solid masks, the CPU sparse matrix) is only valid for the topology it
  was built with.

---

## 6. Memory safety

| Hazard | Rule |
| --- | --- |
| **Wrong memory space** | Check `MemorySpace` before dereferencing. A `ComputeDevice` pointer is never host memory. Host code must not read it directly. |
| **Dangling view** | See [view lifetime](#51-view-lifetime). A view does not survive `step`, `reset` or backend destruction. |
| **Unit confusion** | `FloatArrayView` length is in **floats**. Particle `count` is in **particles**. Use the length for byte transfers (`length * sizeof(float)`), and the count for draw calls. Three floats per particle for positions and velocities. |
| **Out-of-range reads** | Read no more than the length the view reports. Do not infer size from capacity (`maxParticles`). |
| **Concurrent mutation** | A view must not be read while the backend is stepping. The renderer reads between steps, never during one. |
| **Interop failure mistaken for success** | `CudaGLBuffer` reports registration, mapping and copy failures. The renderer requests a host view and retries; a failed direct transfer is never reported as success. |
| **Stale topology** | If grid dimensions or cell size ever become editable, changing them must go through `reset`, which rebuilds grid storage, solid masks and the sparse matrix. |
| **Invalid parameter combinations** | Grid dimensions, cell size, capacities and SPH spacing have validity and memory implications. Not every combination has been validated. |

Every new consumer of a view (renderer feature, diagnostic) must:

1. check `MemorySpace`,
2. use lengths and counts in the right units,
3. finish before the next `step` or `reset`, and
4. keep no pointer afterward.

---

## 7. Runtime data flow

### Startup

1. `main` constructs `App` and calls `App::run()`.
2. `App::run()` creates the GLFW window, makes its OpenGL context current,
   loads GLAD and initializes ImGui.
3. `App` constructs the simulation backend from the linked factory and resets
   it with default parameters; `GpuContext` attempts CUDA/OpenGL device matching
   for the CUDA executable.
4. `Renderer` creates its OpenGL objects and registers particle buffers for
   CUDA interop when device matching succeeds.

### Per frame

```mermaid
sequenceDiagram
    participant A as App
    participant R as Renderer
    participant S as Simulation
    participant B as SimulationBackend

    A->>A: poll input, update size, begin ImGui frame
    A->>A: expose simulation controls
    loop 0..N substeps (pause / step / substep controls)
        A->>S: step
        S->>B: step (invalidates views)
    end
    A->>S: view
    S->>B: view (borrowed)
    A->>R: upload views and draw scene
    A->>A: render ImGui and swap buffers
```

1. `App::run()` polls GLFW input, updates framebuffer dimensions and starts the
   ImGui frame.
2. `App` exposes simulation controls and calls `Simulation::step` zero or more
   times based on pause, step and substep controls.
3. `SimulationBackend::step` updates backend state.
4. `Simulation::view` returns non-owning host or device arrays.
5. `Renderer` uploads host arrays with OpenGL or synchronously maps and copies
   device arrays into registered GL buffers. Both executables draw opaque
   terrain, water and spray before back-to-front transparent cloud cells. All
   views are consumed before another step or reset.
6. `App::run()` renders ImGui and swaps the GLFW buffers.

**Upload paths**

| Backend | Path |
| --- | --- |
| CPU | Host arrays uploaded with `glBufferSubData` |
| CUDA, interop available | Water and spray position arrays copied into registered CUDA/OpenGL buffers |
| CUDA, interop unavailable | Backend returns host-staged particle and cloud arrays (slower) |

Cloud density is still staged to the host so the renderer can select occupied
cells. If registration, mapping or a device-to-GL copy fails, the renderer
reports the error and retries the frame using a host-staged view. Particle
views are synchronous and borrowed only until the next step or reset.

### Simulation step order

The CPU backend follows the complete coupling order:

1. Calculate a capped timestep from the configured timestep and CFL estimate.
2. Add water particles at the inlet and maintain inlet velocity.
3. Compute SPH densities and pressure, classify particles, and flag newly
   isolated particles for spray.
4. Compute SPH forces and integrate water with scene and box collisions.
5. Remove excess basin particles if the configured water capacity is exceeded.
6. Spawn spray once per droplet: an isolated particle past the cliff edge
   spawns one spray particle and is marked until it rejoins the water. Then
   advance, collide and expire spray particles.
7. Deposit spray into the cloud, advance cloud density and air velocity, and
   enforce and project boundaries.

The CUDA backend performs the complete inlet, water, spray and cloud step.
Water and spray particles, SPH cell heads and neighbor links remain in device
allocations. Spray is generated once per droplet, like on the CPU, integrated
against the previous MAC velocity with drag and buoyancy, collided against the scene,
expired and compacted. Spray counts and velocity sums are accumulated into
device cloud cells. The cloud solver applies sources, buoyancy, boundary
conditions, semi-Lagrangian velocity advection, pressure projection and density
advection/fade. Pressure is warm-started between steps and solved with
matrix-free Jacobi-preconditioned conjugate gradient, capped at 200 iterations
with relative residual tolerance `1e-5`. The CG scalars (dot products, step
sizes, status) stay in device memory: dot products are reduced
deterministically (per-block partial sums written by the kernels that produce
the vectors, then a fixed-order final sum), and the host reads the solver state
only every 8 iterations, so a solve may run up to 7 iterations past the first
iteration that meets the tolerance. When water exceeds `maxParticles`, the
lowest basin particles are selected on the device with a stable radix sort by
height (ties in index order, as on the CPU) before compaction. CUDA particle position and velocity
views can remain device-resident for rendering; cloud density is host-staged
for occupied-cell selection. If CUDA/OpenGL interop is unavailable, the
backend provides host-staged particle views as a checked fallback. The
timestep is capped using the maximum-speed reduction. The CPU backend uses
standard vectors with Eigen intermediates.

---

## 8. Component reference

### Application

- `src/main.cpp` constructs `App` and calls `App::run()`.
- `src/app/App.h` declares the application facade and run entry point.
- `src/app/App.cpp` owns GLFW/ImGui initialization, the application frame loop,
  simulation controls and cleanup.

### Window and rendering

- `App::run()` owns GLFW state, input polling, framebuffer sizing and ImGui
  lifecycle.
- `src/render/RenderParams.h` reserves shared rendering/playback settings.
- `src/render/Renderer.*` creates the terrain, compiles OpenGL shaders, draws
  particles and cloud voxels and owns the camera and rendering resources.
- `src/render/WaterSurface.*` draws the water and the spray as screen-space
  surfaces; `src/render/ShaderProgram.*` compiles and links the shader
  programs of both.

`App::run()` keeps application controls and frame orchestration in
`src/app/App.cpp`; GLFW/OpenGL drawing and camera handling live in
`src/render/Renderer.cpp`. The renderer has no backend-specific branches; the
CPU and CUDA executables compile the same rendering code and differ only in the
memory space of the views they receive. It uses `Scene::renderMesh()` for the
3D terrain and rock geometry. Water and spray are each drawn by a
`WaterSurface` instance as a screen-space surface, in four passes over the
particle position buffer:

1. Each particle is drawn as a sphere into an offscreen `R32F` texture holding
   the linear view depth of the nearest sphere (depth-tested among the
   spheres). Water spheres have radius `0.8 * Params::spacing`, spray spheres
   2 cm.
2. The same spheres add their chord lengths into an `R16F` thickness texture.
3. Two iterations of a separable narrow-range blur (after Truong and Yuksel,
   2018) smooth the depth: neighbours more than two sphere radii behind the
   pixel, or empty, are clamped to that range and neighbours more than two
   radii in front are skipped. The blur radius is three sphere radii in world
   units, at most 48 pixels.
4. A full-screen pass rebuilds positions and normals from the smoothed depth
   and shades them with diffuse and specular light, Schlick Fresnel
   reflection of a fixed sky colour and Beer-Lambert absorption over the
   thickness. It writes premultiplied colour into the caller's framebuffer and
   is depth-tested against the opaque scene, but does not write depth.

The two surfaces differ only in sphere radius, colour and absorption: 4 per
metre for the blue water and 40 for the paler spray, whose small droplets
scatter more light. Neither writes depth, so the spray is drawn after the
water, and its shading pass reads the water's smoothed depth and thickness
textures: where the spray lies behind the water's front, it is dimmed by the
water's Beer-Lambert absorption over the smaller of the depth difference and
the water's thickness. Spray inside the basin water fades out, while spray in
front of the water is unchanged. The water's Fresnel reflection is not
applied to the spray behind it. The "Water surface" checkbox switches both
back to depth-tested, circular point sprites with sphere-style diffuse shading
(blue water, cyan spray), which are also the fallback if the surfaces' shaders
or framebuffers are unavailable. The sprites' world-space diameters are
projected to pixels using the current camera depth and framebuffer height,
with a 2-to-20-pixel clamp. At 1280x720 on the RTX 4050 laptop development
host a whole frame with both surfaces draws in about 0.5 ms in the overview
and 1.7-2.8 ms in close-ups, of which the spray takes 0.2-1.35 ms, against
0.03-0.06 ms with point sprites (measured offscreen, GPU work included).
Occupied cloud cells
are packed with Beer-Lambert opacity `1 - exp(-cloudExtinction * density *
gridH)`, scaled by `Params::cloudOpacity` (both display only, adjustable with
the "Cloud extinction" and "Cloud opacity" sliders, ignored by both
backends), sorted back-to-front by camera depth
and drawn as soft-edged point sprites sized to the grid spacing. They blend
over opaque terrain, water and spray while depth testing remains enabled and
depth writes are disabled for the cloud pass. Because the water and spray
surfaces do not write depth, cloud cells behind them are drawn over them as a
veil instead of being cut out. This cell-sprite view is not a
continuous volumetric reconstruction. Before upload or draw, water and spray
view lengths are checked against three floats per reported particle, and draw
counts are bounded by OpenGL's `GLsizei` limit. The renderer consumes only the
backend-neutral `SimulationView`: water and spray positions are uploaded from
host memory or, in the CUDA executable, copied device-to-GL through interop;
cloud density is always a host array because occupied cells are selected and
depth-sorted on the host.

### Graphics/compute boundary

- `src/gpu_context/GpuContext.*` is a CUDA-type-free interface. Its `.cpp` holds
  CUDA initialization guarded by `WATERFALL_HAS_CUDA`.
- `src/gpu_context/CudaGLBuffer.*` allocates OpenGL buffers and supports host
  uploads or CUDA/OpenGL interop.

> **Naming note:** `CudaGLBuffer` reflects its original purpose. It is also the
> ordinary host-to-OpenGL upload path used by the CPU executable.

### Simulation core (`src/sim/`)

- `SimulationBackend.h`, `Types.h`: the interface and data contract
  ([section 3](#3-the-backend-interface)).
- `Params.h`: shared parameters, physical constants, kernel coefficients and
  the CFL timestep estimate.
- `Scene.h`: host scene facade (bounds, collision queries, render mesh).
- `SceneGeometry.h`: the single host/device definition of the scene dimensions,
  signed-distance function and collision queries used by both backends.
- `HostDevice.h`: host/device annotation macros used by shared parameter and
  scene helpers.
- `Simulation.*`: facade that owns `Params`, `Scene` and the backend.

### CPU backend (`src/sim/backends/eigen/`)

- `CpuBackend.cpp` implements the backend in ordinary C++, using Eigen for
  vector operations and the sparse cloud pressure solve.
- `CpuBackendFactory.cpp` supplies the factory linked into `waterfall_cpu`.

Positions and velocities are stored as packed `xyz` float arrays so the
renderer can upload them directly.

**SPH neighbor search.** An ephemeral spatial hash is rebuilt from current
water positions every step. For typical scenes this turns density and force
neighbor work from all-pairs into local cell lookups.

**CPU stage order.** Injection, inlet hold, density/pressure classification,
acceleration, integration/collision, basin-capacity draining, spray
integration/expiration, then cloud update.

**Cloud.** Staggered MAC face velocities and cell-centered density/pressure
with an Eigen sparse conjugate-gradient solve. This is a separate CPU
implementation, not an emulation of the CUDA kernels.

**Cloud model (both backends).** Density is normalised to `[0, 1]`: each step
raises a cell holding `n` spray droplets to at least `min(1, beta * n)`
(`beta = 0.5`, so 2 droplets saturate a cell). Every face velocity is then
damped by `exp(-dt * cloudDamping)` before buoyancy adds
`dt * cloudBuoyancy * density` to vertical faces (`cloudBuoyancy` is the
acceleration in m/s^2 at density 1). Density fades by `exp(-dt / cloudLifetime)`
after advection. The grid is open on its sides and top, so cloud can leave.
Without the cap and the damping (the earlier `beta = 500`, undamped model),
buoyancy reached roughly twice gravity, the air accelerated to 10-50 m/s and
the whole upper grid stayed saturated. With `cloudBuoyancy = 4`,
`cloudDamping = 2` and `cloudLifetime = 3`, a 60 s headless CUDA run kept the
visible plume mostly below about 5 m, with band-mean updrafts under 0.5 m/s.
That run used `beta = 0.1` and predates spawning spray once per droplet and the
higher inlet flow.

### CUDA backend (`src/sim/backends/cuda/`)

- `CudaBackend.h` is a CUDA-free PIMPL class implementing the interface.
- `CudaBackend.cu` owns CUDA memory, dispatches inlet/SPH/collision stages,
  reduces maximum speed, advances and compacts spray, runs the MAC cloud
  advection and pressure projection, and stages renderer views.
- `CudaBackendFactory.cpp` supplies the factory linked into `waterfall_cuda`.
- `tools/cuda_water_check.cpp` is built as `waterfall_cuda_check` and checks
  CPU/CUDA scene collision agreement, finite values, particle counts, speed
  limits and CPU/CUDA water and spray agreement.

The scene collision comparison evaluates the device query and the CPU `Scene`
on 484,000 points of a 0.04-spaced sweep over `[-0.2,4.2] x [-0.2,3.3] x
[-0.2,1.8]` (terrain, rock, finite depth faces and the region outside the scene)
and on 200,000 fixed-seed swept segments up to 0.5 long. Signed distances must
agree within `1e-4`; collision outcomes must agree wherever the CPU clearance
from a surface is at least `1e-3`; and for agreeing contacts, projected points
must agree within `2e-3` and normals to a dot product of at least `0.99`.
Measured: 123,256 contacts, 0 grazing disagreements, maximum signed-distance
difference `5.7e-7`, maximum contact-point difference `2.6e-4`, minimum normal
alignment `1.0` (rounded).

The deterministic water comparison uses maximum absolute position tolerance
`5e-3` and maximum absolute velocity tolerance `5e-2`. The check runner requires
a host CUDA device; it is compiled in the build container and run on the host.
The spray checks require equal CPU/CUDA particle counts and compare maximum
absolute spray position error against `5e-3`. On the 40x40x16 grid, one-step
and 50-step checks compare cloud density totals and per-cell values against
5% tolerances, and cell-centered cloud velocity against a 10% tolerance with a
`1e-3` absolute floor. At one step, maximum cell-density and cell-centered
velocity errors are `1.9e-9` and `7.5e-9`. After 50 steps, density totals
differ by `55.04` out of `612132`, maximum cell-density error is `22.7`, and
maximum cell-centered velocity error is `0.00149`; these are within the stated
tolerances. The 50-step spray-position error is `2.86e-6`. The checks also cover
the spray cap, expiration compaction, scene collision and rejection of a
negative spray lifetime. These are CPU-reference comparisons, not a visual or
large-grid performance validation.

| Kernel file (`kernels/`) | Responsibility |
| --- | --- |
| `InjectorKernels` | Creates prefill particles and adds inlet planes |
| `SPHKernels` | Density, pressure, acceleration, integration, maximum speed |
| `CompactKernels` | Removes basin particles and expires spray without leaving holes in the active arrays |
| `SprayKernels` | Creates and integrates droplets |
| `GridKernels` | Splats droplets into the cloud; advances velocity and density; enforces boundaries; projects velocity |
| `CudaCommon.cuh` | Grid state, interpolation, indexing and utilities for grid kernels |

Water, spray and cloud simulation arrays stay on the device while simulating;
the current renderer view is copied synchronously to host arrays. CUDA stores
cloud velocity on staggered faces and pressure/density at cell centers. The
cloud source stores per-cell spray count and velocity sums, which are applied
before the grid solver advances the cloud and projects the air velocity.

### Build support and assets

| Path | Purpose |
| --- | --- |
| `CMakeLists.txt` | Common CPU/CUDA application libraries plus backend-specific libraries and executables |
| `cmake/glfw.cmake` | Fetches GLFW 3.4 |
| `ThirdParty/glad/` | Generated OpenGL loader |
| `build-container.sh` | Invokes CMake inside the CUDA 12.9 development container on Linux |
| `run-waterfall.sh` | Sets up the local CUDA runtime library path where needed and runs a binary |
| `docs/paper.pdf` | Source reference |

---

## 9. Backend builds and runtime behavior

### Targets at a glance

| Target | Built when | Needs CUDA | Needs NVIDIA GPU |
| --- | --- | --- | --- |
| `waterfall_cpu` | Always | No | No |
| `waterfall_cuda` | `WATERFALL_BUILD_CUDA=ON` with a CUDA 12.x toolkit and `nvcc` | Yes | Yes |

### CPU executable

`waterfall_cpu` does not link the CUDA runtime and does not require `nvcc` or
an NVIDIA GPU. It still needs the normal windowing/OpenGL dependencies.

Eigen 3.4 is fetched during CMake configuration. Default particle and grid
sizes are retained, so CPU performance is expected to be well below CUDA. For
CPU experiments, reduce grid dimensions and particle capacity.

### CUDA executable

If CMake finds both the CUDA toolkit and `nvcc`, it also configures
`waterfall_cuda` and the CUDA kernel library. The default
architectures are `sm_60` and `sm_61`. A toolkit that cannot generate them is
rejected instead of silently producing a binary that cannot run on the intended
Pascal GPU.

The CUDA backend implements the full inlet, water, spray and cloud simulation.
`waterfall_cuda_check` validates deterministic CPU/CUDA scenarios, including
50-step spray/cloud coupling and device render-view packing. The interactive
CUDA application selects a CUDA device associated with its OpenGL context when
possible, uses registered-buffer transfers for particle views, and falls back
to host-staged views when interop is unavailable or a transfer fails.

The CPU and CUDA common libraries are compiled separately because the
low-level context and buffer code has different CUDA compile definitions in each
executable. The renderer and simulation-facing headers remain CUDA-type free.

### Container build

`build-container.sh` defaults to Podman (or accepts `CONTAINER_ENGINE=docker`)
and is build-only. It uses
`nvidia/cuda:12.9.1-devel-ubuntu24.04`. It mounts the source read-only and
uses `build-cuda-container/build` for the isolated container build. The
resulting `waterfall_cuda` binary runs on the host, where the NVIDIA driver and
display are available. The container must not be used as the runtime
environment for OpenGL or CUDA/OpenGL interop.

---

## 10. Design rationale

**Separate backend folders and libraries.** The CPU and CUDA implementations
have different storage, synchronization and parallel execution models. Separate
folders and libraries make backend selection explicit, avoid runtime mode
checks throughout the simulation, allow a genuinely CUDA-free executable, and
permit building both binaries from one configure when a CUDA toolkit exists.
They also make the include rules in [section 2.2](#22-dependency-rules)
checkable by folder.

**Data-oriented renderer contract.** A small borrowed view keeps the renderer
independent of solver internals and CUDA. It supports CPU-owned and
compute-device memory without exposing `cudaStream_t`, raw CUDA allocations or
CUDA headers.

**Why CPU and CUDA are not one implementation.** The CUDA workload is organized
as kernels over device-resident arrays and uses parallel scans, atomics and
custom kernels. A CPU implementation needs different data structures and
scheduling: spatial hashing for local SPH neighbors and a sparse linear algebra
solver for pressure. Forcing both through one low-level implementation would
either make the CPU path unnatural or compromise the CUDA path.

---

## 11. Known differences and risks

### Numerical differences between backends

- **Cloud implementation.** Both backends use staggered MAC velocities and
  cell-centered pressure/density. CUDA evaluates the pressure operator
  matrix-free with Jacobi-preconditioned CG; CPU uses Eigen's sparse CG.
  Both warm-start pressure and use a 200-iteration limit and `1e-5` relative
  residual tolerance, but reduction order and stopping details can differ:
  CUDA checks convergence every 8 iterations, so it may iterate slightly past
  the CPU's stopping point.
- **Floating-point reduction order** differs between CPU and GPU. Small errors
  can amplify in an unstable free-surface simulation.

Treat the CPU result as a runnable reference and development backend, not a
frame-for-frame oracle for CUDA.

### CPU performance and memory

- The CPU backend uses OpenMP for the SPH density and force passes when it is
  available; other simulation stages may still dominate runtime. Eigen is used
  for vector math and sparse pressure solves.
- The default cloud has **25,600 cells** (40x40x16). Sparse matrix
  construction, CG solves, trilinear sampling and per-frame CPU-to-OpenGL
  uploads can be expensive. The CPU renderer also packs and sorts occupied
  cloud cells each frame; its render and upload cost has not yet been measured.
- The SPH spatial hash is **rebuilt every step**. This avoids quadratic
  all-pairs work but still allocates buckets and revisits local candidates.
- Large default particle counts can make CPU stepping unsuitable for
  interactive frame rates. Lower `maxParticles` and grid dimensions for
  CPU-only runs.

### Sprint 8 measurements

Measurements on an Intel Core i7-6700 and an NVIDIA GeForce GTX 1070 with 8 GiB
of VRAM (driver 580.196.11):

| Workload | Elapsed time | Peak host RSS | Peak process GPU memory |
| --- | ---: | ---: | ---: |
| Eigen baseline, 300 default steps | 9.486 s | 14,508 KiB | — |
| Full CUDA checker, including 50-step coupling check | 1.857 s | 151,312 KiB | 102 MiB |

These are different workloads and must not be interpreted as a CPU/GPU speed
comparison. The CUDA checker exercises small deterministic scenarios and the
50-step coupling case; its memory result is not a full-default-capacity
measurement. The CUDA allocation limit for a full interactive workload has
not been established by a capacity sweep. No shared simulation defaults were
changed, preserving the recorded 300-step regression baseline.

### Configuration and solver limits

- The CUDA architecture list is intentionally tied to the default Pascal
  target. Other GPUs need a deliberate architecture override and a compatible
  toolkit.
- CUDA/OpenGL interop requires a compatible GL/CUDA device selection. Host
  staging is the fallback but can be much slower.
- See [section 6](#6-memory-safety) for parameter validity and stale-topology
  hazards.

---

## 12. Extension guidelines

1. Add shared physical controls to `Params` and document which backend stages
   consume them.
2. Keep renderer-facing state in `SimulationView`. Add only data the renderer
   actually needs, with its memory space and lifetime stated.
3. Keep CUDA runtime types and launches inside `sim/backends/cuda/`.
4. Keep Eigen and CPU container data structures inside `sim/backends/eigen/`.
5. Never include a file from `sim/backends/**` outside that backend's folder
   (the factory file inside each folder is the only entry point).
6. When changing simulation order or equations, update both backends where
   practical and record intentional differences in
   [section 11](#11-known-differences-and-risks).
7. A new backend gets its own folder under `sim/backends/`, implements
   `SimulationBackend`, supplies one factory definition and is linked into its
   own executable.

---

## 13. Glossary

| Term | Meaning |
| --- | --- |
| SPH | Smoothed particle hydrodynamics, used for the water particles |
| CFL | Courant–Friedrichs–Lewy condition, used here to cap the timestep |
| MAC grid | Marker-and-cell staggered grid; velocity components live on cell faces (CUDA cloud) |
| PIMPL | Pointer-to-implementation idiom that keeps `SimDevice.h` free of CUDA types |
| Interop | Sharing OpenGL buffers with CUDA so device data reaches the renderer without a host copy |
| Ping-pong buffers | Paired read/write arrays swapped each stage or step |
| Basin | The pool at the base of the waterfall, subject to a configured water capacity |
| Inlet | The plane at the top of the cliff where new water particles are added |
| View | A borrowed, non-owning description of backend data (`SimulationView`) |