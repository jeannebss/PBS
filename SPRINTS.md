# Waterfall Project Sprints

This roadmap is based on the repository as it exists now, using
[ARCHITECTURE.md](./ARCHITECTURE.md) as the target design. The architecture
document describes several components, folders and build targets that are not
present in the current source yet.

**Status:** `[x]` means complete; `[ ]` means not complete. A sprint is done
only when all of its acceptance checklist items are checked.

**Hardware and toolchain constraint.** The CUDA target is an NVIDIA GTX 1070
(Pascal, compute capability 6.1, `sm_61`). CUDA 12.9 is used because it is the
last toolkit generation that can still generate Pascal code. Do not upgrade the
CUDA toolkit past 12.x without first confirming Pascal support.

**Working rules for every sprint**

- Update `ARCHITECTURE.md` in the same sprint that changes what it describes,
  so the document never drifts from the code.
- Keep the application and renderer free of CUDA and Eigen types from the
  moment the interface exists (Sprint 2 onward).

## Current baseline

### Sprint 0 — Existing Eigen simulation — Done

- [x] Eigen-based 3D SPH water simulation with inlet injection and scene
  collisions.
- [x] Spray generation, spray motion and lifetime handling.
- [x] Spray/cloud coupling and the MAC-grid Stable Fluids cloud simulation.
- [x] Existing Polyscope visualization and basic playback/parameter controls.

The current UI is intentionally listed as existing functionality, not as the
target UI: Sprint 1 replaces Polyscope.

## Planned sprints

### Sprint 1 — Replace the previous viewer with GLFW

**Goal:** Own the window, OpenGL context, rendering loop and controls instead
of relying on Polyscope, and capture a behavior baseline before any refactor.

- [x] **Capture a regression baseline from the current simulation** before
  anything else changes: fixed seed, fixed parameters, and a recorded summary
  after N steps (particle counts, centroid, maximum speed, cloud density
  total). Store it with the project so Sprints 2 and 4 can compare against it.
- [x] Create the GLFW window and application event/frame loop.
- [x] Choose and add explicit OpenGL loader and Dear ImGui dependencies;
  neither should remain an accidental transitive dependency of Polyscope.
- [x] Render the terrain, water particles, spray particles and cloud with
  OpenGL. Feed the renderer **packed `xyz` float arrays and counts**, not Eigen
  types, so Sprint 2 does not have to rewrite it.
- [x] Recreate essential controls: run/pause, single-step, reset, substeps and
  simulation parameters.
- [x] Name the supported development platforms in the README (at minimum the
  Linux/NVIDIA development host) and verify window close, resize, input and
  rendering on them.
- [x] Remove the previous viewer from CMake, source includes, bundled dependencies and
  project configuration once its functionality has been replaced.

**Acceptance:** The simulation can be run and controlled through the new
GLFW-based app, no previous-viewer dependency remains in the project build,
and the baseline from the first item exists.

### Sprint 2 — Refactor application and simulation interfaces

**Goal:** Establish the folder structure, component boundaries and
backend-neutral data contract described in `ARCHITECTURE.md`.

- [x] **Audit the Eigen simulation against `ARCHITECTURE.md`** and reconcile
  the two. In particular confirm the cloud discretization (MAC grid versus
  cell-centered), the pressure solver, and the SPH neighbor search (spatial hash
  versus all-pairs). Fix whichever side is wrong, and add any missing work to
  this sprint.
- [x] Create the target folder layout: shared interface and types at the top of
  `src/sim/`, the CPU backend in `src/sim/backends/eigen/`, and reserve
  `src/sim/backends/cuda/`.
- [x] Separate application, window/input, renderer and simulation-facade
  responsibilities.
- [x] Define the backend interface for `available`, `reset`, `step` and `view`,
  plus the backend factory declaration. The application and renderer stay
  independent of concrete solver types.
- [x] Define renderer-facing views with explicit counts, array lengths,
  memory-space information and documented lifetimes.
- [x] Move Eigen types and Eigen-dependent data structures behind the CPU
  backend boundary; keep shared parameters, scene data and interface types
  free of Eigen and CUDA types.
- [x] Implement the Eigen CPU backend behind the new interface and compare it
  with the Sprint 1 baseline.
- [x] Document ownership, view invalidation and the include rules between
  folders in `ARCHITECTURE.md`.

**Acceptance:** The GLFW app uses only the simulation facade and its
backend-neutral view; nothing outside `sim/backends/eigen/` includes Eigen or
backend files; the Eigen backend builds and matches the Sprint 1 baseline
within documented tolerances.

### Sprint 3 — Configure Eigen and CUDA build variants

**Goal:** Provide separate CPU/Eigen and CUDA builds, with CUDA 12.9 built in a
reproducible Docker environment.

- [x] Make the Eigen CPU executable the default, CUDA-independent build.
- [x] Add a separate CUDA executable target with a **stub backend** whose
  `available()` returns false, so the CUDA target compiles and the unavailable
  path is exercised before any kernels exist.
- [x] Ensure each executable links only its own backend library and factory.
- [x] Add CMake options and clear configure/build instructions for selecting
  the CPU and CUDA variants.
- [x] Set the default CUDA architectures to `sm_60` and `sm_61`, and reject a
  toolkit that cannot generate them.
- [x] Add a Docker build script using an official CUDA 12.9 **devel** image;
  pin and document the image tag and host requirements.
- [x] Treat the container as **build-only**. The resulting binary runs on the
  host, because OpenGL and CUDA/OpenGL interop need the host display and
  driver. Document this.
- [x] Keep the container build isolated from the local build directory and
  make failures visible to the caller.
- [x] Verify the CPU build without selecting the CUDA variant.
- [x] Verify the stub CUDA build inside the CUDA 12.9 container.

**Acceptance:** The Eigen build does not require `nvcc` or an NVIDIA GPU. The
CUDA target configures and compiles in the documented CUDA 12.9 container and
reports a backend-unavailable error at runtime until Sprint 4 replaces the stub.

### Sprint 4 — Implement CUDA water simulation

**Goal:** Port the inlet and SPH water stages to a device-resident CUDA backend
and make them visible and checkable early.

- [x] Establish CUDA backend ownership, device allocations, error reporting
  and reset semantics inside `src/sim/backends/cuda/`.
- [x] Implement particle initialization, inlet injection and inlet velocity
  handling.
- [x] Implement the GPU neighbor search used by SPH.
- [x] Implement SPH density, pressure, classification, acceleration and
  integration stages, including the maximum-speed reduction used for the
  adaptive timestep.
- [x] Implement scene/box collision handling and water-capacity management,
  including compaction of removed particles without holes in the active arrays.
- [x] Return a **host-staged view** so CUDA water renders on screen in this
  sprint. Direct interop comes later as an optimization.
- [x] Add a headless runner that checks particle counts, finite values and
  speed limits.
- [x] Add a water-only CPU/CUDA comparison on a small deterministic scenario,
  with documented tolerances for floating-point differences.
- [x] Keep CUDA runtime types and kernel launches inside the CUDA backend
  folder.

**Acceptance:** The CUDA backend advances water and inlet state through the
shared interface, renders through the host-staged path, passes the headless
checks, and stays within tolerance of the CPU backend on the comparison
scenario. No CUDA or Eigen details are visible to the application.

### Sprint 5 — Implement CUDA spray

**Goal:** Add spray and its coupling into the cloud grid.

- [x] Implement spray creation from isolated water particles.
- [x] Implement spray integration, collision handling and expiry, with
  compaction.
- [x] Implement splatting of spray into cloud density and velocity.
- [x] Handle invalid configurations and CUDA failures explicitly.
- [x] Extend the headless runner and the CPU/CUDA comparison to cover spray
  counts and splatted density totals.

**Acceptance:** The CUDA executable runs water and spray through the shared
interface, and spray behavior stays within documented tolerances of the CPU
backend. Full cloud evolution and projection are completed and validated in
Sprint 6.

### Sprint 6 — Implement CUDA cloud simulation

**Goal:** Complete the coupled simulation with the grid solver.

- [x] Implement grid interpolation and the spray-to-air coupling.
- [x] Implement cloud advection, forces/buoyancy and boundary enforcement.
- [x] Implement pressure projection with the conjugate-gradient solver,
  including warm-start state.
- [x] Keep simulation arrays device-resident and expose only the documented
  view data.
- [x] Extend the comparison to cloud density and velocity summaries, noting any
  intentional differences caused by the discretization or solver.
- [x] Record the iteration limits and tolerances of both solvers in
  `ARCHITECTURE.md`.

**Acceptance:** The CUDA executable runs the full water, spray and cloud step
sequence through the same simulation interface as the Eigen executable. The
40x40x16 cloud checks match CPU density totals and per-cell values within 5%,
cell-centered velocity within 10%, and 50-step spray positions within
`5e-3`. The extended coupling check runs 50 steps.

### Sprint 7 — Connect CUDA data to rendering

**Goal:** Replace the host-staged path with direct device-to-OpenGL transfer
where possible, without unsafe host reads of device memory.

- [ ] Add the graphics/compute context layer and CUDA/OpenGL device matching
  for the CUDA executable.
- [ ] Upload host arrays using the CPU path and device arrays using
  CUDA/OpenGL interop where available.
- [ ] Keep the checked host-staging fallback for when interop cannot be used,
  and make sure a CUDA error is never reported as a successful direct copy.
- [ ] Enforce view lifetimes and complete all reads and uploads before the next
  simulation step or reset.
- [ ] Release registered interop resources while the OpenGL context is still
  valid.
- [ ] Verify that CPU rendering remains free of CUDA runtime dependencies.

**Acceptance:** Both executables render the same required scene elements; the
renderer branches on memory space, not backend identity, and never dereferences
a device pointer on the host.

### Sprint 8 — Validate, tune and document both variants

**Goal:** Make the two builds usable and establish confidence in their
behavior and operating requirements.

- [ ] Test reset, pause, single-step, repeated stepping and
  invalid/unavailable backend behavior on both executables.
- [ ] Measure CPU and GPU runtime and memory use on the GTX 1070; tune
  practical CPU defaults and identify CUDA limits.
- [ ] Measure the cost of the host-staged fallback against direct interop.
- [ ] Verify the Docker build and the host run instructions on the supported
  Linux/NVIDIA setup.
- [ ] Update `README.md` and `ARCHITECTURE.md` to match the implemented
  dependencies, targets, commands, limitations and known backend differences.

**Acceptance:** A new developer can follow the documentation to build the
Eigen variant locally and the CUDA 12.9 variant in Docker, run both, and
reproduce the documented comparison scenarios.