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

- [x] Add the graphics/compute context layer and CUDA/OpenGL device matching
  for the CUDA executable.
- [x] Upload host arrays using the CPU path and device arrays using
  CUDA/OpenGL interop where available.
- [x] Keep the checked host-staging fallback for when interop cannot be used,
  and make sure a CUDA error is never reported as a successful direct copy.
- [x] Enforce view lifetimes and complete all reads and uploads before the next
  simulation step or reset.
- [x] Release registered interop resources while the OpenGL context is still
  valid.
- [x] Verify that CPU rendering remains free of CUDA runtime dependencies.

**Acceptance:** Both executables render the same required scene elements; the
renderer branches on memory space, not backend identity, and never dereferences
a device pointer on the host.

### Sprint 8 — Validate, tune and document both variants

**Goal:** Make the two builds usable and establish confidence in their
behavior and operating requirements.

- [x] Run headless CPU/CUDA checks for reset, repeated stepping, and rejection
  of an invalid CUDA configuration.
- [ ] Manually test GUI reset, pause, single-step, and unavailable-backend
  behavior on both executables.
- [x] Measure CPU baseline runtime and memory and the CUDA checker runtime,
  host memory and device memory on the GTX 1070; record the measured workloads
  and results in `README.md` and `ARCHITECTURE.md`.
- [ ] Tune practical CPU defaults and determine CUDA capacity limits with
  representative full-size workloads.
- [ ] Measure the cost of the host-staged fallback against direct interop.
- [x] Verify the Podman CUDA build and the headless host-run command on the
  supported Linux/NVIDIA setup.
- [ ] Verify both interactive application launch instructions and controls on
  the supported display host.
- [x] Update `README.md` and `ARCHITECTURE.md` to match the implemented
  dependencies, targets, commands, limitations and known backend differences.

**Acceptance:** A new developer can follow the documentation to build the
Eigen variant locally and the CUDA 12.9 variant in Docker, run both, and
reproduce the documented comparison scenarios.

## 3D rendering chapters

The CPU renderer now shows the shared finite scene and water/spray in 3D; Sprint
13 adds a cell-based cloud view. Since Sprint 14 the CUDA executable uses the
same 3D renderer and shared scene geometry. The work is organized into three
ordered chapters:
establish the shared scene first, complete and validate the Eigen-only renderer
second, then bring CUDA into the same rendering path. This is **seven
additional sprints**: two for the scene, three for Eigen-only rendering, and two
for CUDA.

### Chapter 1 — 3D scene foundation (2 sprints)

#### Sprint 9 — Define finite 3D scene geometry

**Goal:** Replace the implicit infinitely extruded side profile with an
explicit, bounded 3D scene representation that can serve simulation and
rendering.

- [x] Define shared scene dimensions, bounds, terrain surfaces and obstacle
  geometry without exposing Eigen or CUDA types.
- [x] Provide renderable scene geometry (vertices, indices and normals) from
  the shared scene representation. Keep the current renderer unchanged until
  the Eigen 3D rendering chapter.
- [x] Define how the CPU scene queries and render geometry correspond, and
  document geometry ownership and coordinate conventions.
- [x] Add focused checks for scene bounds, generated geometry and collision
  queries, including the existing default scene.
- [x] Keep the existing 2D renderer usable until the Eigen 3D renderer chapter
  is complete.

**Acceptance:** The default scene has explicit finite 3D bounds and a
backend-neutral render-geometry contract; its geometry and CPU collision
queries pass focused checks.

The existing analytic collision queries remain the unbounded side-profile
extrusion in this sprint; finite CPU collision bounds are addressed in Sprint
10.

#### Sprint 10 — Validate the 3D scene on the Eigen backend

**Goal:** Make the Eigen simulation use the new scene representation without
changing the established baseline behavior beyond the intended 3D scene
bounds.

- [x] Update Eigen collision and scene queries to use the shared 3D scene
  definition.
- [x] Add deterministic tests for particle/scene collisions at terrain,
  obstacle and finite-boundary cases.
- [x] Compare the default-scene Eigen run with the recorded baseline and
  document any intentional differences resulting from finite 3D geometry.
- [x] Keep CUDA rendering and CUDA scene changes out of this chapter; record
  any required CUDA scene follow-up for Chapter 3.

**Acceptance:** The Eigen backend uses the shared 3D scene, passes the new
scene tests, and any baseline differences are measured and documented.

At Sprint 10 completion, the measured 300-step Eigen output matched the Sprint
2 baseline at the recorded precision. The later swept-collision wall-tunneling
fix changes the 300-step trajectory. The current result from
`./build/waterfall_baseline 300` is water_count=1350, spray_count=20000,
centroid=0.778157747,2.815752031,0.775029453, max_speed=5.502076628 and
cloud_density_total=28263476.083647456. CUDA retained its pre-existing analytic
scene approximation until Sprint 14, which replaced it with the shared finite
scene geometry; the 300-step Eigen result above is unchanged by that move.

### Chapter 2 — Eigen-only 3D rendering (3 sprints)

All rendering work in this chapter targets the Eigen/CPU executable only. Keep
the CUDA executable on its existing path until the CPU 3D renderer is
functional and validated.

#### Sprint 11 — Add the 3D camera and render the scene

**Goal:** Establish a real 3D view and render the shared scene geometry.

- [x] Add a perspective camera with orbit, pan and zoom controls, and a
  documented initial viewpoint.
- [x] Enable depth testing and correct viewport/aspect handling on resize.
- [x] Render terrain and obstacles from the shared scene geometry, replacing
  the hardcoded 2D terrain triangles.
- [x] Add a clear, stable world-axis convention and basic lighting/materials
  that make scene depth and shape readable.
- [x] Verify window controls and simulation controls remain usable together.

**Acceptance:** The Eigen executable shows the finite scene in perspective,
supports camera navigation and resizing, and displays terrain depth correctly.

Interactive verification remains outstanding on a display host.

#### Sprint 12 — Render Eigen water and spray in 3D

**Goal:** Make the primary simulated particles legible in the 3D scene.

- [x] Render water and spray as depth-tested 3D primitives with sizes that
  remain useful across camera distances.
- [x] Preserve the backend-neutral renderer interface and host-memory view
  contract.
- [x] Tune colors, scale and basic lighting so water and spray are visually
  distinct from terrain and from each other.
- [ ] Check camera movement, reset, pause, single-step and continuous
  simulation while rendering.
- [x] Compare particle counts and uploaded positions with the simulation
  views to catch rendering omissions.

**Acceptance:** The Eigen executable visibly renders water and spray in 3D
from the shared simulation views without changing simulation results.

Water and spray are rendered as depth-tested, perspective-scaled sphere
impostors. Interactive visual verification with the particle rendering remains
pending on a display host.

#### Sprint 13 — Render the cloud and validate the Eigen 3D experience

**Goal:** Integrate the cloud visualization and establish the CPU rendering
baseline for the CUDA port.

- [x] Render occupied cloud cells in their 3D grid positions with a
  depth-aware, readable representation.
- [x] Handle transparency and draw ordering without obscuring water, spray or
  scene geometry.
- [ ] Add or tune only the camera and rendering controls needed to inspect the
  full scene and cloud.
- [ ] Run the CPU simulation regression checks and verify all scene elements
  survive stepping and reset.
- [ ] Record representative CPU render performance and document visual
  limitations, including any particle-based water representation.

**Acceptance:** The Eigen executable renders terrain, water, spray and cloud
in the same navigable 3D scene, and its simulation regression checks pass.

### Chapter 3 — CUDA 3D rendering (2 sprints)

Begin this chapter only after the Eigen 3D renderer is accepted. Reuse its
camera, geometry and visual conventions; adapt CUDA data and scene behavior
without maintaining a separate CUDA-only renderer.

#### Sprint 14 — Connect CUDA simulation views to the 3D renderer

**Goal:** Make the CUDA executable use the accepted Eigen 3D rendering path.

- [x] Adapt CUDA particle and cloud views to the 3D renderer's data contract,
  preserving correct host/device memory-space handling.
- [x] Update CUDA scene collision behavior to match the shared finite 3D scene.
- [x] Retain CUDA/OpenGL interop where available and the checked host-staging
  fallback where it is not.
- [ ] Verify camera, terrain, water, spray and cloud behavior against the
  Eigen renderer on deterministic scenarios.
- [x] Keep the CPU executable free of CUDA runtime dependencies.

**Acceptance:** The CUDA executable renders the complete 3D scene through the
shared renderer, handles device and host views safely, and matches the
documented Eigen scene behavior within explicit tolerances.

The renderer's CUDA-only projected 2D path was removed: `render/` and the
camera/scroll handling in `app/` no longer branch on the backend, so both
executables compile one 3D renderer. The CUDA views already matched its
contract (packed `xyz` particle arrays, device- or host-resident, and a
host-staged cloud density grid). The scene geometry, signed-distance function
and collision queries moved into `sim/SceneGeometry.h`, a single host/device
definition that the CPU `Scene` instantiates in `double` and the CUDA backend in
`float`; the CUDA backend's separate analytic scene approximation was deleted.
`waterfall_cuda_check` now compares CPU and CUDA scene collisions on 484,000
points and 200,000 swept segments (tolerances and results in
`ARCHITECTURE.md`); all existing CPU/CUDA comparisons still pass, and the
300-step Eigen baseline is unchanged. Deterministic simulation inputs were
compared headlessly; camera, terrain, water, spray and cloud behavior in the
interactive CUDA window still needs manual verification on a display host
(a short launch on the Windows/RTX development host rendered the 3D scene with
CUDA/OpenGL interop).

Follow-up (both backends): the cloud saturated the top of the grid because
`beta = 500` made buoyancy exceed gravity with no air damping. Cloud sources
are now normalised to `[0, 1]`, the air velocity is damped
(`Params::cloudDamping`), buoyancy is expressed in m/s^2, and the renderer's
fixed opacity scale became the display-only `Params::cloudExtinction`. The
300-step baseline cloud total changes as a result.

#### Sprint 15 — Validate and tune CUDA 3D rendering

**Goal:** Confirm rendering parity, fallback behavior and practical
performance on the supported NVIDIA setup.

- [ ] Exercise camera movement, resize, reset, pause, single-step and
  continuous stepping in both executables.
- [ ] Verify CUDA/OpenGL interop on a supported display and confirm host
  staging remains usable when interop is unavailable.
- [ ] Measure CUDA frame and upload costs for the full 3D scene, including the
  cloud, and tune only demonstrated bottlenecks.
- [ ] Compare CPU and CUDA scene, water, spray and cloud render inputs on
  deterministic runs.
- [ ] Update `README.md` and `ARCHITECTURE.md` with the 3D rendering design,
  controls, supported paths, validation results and known limitations.

**Acceptance:** Both executables provide the documented 3D experience,
CUDA/OpenGL and host-staged paths are validated, and performance and backend
differences are recorded.

### Chapter 4 — Rendering quality

#### Sprint 16 — Screen-space water surface

**Goal:** Draw the water as a continuous, translucent surface instead of
separate point sprites, in the shared renderer and without backend changes.

- [x] Splat water particles as spheres into offscreen depth and thickness
  textures, reusing the water position buffer (and its CUDA/OpenGL interop).
- [x] Smooth the depth with a narrow-range blur and shade the result with
  Fresnel reflection, specular light and Beer-Lambert absorption.
- [x] Keep point sprites as a GUI option and as the fallback when the surface
  cannot be created.
- [ ] Check the look, camera movement and window resizing interactively in both
  executables.

**Acceptance:** Both executables draw the water surface by default, the
checkbox switches back to points, and the surface's frame cost is recorded.

Notes: offscreen CUDA renders on the development host showed no OpenGL errors.
At the current resolution (`spacing = 0.05`) the falling water breaks into
separate droplets in the simulation itself, so only pooled water becomes a
continuous surface. Close-ups still show faint streaks below some edges of the
water, a limitation of the separable blur. On the tilted pool of the inlet
close-up the blur also moves the surface about 3 cm away from the camera,
mostly in the vertical pass, which skips neighbours in front but clamps and
keeps those behind.

#### Sprint 17 — Screen-space spray

**Goal:** Draw the spray with the same screen-space surface as the water, with
as little new code as possible.

- [x] Pass the sphere radius, colour and absorption to `WaterSurface` and draw
  the spray with a second instance after the water.
- [x] Keep the "Water surface" checkbox and the point-sprite fallback for both.
- [ ] Check the spray's look interactively in both executables.

**Acceptance:** Both executables draw water and spray as surfaces by default,
and the checkbox switches both back to points.

Notes: every isolated water particle past the cliff edge spawns a spray
particle each step at its own position and velocity, so the spray forms
trails of nearly coincident particles (in an offscreen CUDA run 90% had a
neighbour within 0.5 mm) and fills the 20000-particle cap within 6 s. As a
surface it shows as white beads and streaks behind the droplets. At the old
sprite radius (0.7 cm) the spray was barely visible, so it uses 2 cm. The
spray surface adds about 0.2 ms per frame in the overview and up to 1.35 ms
in spray close-ups.

#### Sprint 18 — Spray once per droplet

**Goal:** Spawn one spray particle per droplet instead of one per isolated
water particle and step, on both backends.

- [x] Mark a water particle when it spawns spray and clear the mark when it
  rejoins the water, on the CPU and CUDA backends.
- [x] Update the CPU/CUDA spray expiry check, which relied on spray being
  spawned every step, and check that a droplet spawns only once.
- [x] Raise `Params::beta` from 0.1 to 0.5 so that the sparser spray still
  builds a visible cloud; 0.5 looked fine interactively.
- [ ] Check the spray and cloud look interactively in both executables.

**Acceptance:** Both backends spawn spray once per droplet and the CPU/CUDA
checks pass.

Notes: a full spray buffer still marks the droplets it cannot take. The
300-step Eigen baseline keeps its water results, while spray_count drops from
20000 to 361 and cloud_density_total from 529.4 to 97.6. After 6 s on CUDA the
spray holds about 900-1200 particles instead of the 20000 cap, with a median
nearest-neighbour distance of about 5 cm instead of 0, and the cloud's total
density drops by about 70-80%, with almost no cells above 0.5. Both
measurements used the old inlet and `Params::beta = 0.1`; Sprint 19 gives the
baseline with the new inlet and `beta = 0.5`.

#### Sprint 19 — Stronger waterfall flow

**Goal:** Send more water over the cliff and keep the simulation at its
configured time step, on both backends.

- [x] Let the swept collision keep the rest of the motion along the surface
  after a crossing, and report the end point of a segment that starts inside a
  solid, so particles resting on a surface or just inside the rock are no
  longer held in place. Add scene checks for both.
- [x] Raise the inlet from 667 to 1600 particles/s: 8 rows instead of 5, and
  columns one spacing apart instead of 1.5 spacings.
- [ ] Check the waterfall look and frame rate interactively in both
  executables.

**Acceptance:** No water particle gains speed while held on a surface, the
inlet adds 1600 particles/s at the configured time step and the CPU/CUDA
checks pass.

Notes: the swept collision used to stop a particle at its first solid
crossing. For a particle resting on the basin floor or the cliff top, that
crossing is its start, so it stayed in place while pressure kept raising its
velocity; the inexact rock distance also left projected particles just inside
the rock, where the next step reported the start again. With the old inlet,
after 6000 steps on CUDA about 270 particles were above 12 m/s, the fastest at
82 m/s, and the CFL limit had cut dt from 0.002 to 0.0005: the scene ran at a
quarter of its speed and the inlet added a quarter of the water per step. On
the CPU a pinned floor particle reached 96 m/s within 2000 steps of the new
inlet.
With both fixes, the fastest water particle stays at 8.5-11.6 m/s on both
backends, none exceeds 12 m/s, and the water count grows by 1600 per second
until the 20000 cap after about 11.5 s. Points exactly on the box walls at
x = 0, z = 0 and z = 1.6 have a signed distance of 0 and count as outside,
so water clamped onto a wall still sinks into the floor, cliff or rock: about
900-1300 particles at a time on CUDA once the basin is full, plus about 130
behind the cliff, which the basin drain never removes. The 300-step Eigen
baseline now gives water_count 2480, spray_count 290, centroid
0.826372410,4.324558714,0.777642795, max_speed 5.416357609 and
cloud_density_total 306.199930590 (with `Params::beta = 0.5`). A CUDA step
stays at about 6.4-6.8 ms; a CPU step grows from 55 ms at 3000 water
particles to 89 ms at 11000.

#### Sprint 20 — Spray behind the water

**Goal:** Stop drawing the spray on top of the water where it lies inside or
behind it.

- [x] Pass the water surface to the spray surface's draw, and dim the spray
  where it lies behind the water's front by the water's absorption over the
  smaller of the depth difference and the water's thickness.
- [ ] Check the spray in the basin and behind the falling water
  interactively in both executables.

**Acceptance:** Spray inside the basin water fades out, spray in front of the
water is unchanged, and the frame cost does not change.

Notes: in an offscreen CUDA render after 6000 steps, the dimming changed 1-6%
of the pixels, mostly spray inside the basin water and near the rock, and the
frame cost stayed at 0.8, 2.1 and 3.1 ms in the fall, basin and impact views.
With the water's absorption of 4 per metre, spray 10 cm behind the water's
front keeps 67% of its contribution and spray 50 cm behind keeps 14%.

#### Sprint 21 — Video recording

**Goal:** Record the simulation to a video file, frame by frame.

- [x] Add a "Record video" checkbox that pipes every drawn frame, without the
  panel, to `ffmpeg` as a 30 fps H.264 MP4 in the working directory.
- [ ] Record a video from both executables.

**Acceptance:** Ticking and unticking "Record video" leaves a playable MP4.

Notes: tested offscreen with the same pipe code (60 frames at 641x361 gave a
640x360, 30 fps H.264 file the right way up); not yet recorded from the
running application.