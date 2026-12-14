# Waterfall: To-Do (Claude suggestion)

**24.11**: milestone submission (2D minimal target) · **15.12**: final presentation
Equation and figure numbers refer to `docs/paper.pdf`.

## Everyone, first
- [x] Agree on the interfaces: isolated particles in `WaterParticles`, terrain distance/normal query in `Scene.h`, `MACGrid::splatSpray` and `MACGrid::sampleVelocity`
- [x] Oskar and Adrien: decide how spray velocity blends into the grid velocity (Eq. 20)

## Jeanne: water (SPH)
**By 24.11 (2D)**
- [x] Choose the pressure model: state equation (Eq. 14), clamped; needs dt ≤ 0.001 (limit 0.4 h / sqrt(gasK) ≈ 0.0013) → tell Adrien
- [x] SPH solver: density, pressure, viscosity, gravity
- [x] Injection at the lip (column emitter + inlet zone with imposed velocity + prefill), removal at the basin (particle cap, lowest basin particles removed)
- [x] Classify particles as main / surface / isolated (Eqs. 1–3)
- [x] Collisions with basin, wall and rock (box first, then shared terrain) — `SPH::handleBoundaries` with `Scene::insideSolid`; segment test removed from `SPH::integrate` (it pinned wall particles and made them explode)
- [x] Prefill follows the terrain surface (`Scene::surfaceY`, skeleton until Adrien's terrain)

**By 15.12**
- [x] Spatial hash neighbour search (O(n²) loops get slow above ~300 particles) — uniform grid of cells of size h
- [x] OpenMP on the density / acceleration loops
- [x] 3D
- [x] Air resistance on water (Eqs. 15–16)
- [ ] Tune water parameters

## Oskar: cloud (Stable Fluids)
**By 24.11 (2D)**
- [x] MAC grid and `sampleVelocity`
- [x] Stable Fluids: forces, advection, viscosity, pressure projection
- [x] Cloud density field: advection, lifetime, outflow at the domain edge
- [x] `splatSpray`: cloud density and velocity from spray (Eq. 20)
- [x] Wall and rock as solid cells (box first, then shared terrain)

**By 15.12**
- [ ] 3D with a fast enough pressure solve
- [ ] Buoyancy from vapor density (Eqs. 30–31): choose how vapor pressure relates to cloud density, then implement
- [ ] Tune cloud parameters

**Bonus**
- [ ] Wind

## Adrien: spray, coupling, framework
**By 24.11 (2D)**
- [x] Main loop and Polyscope GUI (play, pause, step, parameter panel)
- [x] Shared terrain: basin, wall, rock (slope, height, width) — still drawn flat in 3D
- [x] Spray: emission from isolated particles, drag and buoyancy (Eqs. 17–19), lifetime — spray only past the cliff edge, capped at `maxSpray` (paper caps it at 262,144, sec. 6); water is not affected by spray (sec. 5)
- [x] One-way coupling: spray → grid through `splatSpray`
- [x] Display water, spray (with trails) and cloud density — no trails yet

**By 15.12**
- [x] Two-way coupling: spray reads the air velocity through `sampleVelocity`
- [ ] Rock height and slope comparison (Fig. 4)
- [ ] Rendering and export for the presentation

**Bonus**
- [ ] GUI controls for wind and rock size

## Everyone, before 15.12
- [ ] Prepare the presentation: each person can explain their own part and how the parts connect
