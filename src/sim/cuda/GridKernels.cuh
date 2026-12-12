#pragma once

#include <cuda_runtime.h>

#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/cuda/CudaCommon.cuh"

namespace waterfall::cuda {

// ---------------------------------------------------------------------------
// MAC "Stable Fluids" cloud step, fully kernelized. Order (per step):
//   clearSources -> splatSpray -> applySources(density + faces) -> addForces
//   -> enforceBoundaries -> advectVelocity -> enforceBoundaries
//   -> project(divergence, CG pressure, gradient) -> enforceBoundaries
//   -> advectDensity (with lifetime fade)
// The advect phases write into the INACTIVE ping-pong buffer and the active
// index is flipped on the host afterwards.
// ---------------------------------------------------------------------------

struct SplatSource {
    const int* count;
    const float3* x;
    const float3* v;
};

// NOTE: __global__ signatures in this project pass all struct parameters BY
// VALUE (GridDeviceState, Params, Scene, ...). A `const T&` kernel parameter
// is a pointer that the kernel dereferences on device, which crashes when the
// object lives in host memory. Keep it that way.

// Rebuild the solid mask from the scene SDF (once, on reset).
void gridRebuildSolids(cudaStream_t stream, const GridDeviceState& g, const Scene& S);

// Per-cell: density = max(density, beta * sprayCount) in fluid cells.
__global__ void gridApplySourcesDensityKernel(GridDeviceState g, const Params P);

// Per face: relax toward the average droplet velocity along the face axis.
template <int Axis>
__global__ void gridApplySourcesFaceKernel(GridDeviceState g, const Params P);

// Per y-face: vy += dt * cloudBuoyancy * 0.5 * (dLow + dHigh).
__global__ void gridAddForcesKernel(GridDeviceState g, const Params P);

// Per face: zero the face velocity if either adjacent cell is solid.
template <int Axis>
__global__ void gridEnforceBoundaryKernel(GridDeviceState g);

// Per face (src=active, dst=inactive): semi-Lagrangian backtrace advect.
template <int Axis>
__global__ void gridAdvectVelocityKernel(GridDeviceState g, const Params P);

// Per cell (src=active, dst=inactive): semi-Lagrangian density advect with
// lifetime fade; 0 when tracing outside the grid or landing on solid.
__global__ void gridAdvectDensityKernel(GridDeviceState g, const Params P);

// Per cell: div = (u(i+1)-u(i) + v(j+1)-v(j) + w(k+1)-w(k)) / h, 0 on solid.
__global__ void gridComputeDivergenceKernel(GridDeviceState g, const Params P);

// Per face: f -= dt/(rhoAir h) * (pHigh - pLow) (0 pressure beyond fluid).
template <int Axis>
__global__ void gridSubtractGradientKernel(GridDeviceState g, const Params P);

// ---------------------------------------------------------------------------
// Pressure solve: A p = b with b = -(rhoAir h^2 / dt) div,
// A_cc = N (non-solid neighbors, Outflow counts as p = 0), A_cn = -1.
// Warm start from the previous pressure. Conjugate gradient, tol 1e-5
// relative residual, max 200 iterations — same settings as the CPU version.
//   fast path:  single block, full CG loop in-kernel (<= kCGSingleBlockMaxCells)
//   fallback:   3 kernels per iteration, block reductions, no host sync
// ---------------------------------------------------------------------------
void gridSolvePressure(cudaStream_t stream, const GridDeviceState& g, const Params& P);

// The full cloud step: clear sources, splat, forces, advection, projection,
// density advection. Does NOT flip the active indices — the caller must flip
// both vActive and dActive after this returns.
void gridStep(cudaStream_t stream, const GridDeviceState& g, const SplatSource& spray,
              const Params& P, int sprayCapacity);

} // namespace waterfall::cuda
