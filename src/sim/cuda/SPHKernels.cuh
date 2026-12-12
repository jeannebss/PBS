#pragma once

#include <cuda_runtime.h>

#include "sim/Params.h"
#include "sim/Scene.h"

namespace waterfall::cuda {

// ---------------------------------------------------------------------------
// SPH step (brute-force O(n^2), one thread per particle, serial inner loop —
// identical accumulation order to the CPU reference). n <= a few hundred.
// All fields point at the ACTIVE water buffer set (filled by the launcher).
// ---------------------------------------------------------------------------

struct SphArgs {
    const int* count;
    float3* x;
    float3* v;
    float3* a;
    float* rho;
    float* pres;
    unsigned char* type;
    Params P;
    SphKernelConsts C;
    Scene scene;
};

// rho_i = sum_j m Wd(xi - xj); p_i = gasK (rho_i - rho0) if rho_i >= rho0 else 0;
// type from rho thresholds.
__global__ void sphDensityKernel(const SphArgs args);

// gradP_i = sum_j m (pi + pj) / (2 rho_j) DWp(xi - xj)
// lapU_i  = sum_j m (vj - vi) / rho_j DWv(xi - xj)
// a_i = -gradP/rho_i + nu lapU_i + gravity + airDrag(vi)/(rho0 Vp)
__global__ void sphAccelerationKernel(const SphArgs args);

// v += a dt; x += v dt; scene collision on the traversed segment;
// box clamping + solid projection (in place).
__global__ void sphIntegrateKernel(const SphArgs args);

// Launch the full SPH substep for the active water set. The grid is sized
// for the capacity; the device count guards the tail.
void sphStep(cudaStream_t stream, const SphArgs& args, int capacity);

} // namespace waterfall::cuda
