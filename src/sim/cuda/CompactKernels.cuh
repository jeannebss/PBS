#pragma once

#include <cuda_runtime.h>

#include "sim/Params.h"
#include "sim/Scene.h"

namespace waterfall::cuda {

// Ping-pong particle storage. Each set has two buffer pairs; the active one
// holds the live particles, compaction scatters survivors into the other.
struct WaterBuffers {
    float3* x[2];
    float3* v[2];
    float3* a[2];
    float* rho[2];
    float* pres[2];
    unsigned char* type[2];
};

struct SprayBuffers {
    float3* x[2];
    float3* v[2];
    float* age[2];
};

// ---------------------------------------------------------------------------
// Multi-block counting-sort compaction (keep-flag -> exclusive scan ->
// scatter). All kernels launch with a grid sized for the capacity; the device
// count guards the tail, so no host<->device count traffic is needed.
//   countPtr:      live device count (updated to the compacted count)
//   oldCountSlot:  scratch device int (old count for the scatter phase)
// ---------------------------------------------------------------------------
void compactWater(cudaStream_t stream, const WaterBuffers& buf, int srcSet, int dstSet,
                  int capacity, const unsigned char* keep, int* tempScan, int* blockTotals,
                  int* blockPrefix, int* countPtr, int* oldCountSlot);
void compactSpray(cudaStream_t stream, const SprayBuffers& buf, int srcSet, int dstSet,
                  int capacity, const unsigned char* keep, int* tempScan, int* blockTotals,
                  int* blockPrefix, int* countPtr, int* oldCountSlot);

// ---------------------------------------------------------------------------
// Mark kernels (write keep flags for the pipeline above).
// ---------------------------------------------------------------------------

// keep = age < sprayLifetime and position inside the simulation box
// (dims 0..dim-1; the 2D sim ignores z). Count is device-resident.
__global__ void sprayExpiryMarkKernel(const int* count, const SprayBuffers& buf, int srcSet,
                                      const Params& P, unsigned char* keep);

// Drain the basin: if the total count exceeds P.maxParticles, drop the
// lowest-lying basin particles (x > cliffEdgeX). Single block; all particles
// start kept. Count is device-resident.
__global__ void drainBasinMarkKernel(const WaterBuffers& buf, int srcSet, const int* count,
                                     const Scene& S, const Params& P, unsigned char* keep);

} // namespace waterfall::cuda
