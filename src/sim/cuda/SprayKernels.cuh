#pragma once

#include <cuda_runtime.h>

#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/cuda/CudaCommon.cuh"
#include "sim/cuda/CompactKernels.cuh"

namespace waterfall::cuda {

// ---------------------------------------------------------------------------
// Splashing spray: every SPH step, each Isolated water particle spawns a
// droplet copy (the water particle itself stays). Droplets are integrated
// with buoyancy + drag against the MAC cloud velocity, collide with the
// scene, and are removed when expired/out of bounds.
// ---------------------------------------------------------------------------

struct SprayArgs {
    const int* waterCount;
    const float3* waterX;
    const float3* waterV;
    const unsigned char* waterType;
    int* sprayCount;   // device append counter (spawn writes it)
    float3* sprayX;
    float3* sprayV;
    float* sprayAge;
    int sprayCapacity;
    GridDeviceState grid;
    Params P;
    Scene scene;
};

// Spawn droplets for isolated water particles (device-side atomic append).
__global__ void spraySpawnKernel(const SprayArgs args);

// age += dt; buoyancy + drag against cloud velocity; integrate; scene
// collision (segment test, else point test).
__global__ void sprayIntegrateKernel(const SprayArgs args);

void spraySpawn(cudaStream_t stream, const SprayArgs& args);
void sprayIntegrate(cudaStream_t stream, const SprayArgs& args, int waterCapacity);

} // namespace waterfall::cuda
