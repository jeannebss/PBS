#include "SprayKernels.cuh"

#include <cmath>

#include "sim/Types.h"
#include "sim/cuda/SceneSDF.cuh"

namespace waterfall::cuda {

namespace {
constexpr int kSprayBlockSize = 256;
}

__global__ void spraySpawnKernel(const SprayArgs args) {
    const int i = blockIdx.x * kSprayBlockSize + threadIdx.x;
    if (i >= *args.waterCount) return;
    if (args.waterType[i] != static_cast<unsigned char>(PType::Isolated)) return;
    int slot = atomicAdd(args.sprayCount, 1);
    if (slot >= args.sprayCapacity) {
        atomicSub(args.sprayCount, 1); // full: skip this droplet
        return;
    }
    args.sprayX[slot] = args.waterX[i];
    args.sprayV[slot] = args.waterV[i];
    args.sprayAge[slot] = 0.0f;
}

__global__ void sprayIntegrateKernel(const SprayArgs args) {
    const int i = blockIdx.x * kSprayBlockSize + threadIdx.x;
    if (i >= *args.sprayCount) return;

    const float dt = args.P.dt;
    args.sprayAge[i] += dt;

    const float3 p = args.sprayX[i];
    const float3 airVel = gridSampleVelocity(args.grid, p);
    float3 vel = args.sprayV[i];
    float3 rel;
    rel.x = vel.x - airVel.x;
    rel.y = vel.y - airVel.y;
    rel.z = vel.z - airVel.z;
    const float rlen = sqrtf(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);

    const float d = args.P.spacing;
    const float volume = static_cast<float>(M_PI) * d * d * d / 6.0f;
    const float area = static_cast<float>(M_PI) * (0.5f * d) * (0.5f * d);
    const float dragCoef = -0.5f * area * args.P.rhoAir * args.P.Cr * rlen /
                           (args.P.rho0 * volume);
    const float buoy = 1.0f - args.P.rhoAir / args.P.rho0;

    vel.x += (args.P.gravity.x * buoy + dragCoef * rel.x) * dt;
    vel.y += (args.P.gravity.y * buoy + dragCoef * rel.y) * dt;
    vel.z += (args.P.gravity.z * buoy + dragCoef * rel.z) * dt;

    const float3 from = p;
    float3 x;
    x.x = from.x + vel.x * dt;
    x.y = from.y + vel.y * dt;
    x.z = from.z + vel.z * dt;

    float3 closest;
    float3 nrm;
    if (sceneSegmentIntersectsSolid(args.scene, from, x, closest, nrm)) {
        x = closest;
        const float vn = vel.x * nrm.x + vel.y * nrm.y + vel.z * nrm.z;
        if (vn < 0.0f) {
            const float f = (1.0f + args.P.wallDamping) * vn;
            vel.x -= f * nrm.x;
            vel.y -= f * nrm.y;
            vel.z -= f * nrm.z;
        }
    } else if (sceneInsideSolid(args.scene, x, closest, nrm)) {
        x = closest;
        const float vn = vel.x * nrm.x + vel.y * nrm.y + vel.z * nrm.z;
        if (vn < 0.0f) {
            const float f = (1.0f + args.P.wallDamping) * vn;
            vel.x -= f * nrm.x;
            vel.y -= f * nrm.y;
            vel.z -= f * nrm.z;
        }
    }

    args.sprayX[i] = x;
    args.sprayV[i] = vel;
}

void spraySpawn(cudaStream_t stream, const SprayArgs& args) {
    const dim3 grid((args.sprayCapacity + kSprayBlockSize - 1) / kSprayBlockSize);
    const dim3 block(kSprayBlockSize);
    spraySpawnKernel<<<grid, block, 0, stream>>>(args);
}

void sprayIntegrate(cudaStream_t stream, const SprayArgs& args, int waterCapacity) {
    (void)waterCapacity;
    const dim3 grid((args.sprayCapacity + kSprayBlockSize - 1) / kSprayBlockSize);
    const dim3 block(kSprayBlockSize);
    sprayIntegrateKernel<<<grid, block, 0, stream>>>(args);
}

} // namespace waterfall::cuda
