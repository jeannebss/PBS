#include "SPHKernels.cuh"

#include <cmath>

#include "sim/Types.h"
#include "sim/cuda/SceneSDF.cuh"

namespace waterfall::cuda {

namespace {
constexpr int kSphBlockSize = 256;
}

__global__ void sphDensityKernel(const SphArgs args) {
    const int n = *args.count;
    const int i = blockIdx.x * kSphBlockSize + threadIdx.x;
    if (i >= n) return;

    const float h2 = args.C.h2;
    const float3 xi = args.x[i];
    float wsum = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float dx = xi.x - args.x[j].x;
        const float dy = xi.y - args.x[j].y;
        const float dz = xi.z - args.x[j].z;
        const float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < h2) {
            const float t = h2 - r2;
            wsum += t * t * t;
        }
    }
    const float rho = args.C.mass * args.C.cWd * wsum;
    args.rho[i] = rho;
    args.pres[i] = (rho >= args.P.rho0) ? args.P.gasK * (rho - args.P.rho0) : 0.0f;
    args.type[i] = (rho < args.P.rhoIso())
                       ? static_cast<unsigned char>(PType::Isolated)
                       : (rho < args.P.rhoSur()) ? static_cast<unsigned char>(PType::Surface)
                                                 : static_cast<unsigned char>(PType::Main);
}

__global__ void sphAccelerationKernel(const SphArgs args) {
    const int n = *args.count;
    const int i = blockIdx.x * kSphBlockSize + threadIdx.x;
    if (i >= n) return;

    const float h = args.C.h;
    const float3 xi = args.x[i];
    const float3 vi = args.v[i];
    const float ri = args.rho[i];
    const float pi = args.pres[i];
    const float mass = args.C.mass;

    float3 grad = make_float3(0.0f, 0.0f, 0.0f);
    float3 lap = make_float3(0.0f, 0.0f, 0.0f);
    for (int j = 0; j < n; ++j) {
        const float dx = xi.x - args.x[j].x;
        const float dy = xi.y - args.x[j].y;
        const float dz = xi.z - args.x[j].z;
        const float r = sqrtf(dx * dx + dy * dy + dz * dz);
        if (r >= h) continue;
        const float rhoj = args.rho[j];
        if (r > 1e-9f) {
            const float wp = args.C.cDWp * (h - r) * (h - r) / r;
            const float s = mass * (pi + args.pres[j]) * 0.5f / rhoj * wp;
            grad.x += s * dx;
            grad.y += s * dy;
            grad.z += s * dz;
        }
        const float wv = args.C.cDWv * (h - r);
        const float s = mass * wv / rhoj;
        lap.x += s * (args.v[j].x - vi.x);
        lap.y += s * (args.v[j].y - vi.y);
        lap.z += s * (args.v[j].z - vi.z);
    }

    const float speed = sqrtf(vi.x * vi.x + vi.y * vi.y + vi.z * vi.z);
    const float sp = args.P.spacing;
    const float Vp = static_cast<float>(M_PI) * sp * sp * sp / 6.0f;
    const float dragCoef = -0.5f * static_cast<float>(M_PI) * (0.5f * sp) * (0.5f * sp) *
                           args.P.rhoAir * args.P.Cr * speed / (args.P.rho0 * Vp);

    args.a[i] = make_float3(
        -grad.x / ri + args.P.nu * lap.x + args.P.gravity.x + dragCoef * vi.x,
        -grad.y / ri + args.P.nu * lap.y + args.P.gravity.y + dragCoef * vi.y,
        -grad.z / ri + args.P.nu * lap.z + args.P.gravity.z + dragCoef * vi.z);
}

__global__ void sphIntegrateKernel(const SphArgs args) {
    const int n = *args.count;
    const int i = blockIdx.x * kSphBlockSize + threadIdx.x;
    if (i >= n) return;

    const float dt = args.P.dt;
    float3 v = args.v[i];
    v.x += args.a[i].x * dt;
    v.y += args.a[i].y * dt;
    v.z += args.a[i].z * dt;

    const float3 from = args.x[i];
    float3 x;
    x.x = from.x + v.x * dt;
    x.y = from.y + v.y * dt;
    x.z = from.z + v.z * dt;

    float3 closest;
    float3 nrm;
    if (sceneSegmentIntersectsSolid(args.scene, from, x, closest, nrm)) {
        x = closest;
        const float vn = v.x * nrm.x + v.y * nrm.y + v.z * nrm.z;
        if (vn < 0.0f) {
            const float f = (1.0f + args.P.wallDamping) * vn;
            v.x -= f * nrm.x;
            v.y -= f * nrm.y;
            v.z -= f * nrm.z;
        }
    }

    // Box boundaries (dimensions 0..dim-1 only).
    if (x.x < args.P.boxMin.x) {
        x.x = args.P.boxMin.x;
        if (v.x < 0.0f) v.x *= -args.P.wallDamping;
    } else if (x.x > args.P.boxMax.x) {
        x.x = args.P.boxMax.x;
        if (v.x > 0.0f) v.x *= -args.P.wallDamping;
    }
    if (args.P.dim > 1) {
        if (x.y < args.P.boxMin.y) {
            x.y = args.P.boxMin.y;
            if (v.y < 0.0f) v.y *= -args.P.wallDamping;
        } else if (x.y > args.P.boxMax.y) {
            x.y = args.P.boxMax.y;
            if (v.y > 0.0f) v.y *= -args.P.wallDamping;
        }
    }
    if (args.P.dim > 2) {
        if (x.z < args.P.boxMin.z) {
            x.z = args.P.boxMin.z;
            if (v.z < 0.0f) v.z *= -args.P.wallDamping;
        } else if (x.z > args.P.boxMax.z) {
            x.z = args.P.boxMax.z;
            if (v.z > 0.0f) v.z *= -args.P.wallDamping;
        }
    }

    if (sceneInsideSolid(args.scene, x, closest, nrm)) {
        x = closest;
        const float vn = v.x * nrm.x + v.y * nrm.y + v.z * nrm.z;
        if (vn < 0.0f) {
            const float f = (1.0f + args.P.wallDamping) * vn;
            v.x -= f * nrm.x;
            v.y -= f * nrm.y;
            v.z -= f * nrm.z;
        }
    }

    args.x[i] = x;
    args.v[i] = v;
}

void sphStep(cudaStream_t stream, const SphArgs& args, int capacity) {
    const dim3 grid((capacity + kSphBlockSize - 1) / kSphBlockSize);
    const dim3 block(kSphBlockSize);
    sphDensityKernel<<<grid, block, 0, stream>>>(args);
    sphAccelerationKernel<<<grid, block, 0, stream>>>(args);
    sphIntegrateKernel<<<grid, block, 0, stream>>>(args);
}

} // namespace waterfall::cuda
