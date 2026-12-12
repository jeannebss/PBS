#pragma once

#include <cuda_runtime.h>

#include "sim/Scene.h"

namespace waterfall::cuda {

// ---------------------------------------------------------------------------
// Device mirror of the analytic scene SDF (float, 2D).
// The cliff slab is the rounded box that produced the CPU constants:
// center (cliffEdgeX/2, (cliffTopY+basinFloorY)/2),
// half   (cliffEdgeX/2, (cliffTopY-basinFloorY)/2), rounded radius 0.
// ---------------------------------------------------------------------------

inline __device__ float cliffSdf(const Scene& S, float x, float y) {
    const float cx = 0.5f * S.cliffEdgeX;
    const float cy = 0.5f * (S.cliffTopY + S.basinFloorY);
    const float hx = 0.5f * S.cliffEdgeX;
    const float hy = 0.5f * (S.cliffTopY - S.basinFloorY);
    float qx = fabsf(x - cx) - hx;
    float qy = fabsf(y - cy) - hy;
    float ox = fmaxf(qx, 0.0f);
    float oy = fmaxf(qy, 0.0f);
    float outside = sqrtf(ox * ox + oy * oy);
    float inside = fminf(fmaxf(qx, qy), 0.0f);
    return outside + inside;
}

inline __device__ float rockSdf(const Scene& S, float x, float y) {
    float dx = (x - S.rockCenterX) / S.rockRadiusX;
    float dy = (y - S.rockCenterY) / S.rockRadiusY;
    return (sqrtf(dx * dx + dy * dy) - 1.0f) * fminf(S.rockRadiusX, S.rockRadiusY);
}

inline __device__ float sceneSdf(const Scene& S, float x, float y) {
    float basin = y - S.basinFloorY;
    float cliff = cliffSdf(S, x, y);
    float rock = rockSdf(S, x, y);
    return fminf(basin, fminf(cliff, rock));
}

// True when (x, y) is inside solid; fills closest point and unit normal.
inline __device__ bool sceneInsideSolid(const Scene& S, float3 p, float3& closest, float3& n) {
    float d = sceneSdf(S, p.x, p.y);
    if (d >= 0.0f) return false;
    const float eps = 1e-4f;
    float gx = (sceneSdf(S, p.x + eps, p.y) - sceneSdf(S, p.x - eps, p.y)) / (2.0f * eps);
    float gy = (sceneSdf(S, p.x, p.y + eps) - sceneSdf(S, p.x, p.y - eps)) / (2.0f * eps);
    float gl = sqrtf(gx * gx + gy * gy);
    if (gl > 1e-12f) {
        n = make_float3(gx / gl, gy / gl, 0.0f);
    } else {
        n = make_float3(0.0f, 1.0f, 0.0f);
    }
    closest = make_float3(p.x - d * n.x, p.y - d * n.y, p.z - d * n.z);
    return true;
}

// First solid crossing on the segment from->to (if any); fills closest point
// and outward normal. Faithful port of the CPU 32-sample sweep + 20-iter
// bisection.
inline __device__ bool sceneSegmentIntersectsSolid(const Scene& S, float3 from, float3 to,
                                                   float3& closest, float3& n) {
    if (sceneInsideSolid(S, from, closest, n)) {
        if (!sceneInsideSolid(S, to, closest, n)) {
            float3 inside = from;
            float3 outside = to;
            for (int iter = 0; iter < 20; ++iter) {
                float3 mid;
                mid.x = 0.5f * (inside.x + outside.x);
                mid.y = 0.5f * (inside.y + outside.y);
                mid.z = 0.5f * (inside.z + outside.z);
                if (sceneInsideSolid(S, mid, closest, n)) {
                    inside = mid;
                } else {
                    outside = mid;
                }
            }
            return sceneInsideSolid(S, inside, closest, n);
        }
        return sceneInsideSolid(S, to, closest, n);
    }
    float3 outside = from;
    for (int s = 1; s <= 32; ++s) {
        float t = static_cast<float>(s) / 32.0f;
        float3 p;
        p.x = from.x + t * (to.x - from.x);
        p.y = from.y + t * (to.y - from.y);
        p.z = from.z + t * (to.z - from.z);
        if (sceneInsideSolid(S, p, closest, n)) {
            float3 in2 = p;
            for (int iter = 0; iter < 20; ++iter) {
                float3 mid;
                mid.x = 0.5f * (in2.x + outside.x);
                mid.y = 0.5f * (in2.y + outside.y);
                mid.z = 0.5f * (in2.z + outside.z);
                if (sceneInsideSolid(S, mid, closest, n)) {
                    in2 = mid;
                } else {
                    outside = mid;
                }
            }
            return sceneInsideSolid(S, in2, closest, n);
        }
        outside = p;
    }
    return false;
}

} // namespace waterfall::cuda
