#pragma once

#include <cuda_runtime.h>

#include "sim/Params.h"

namespace waterfall::cuda {

// ---------------------------------------------------------------------------
// MAC grid state: all device pointers + topology. Small POD, passed by value.
// Face arrays are ping-pong pairs (index 0/1); vActive/dActive select which
// pair currently holds the live field.
//   vx: (nx+1) x ny   x nz  faces, world pos ((i    ), (j+0.5), (k+0.5)) * h
//   vy: nx   x (ny+1) x nz  faces, world pos ((i+0.5), (j    ), (k+0.5)) * h
//   vz: nx   x ny   x (nz+1) faces, world pos ((i+0.5), (j+0.5), (k    )) * h
//   cells: nx x ny x nz, index i + nx*(j + ny*k) (x fastest)
// ---------------------------------------------------------------------------
struct GridDeviceState {
    int nx = 0;
    int ny = 0;
    int nz = 0;
    float h = 0.0f;
    int nCells = 0;

    float* vx[2] = {nullptr, nullptr};
    float* vy[2] = {nullptr, nullptr};
    float* vz[2] = {nullptr, nullptr};
    float* density[2] = {nullptr, nullptr};

    float* pressure = nullptr;   // persistent (CG warm start)
    float* divergence = nullptr;
    unsigned char* solid = nullptr;
    int* sprayCount = nullptr;
    float* spraySum = nullptr;   // 3 floats per cell

    int vActive = 0;
    int dActive = 0;

    // Pressure solver
    bool cgSingleBlock = false;  // whole solve in one block (fast path)
    int cgMaxBlocks = 0;         // fallback: number of block-reduce slots
    float* cgP = nullptr;
    float* cgR = nullptr;
    float* cgZ = nullptr;
    float* cgAp = nullptr;
    float* cgPartA = nullptr;    // per-block dot(z, Ap) partials
    float* cgPartB = nullptr;    // per-block dot(r, r) partials
    float* cgScalars = nullptr;  // [0]=rnorm2 [1]=bnorm2 [2]=alpha [3]=beta [4]=done
};

inline __device__ int cellIndex(int i, int j, int k, int nx, int ny) {
    return i + nx * (j + ny * k);
}

// World-space center of cell (i, j, k).
inline __device__ float3 gridCenter(int i, int j, int k, int nx, int ny, float h) {
    (void)nx;
    (void)ny;
    return make_float3((i + 0.5f) * h, (j + 0.5f) * h, (k + 0.5f) * h);
}

// Trilinear sample of a MAC field with clamped edges, matching the CPU
// semantics: g = x/h - offset clamped to [0, n-1] per axis.
inline __device__ float macSample(const float* f, int nx, int ny, int nz, float3 offset,
                                  float h, float3 x) {
    float3 g;
    g.x = x.x / h - offset.x;
    g.y = x.y / h - offset.y;
    g.z = x.z / h - offset.z;
    g.x = fminf(fmaxf(g.x, 0.0f), static_cast<float>(nx - 1));
    g.y = fminf(fmaxf(g.y, 0.0f), static_cast<float>(ny - 1));
    g.z = fminf(fmaxf(g.z, 0.0f), static_cast<float>(nz - 1));
    int i0 = static_cast<int>(g.x);
    int j0 = static_cast<int>(g.y);
    int k0 = static_cast<int>(g.z);
    int i1 = min(i0 + 1, nx - 1);
    int j1 = min(j0 + 1, ny - 1);
    int k1 = min(k0 + 1, nz - 1);
    float fx = g.x - static_cast<float>(i0);
    float fy = g.y - static_cast<float>(j0);
    float fz = g.z - static_cast<float>(k0);

    float v000 = f[cellIndex(i0, j0, k0, nx, ny)];
    float v100 = f[cellIndex(i1, j0, k0, nx, ny)];
    float v010 = f[cellIndex(i0, j1, k0, nx, ny)];
    float v110 = f[cellIndex(i1, j1, k0, nx, ny)];
    float v001 = f[cellIndex(i0, j0, k1, nx, ny)];
    float v101 = f[cellIndex(i1, j0, k1, nx, ny)];
    float v011 = f[cellIndex(i0, j1, k1, nx, ny)];
    float v111 = f[cellIndex(i1, j1, k1, nx, ny)];

    float v00 = v000 + (v100 - v000) * fx;
    float v01 = v010 + (v110 - v010) * fx;
    float v10 = v001 + (v101 - v001) * fx;
    float v11 = v011 + (v111 - v011) * fx;
    float v0 = v00 + (v01 - v00) * fy;
    float v1 = v10 + (v11 - v10) * fy;
    return v0 + (v1 - v0) * fz;
}

// MAC cell classification.
enum class Cell : int { Fluid = 0, Solid = 1, Outflow = 2 };

// Cell class at (i, j, k) against an explicit solid mask (lets device code
// use either the global mask or a shared-memory copy).
inline __device__ int cellClassAt(const unsigned char* solid, int nx, int ny, int nz, int i,
                                  int j, int k) {
    if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) {
        return solid[cellIndex(i, j, k, nx, ny)] != 0 ? 1 : 0;
    }
    if (j < 0) return 1;
    if (nz == 1 && (k < 0 || k >= nz)) return 1;
    return 2;
}

inline __device__ int cellClassAt(const unsigned char* solid, const GridDeviceState& g,
                                  int i, int j, int k) {
    return cellClassAt(solid, g.nx, g.ny, g.nz, i, j, k);
}

inline __device__ int macCellType(const GridDeviceState& g, int i, int j, int k) {
    return cellClassAt(g.solid, g, i, j, k);
}

// Staggered-grid velocity sample at a world position.
inline __device__ float3 gridSampleVelocity(const GridDeviceState& g, float3 x) {
    float ux = macSample(g.vx[g.vActive], g.nx + 1, g.ny, g.nz, make_float3(0.0f, 0.5f, 0.5f),
                         g.h, x);
    float uy = macSample(g.vy[g.vActive], g.nx, g.ny + 1, g.nz, make_float3(0.5f, 0.0f, 0.5f),
                         g.h, x);
    float uz = macSample(g.vz[g.vActive], g.nx, g.ny, g.nz + 1, make_float3(0.5f, 0.5f, 0.0f),
                         g.h, x);
    return make_float3(ux, uy, uz);
}

// ---------------------------------------------------------------------------
// Face enumeration helpers. A face with Axis = 0 (x-faces) is indexed
// (i, j, k) and sits between low cell (i-1, j, k) and high cell (i, j, k);
// y/z faces analogous. faceDims/faceOffset give the array shape and the
// staggered offset of that axis.
// ---------------------------------------------------------------------------
template <int Axis>
inline __device__ int3 faceDims(const GridDeviceState& g) {
    if (Axis == 0) return make_int3(g.nx + 1, g.ny, g.nz);
    if (Axis == 1) return make_int3(g.nx, g.ny + 1, g.nz);
    return make_int3(g.nx, g.ny, g.nz + 1);
}

template <int Axis>
inline __device__ float3 faceOffset() {
    if (Axis == 0) return make_float3(0.0f, 0.5f, 0.5f);
    if (Axis == 1) return make_float3(0.5f, 0.0f, 0.5f);
    return make_float3(0.5f, 0.5f, 0.0f);
}

template <int Axis>
inline __device__ int faceIndex(int i, int j, int k, const GridDeviceState& g) {
    int3 d = faceDims<Axis>(g);
    return i + d.x * (j + d.y * k);
}

// World position of face (i, j, k) on the given axis.
template <int Axis>
inline __device__ float3 facePosition(int i, int j, int k, float h) {
    if (Axis == 0) return make_float3(i * h, (j + 0.5f) * h, (k + 0.5f) * h);
    if (Axis == 1) return make_float3((i + 0.5f) * h, j * h, (k + 0.5f) * h);
    return make_float3((i + 0.5f) * h, (j + 0.5f) * h, k * h);
}

// Low/high cell coordinates adjacent to face (i, j, k).
template <int Axis>
inline __device__ void faceCells(int i, int j, int k, int3& lo, int3& hi) {
    if (Axis == 0) {
        lo = make_int3(i - 1, j, k);
        hi = make_int3(i, j, k);
    } else if (Axis == 1) {
        lo = make_int3(i, j - 1, k);
        hi = make_int3(i, j, k);
    } else {
        lo = make_int3(i, j, k - 1);
        hi = make_int3(i, j, k);
    }
}

// Number of faces along the given axis.
template <int Axis>
inline __device__ int faceCount(const GridDeviceState& g) {
    int3 d = faceDims<Axis>(g);
    return d.x * d.y * d.z;
}

// ---------------------------------------------------------------------------
// Block reduction (warp shfl + shared), works for any blockDim.x <= 1024.
// ---------------------------------------------------------------------------
inline __device__ float blockReduceSum(float v, float* red, int nthreads) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const int warps = (nthreads + 31) >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < warps) ? red[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

} // namespace waterfall::cuda
