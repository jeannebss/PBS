#include "GridKernels.cuh"

#include <cmath>

#include "SceneSDF.cuh"

namespace waterfall::cuda {

namespace {

constexpr int kGridBlockSize = 256;
constexpr int kCGMaxIterations = 200;
constexpr float kCGTolerance = 1e-5f;

inline dim3 gridDimFor(int n) {
    return dim3((n + kGridBlockSize - 1) / kGridBlockSize, 1, 1);
}

// (A p)_c for cell c, reading the solid mask and p through pointers.
// A_cc = number of non-solid neighbors (Outflow counts, p = 0 Neumann),
// A_cn = -1 for fluid neighbors. Mirrors the CPU sparse matrix exactly.
inline __device__ float cgMatVecCell(int nx, int ny, int nz, const unsigned char* sol,
                                     const float* p, int c) {
    const int nxy = nx * ny;
    const int i = c % nx;
    const int j = (c / nx) % ny;
    const int k = c / nxy;
    int N = 0;
    float sum = 0.0f;
    {
        const int t = cellClassAt(sol, nx, ny, nz, i - 1, j, k);
        if (t == 0) {
            N++;
            sum += p[c - 1];
        } else if (t == 2) {
            N++;
        }
    }
    {
        const int t = cellClassAt(sol, nx, ny, nz, i + 1, j, k);
        if (t == 0) {
            N++;
            sum += p[c + 1];
        } else if (t == 2) {
            N++;
        }
    }
    {
        const int t = cellClassAt(sol, nx, ny, nz, i, j - 1, k);
        if (t == 0) {
            N++;
            sum += p[c - nx];
        } else if (t == 2) {
            N++;
        }
    }
    {
        const int t = cellClassAt(sol, nx, ny, nz, i, j + 1, k);
        if (t == 0) {
            N++;
            sum += p[c + nx];
        } else if (t == 2) {
            N++;
        }
    }
    {
        const int t = cellClassAt(sol, nx, ny, nz, i, j, k - 1);
        if (t == 0) {
            N++;
            sum += p[c - nxy];
        } else if (t == 2) {
            N++;
        }
    }
    {
        const int t = cellClassAt(sol, nx, ny, nz, i, j, k + 1);
        if (t == 0) {
            N++;
            sum += p[c + nxy];
        } else if (t == 2) {
            N++;
        }
    }
    if (N == 0) N = 1; // isolated fluid cell (CPU: max(N, 1))
    return N * p[c] - sum;
}

// ---------------------------------------------------------------------------
// Conjugate gradient pressure solve, single block, full loop in-kernel.
// UseShared = true:  all state in dynamic shared memory (fast path, <= 2200
//                    cells, needs <= 48 KB default shared).
// UseShared = false: state in the global CG scratch arrays (robust fallback
//                    for arbitrarily large grids; same single-block loop).
// ---------------------------------------------------------------------------
struct CGProblem {
    const unsigned char* solid;
    float* pressure;      // warm start in, solution out
    const float* divergence;
    float* gp;
    float* gr;
    float* gz;
    float* gap;
    float scale;          // rhoAir * h^2 / dt  (b = -scale * div)
    int nx;
    int ny;
    int nz;
    int total;
};

template <bool UseShared>
__global__ void cgSolveKernel(CGProblem prob) {
    const int total = prob.total;
    float* p;
    float* r;
    float* z;
    float* Ap;
    const unsigned char* sol;
    float* red;
    if (UseShared) {
        extern __shared__ char shmemRaw[];
        p = reinterpret_cast<float*>(shmemRaw);
        r = p + total;
        z = r + total;
        Ap = z + total;
        // Pad the uchar mask up to a 4-byte boundary so red[] stays aligned
        // (red's byte offset is 17*total; the +3 bytes in the launcher's
        // shmem size cover the alignment slack).
        char* solc = reinterpret_cast<char*>(Ap + total);
        sol = reinterpret_cast<unsigned char*>(reinterpret_cast<size_t>(solc) & ~static_cast<size_t>(3));
        red = reinterpret_cast<float*>(reinterpret_cast<size_t>(sol + total) & ~static_cast<size_t>(3));
    } else {
        p = prob.gp;
        r = prob.gr;
        z = prob.gz;
        Ap = prob.gap;
        sol = prob.solid;
        __shared__ float redLocal[32];
        red = redLocal;
    }

    const float tol2 = kCGTolerance * kCGTolerance;
    const float tiny = 1e-30f;

    // --- initialization: warm start, r = b, z = 0, bnorm2 ---
    {
        float acc = 0.0f;
        for (int c = threadIdx.x; c < total; c += blockDim.x) {
            const bool s = sol[c] != 0;
            p[c] = s ? 0.0f : prob.pressure[c];
            r[c] = s ? 0.0f : -prob.scale * prob.divergence[c];
            z[c] = 0.0f;
            Ap[c] = 0.0f;
            const float bv = r[c];
            acc += bv * bv;
        }
        const float bnorm2 = blockReduceSum(acc, red, blockDim.x);
        __syncthreads();
        // warm-start residual r = b - A p
        float racc = 0.0f;
        for (int c = threadIdx.x; c < total; c += blockDim.x) {
            if (sol[c] != 0) continue;
            const float ap = cgMatVecCell(prob.nx, prob.ny, prob.nz, sol, p, c);
            Ap[c] = ap;
            const float bv = -prob.scale * prob.divergence[c];
            const float rn = bv - ap;
            r[c] = rn;
            z[c] = rn;
            racc += rn * rn;
        }
        float rnorm2 = blockReduceSum(racc, red, blockDim.x);
        __syncthreads();
        // if b == 0 the system is already solved
        if (bnorm2 <= tiny) return;
        float rnorm2prev = rnorm2;
        for (int iter = 0; iter < kCGMaxIterations; ++iter) {
            if (rnorm2 <= tol2 * bnorm2 || rnorm2 <= tiny) break;
            // Az = A z (fresh mat-vec; p has changed since the last one)
            for (int c = threadIdx.x; c < total; c += blockDim.x) {
                Ap[c] = (sol[c] != 0) ? 0.0f : cgMatVecCell(prob.nx, prob.ny, prob.nz, sol, z, c);
            }
            __syncthreads();
            float zacc = 0.0f;
            for (int c = threadIdx.x; c < total; c += blockDim.x) {
                zacc += z[c] * Ap[c];
            }
            const float dotZA = blockReduceSum(zacc, red, blockDim.x);
            if (dotZA <= tiny) break;
            const float alpha = rnorm2 / dotZA;
            float upacc = 0.0f;
            for (int c = threadIdx.x; c < total; c += blockDim.x) {
                if (sol[c] != 0) continue;
                p[c] += alpha * z[c];
                const float bv = -prob.scale * prob.divergence[c];
                const float rn = r[c] + alpha * (bv - Ap[c]);
                r[c] = rn;
                upacc += rn * rn;
            }
            rnorm2 = blockReduceSum(upacc, red, blockDim.x);
            const float beta = (rnorm2prev > tiny) ? rnorm2 / rnorm2prev : 0.0f;
            rnorm2prev = rnorm2;
            for (int c = threadIdx.x; c < total; c += blockDim.x) {
                if (sol[c] != 0) continue;
                z[c] = r[c] + beta * z[c];
            }
            __syncthreads();
        }
    }

    for (int c = threadIdx.x; c < total; c += blockDim.x) {
        prob.pressure[c] = p[c];
    }
}

} // namespace

__global__ void gridSolidFromSdfKernel(GridDeviceState g, const Scene& S) {
    const int c = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (c >= g.nCells) return;
    const int i = c % g.nx;
    const int j = (c / g.nx) % g.ny;
    const int k = c / (g.nx * g.ny);
    const float3 X = gridCenter(i, j, k, g.nx, g.ny, g.h);
    g.solid[c] = sceneSdf(S, X.x, X.y) < 0.0f ? 1 : 0;
}

__global__ void gridSplatSprayKernel(GridDeviceState g, const SplatSource& s) {
    const int i = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (i >= *s.count) return;
    const float3 p = s.x[i];
    const float gx = p.x / g.h;
    const float gy = p.y / g.h;
    const float gz = p.z / g.h;
    if (gx < 0.0f || gx >= static_cast<float>(g.nx)) return;
    if (gy < 0.0f || gy >= static_cast<float>(g.ny)) return;
    if (gz < 0.0f || gz >= static_cast<float>(g.nz)) return;
    const int c = cellIndex(static_cast<int>(gx), static_cast<int>(gy), static_cast<int>(gz),
                            g.nx, g.ny);
    atomicAdd(&g.sprayCount[c], 1);
    atomicAdd(&g.spraySum[c * 3 + 0], s.v[i].x);
    atomicAdd(&g.spraySum[c * 3 + 1], s.v[i].y);
    atomicAdd(&g.spraySum[c * 3 + 2], s.v[i].z);
}

__global__ void gridApplySourcesDensityKernel(GridDeviceState g, const Params& P) {
    const int c = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (c >= g.nCells) return;
    if (g.solid[c] != 0) return;
    const float src = P.beta * static_cast<float>(g.sprayCount[c]);
    if (src > g.density[g.dActive][c]) g.density[g.dActive][c] = src;
}

template <int Axis>
__global__ void gridApplySourcesFaceKernel(GridDeviceState g, const Params& P) {
    (void)P;
    const int3 d = faceDims<Axis>(g);
    const int nf = d.x * d.y * d.z;
    const int i = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (i >= nf) return;
    const int k = i / (d.x * d.y);
    const int j = (i / d.x) % d.y;
    const int ii = i % d.x;
    float* f = (Axis == 0) ? g.vx[g.vActive] : (Axis == 1) ? g.vy[g.vActive] : g.vz[g.vActive];
    int3 lo;
    int3 hi;
    faceCells<Axis>(ii, j, k, lo, hi);
    int n = 0;
    float sum = 0.0f;
    {
        const int t = macCellType(g, lo.x, lo.y, lo.z);
        if (t == 0) {
            n++;
            sum += g.spraySum[cellIndex(lo.x, lo.y, lo.z, g.nx, g.ny) * 3 + Axis];
        }
    }
    {
        const int t = macCellType(g, hi.x, hi.y, hi.z);
        if (t == 0) {
            n++;
            sum += g.spraySum[cellIndex(hi.x, hi.y, hi.z, g.nx, g.ny) * 3 + Axis];
        }
    }
    if (n > 0) f[faceIndex<Axis>(ii, j, k, g)] = sum / static_cast<float>(n); // a = 1
}

__global__ void gridAddForcesKernel(GridDeviceState g, const Params& P) {
    const int nxy = g.nx * (g.ny + 1);
    const int nf = nxy * g.nz;
    const int i = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (i >= nf) return;
    const int k = i / nxy;
    const int j = (i / g.nx) % (g.ny + 1);
    const int ii = i % g.nx;
    float dl = 0.0f;
    float dh = 0.0f;
    if (macCellType(g, ii, j - 1, k) == 0) {
        dl = g.density[g.dActive][cellIndex(ii, j - 1, k, g.nx, g.ny)];
    }
    if (macCellType(g, ii, j, k) == 0) {
        dh = g.density[g.dActive][cellIndex(ii, j, k, g.nx, g.ny)];
    }
    g.vy[g.vActive][i] += P.dt * P.cloudBuoyancy * 0.5f * (dl + dh);
}

template <int Axis>
__global__ void gridEnforceBoundaryKernel(GridDeviceState g) {
    const int3 d = faceDims<Axis>(g);
    const int nf = d.x * d.y * d.z;
    const int i = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (i >= nf) return;
    const int k = i / (d.x * d.y);
    const int j = (i / d.x) % d.y;
    const int ii = i % d.x;
    int3 lo;
    int3 hi;
    faceCells<Axis>(ii, j, k, lo, hi);
    if (macCellType(g, lo.x, lo.y, lo.z) == 1 || macCellType(g, hi.x, hi.y, hi.z) == 1) {
        float* f = (Axis == 0) ? g.vx[g.vActive] : (Axis == 1) ? g.vy[g.vActive] : g.vz[g.vActive];
        f[faceIndex<Axis>(ii, j, k, g)] = 0.0f;
    }
}

template <int Axis>
__global__ void gridAdvectVelocityKernel(GridDeviceState g, const Params& P) {
    const int3 d = faceDims<Axis>(g);
    const int nf = d.x * d.y * d.z;
    const int i = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (i >= nf) return;
    const int k = i / (d.x * d.y);
    const int j = (i / d.x) % d.y;
    const int ii = i % d.x;
    const float3 X = facePosition<Axis>(ii, j, k, g.h);
    const float3 vel = gridSampleVelocity(g, X);
    float3 from;
    from.x = X.x - P.dt * vel.x;
    from.y = X.y - P.dt * vel.y;
    from.z = X.z - P.dt * vel.z;
    const float3 off = faceOffset<Axis>();
    const float* src = (Axis == 0) ? g.vx[g.vActive] : (Axis == 1) ? g.vy[g.vActive]
                                                                      : g.vz[g.vActive];
    float* dst = (Axis == 0) ? g.vx[1 - g.vActive] : (Axis == 1) ? g.vy[1 - g.vActive]
                                                                 : g.vz[1 - g.vActive];
    dst[faceIndex<Axis>(ii, j, k, g)] = macSample(src, d.x, d.y, d.z, off, g.h, from);
}

__global__ void gridAdvectDensityKernel(GridDeviceState g, const Params& P) {
    const int c = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (c >= g.nCells) return;
    float* dst = g.density[1 - g.dActive];
    if (g.solid[c] != 0) {
        dst[c] = 0.0f;
        return;
    }
    const int nxny = g.nx * g.ny;
    const int i = c % g.nx;
    const int j = (c / g.nx) % g.ny;
    const int k = c / nxny;
    const float3 X = gridCenter(i, j, k, g.nx, g.ny, g.h);
    const float3 vel = gridSampleVelocity(g, X);
    float3 from;
    from.x = X.x - P.dt * vel.x;
    from.y = X.y - P.dt * vel.y;
    from.z = X.z - P.dt * vel.z;
    float val = 0.0f;
    if (from.x >= 0.0f && from.x <= g.nx * g.h && from.y >= 0.0f && from.y <= g.ny * g.h &&
        from.z >= 0.0f && from.z <= g.nz * g.h) {
        val = macSample(g.density[g.dActive], g.nx, g.ny, g.nz, make_float3(0.5f, 0.5f, 0.5f), g.h,
                        from);
    }
    dst[c] = val * expf(-P.dt / P.cloudLifetime);
}

__global__ void gridComputeDivergenceKernel(GridDeviceState g, const Params& P) {
    (void)P;
    const int c = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (c >= g.nCells) return;
    if (g.solid[c] != 0) {
        g.divergence[c] = 0.0f;
        return;
    }
    const int nxny = g.nx * g.ny;
    const int i = c % g.nx;
    const int j = (c / g.nx) % g.ny;
    const int k = c / nxny;
    const float* vx = g.vx[g.vActive];
    const float* vy = g.vy[g.vActive];
    const float* vz = g.vz[g.vActive];
    const int nxp = g.nx + 1; // x-face stride: (nx+1) x ny x nz
    const int nyp = g.ny + 1; // y-face stride: nx x (ny+1) x nz
    const float du = vx[(i + 1) + nxp * (j + g.ny * k)] - vx[i + nxp * (j + g.ny * k)];
    const float dv = vy[i + g.nx * ((j + 1) + nyp * k)] - vy[i + g.nx * (j + nyp * k)];
    const float dw = vz[i + g.nx * (j + g.ny * (k + 1))] - vz[i + g.nx * (j + g.ny * k)];
    g.divergence[c] = (du + dv + dw) / g.h;
}

template <int Axis>
__global__ void gridSubtractGradientKernel(GridDeviceState g, const Params& P) {
    const int3 d = faceDims<Axis>(g);
    const int nf = d.x * d.y * d.z;
    const int i = blockIdx.x * kGridBlockSize + threadIdx.x;
    if (i >= nf) return;
    const int k = i / (d.x * d.y);
    const int j = (i / d.x) % d.y;
    const int ii = i % d.x;
    int3 lo;
    int3 hi;
    faceCells<Axis>(ii, j, k, lo, hi);
    float pl = 0.0f;
    float ph = 0.0f;
    if (macCellType(g, lo.x, lo.y, lo.z) == 0) {
        pl = g.pressure[cellIndex(lo.x, lo.y, lo.z, g.nx, g.ny)];
    }
    if (macCellType(g, hi.x, hi.y, hi.z) == 0) {
        ph = g.pressure[cellIndex(hi.x, hi.y, hi.z, g.nx, g.ny)];
    }
    float* f = (Axis == 0) ? g.vx[g.vActive] : (Axis == 1) ? g.vy[g.vActive] : g.vz[g.vActive];
    f[faceIndex<Axis>(ii, j, k, g)] -= (P.dt / (P.rhoAir * g.h)) * (ph - pl);
}

void gridRebuildSolids(cudaStream_t stream, const GridDeviceState& g, const Scene& S) {
    gridSolidFromSdfKernel<<<gridDimFor(g.nCells), kGridBlockSize, 0, stream>>>(g, S);
}

void gridSolvePressure(cudaStream_t stream, const GridDeviceState& g, const Params& P) {
    CGProblem prob;
    prob.solid = g.solid;
    prob.pressure = g.pressure;
    prob.divergence = g.divergence;
    prob.gp = g.cgP;
    prob.gr = g.cgR;
    prob.gz = g.cgZ;
    prob.gap = g.cgAp;
    prob.scale = P.rhoAir * g.h * g.h / P.dt;
    prob.nx = g.nx;
    prob.ny = g.ny;
    prob.nz = g.nz;
    prob.total = g.nCells;
    if (g.cgSingleBlock) {
        const int threads = min(1024, max(32, g.nCells));
        // p/r/z/Ap (4 floats) + solid mask (1 byte, padded to 4) + red[32]
        const size_t shmem = static_cast<size_t>(g.nCells) * (5 * 4) + 32 * 4 + 3;
        cgSolveKernel<true><<<1, threads, shmem, stream>>>(prob);
    } else {
        cgSolveKernel<false><<<1, 1024, 0, stream>>>(prob);
    }
}

void gridStep(cudaStream_t stream, const GridDeviceState& g, const SplatSource& spray,
              const Params& P, int sprayCapacity) {
    // Local copy: after the velocity advection the advected field becomes
    // "active" for the remaining phases (matches the CPU in-place swap).
    // The caller performs the single flip of both vActive and dActive.
    GridDeviceState st = g;

    // clear sources + splat
    cudaMemsetAsync(st.sprayCount, 0, static_cast<size_t>(st.nCells) * sizeof(int), stream);
    cudaMemsetAsync(st.spraySum, 0, static_cast<size_t>(st.nCells) * 3 * sizeof(float), stream);
    {
        const dim3 grid(gridDimFor(sprayCapacity).x, 1, 1);
        gridSplatSprayKernel<<<grid, kGridBlockSize, 0, stream>>>(st, spray);
    }
    gridApplySourcesDensityKernel<<<gridDimFor(st.nCells), kGridBlockSize, 0, stream>>>(st, P);
    const int nf0 = (st.nx + 1) * st.ny * st.nz;
    const int nf1 = st.nx * (st.ny + 1) * st.nz;
    const int nf2 = st.nx * st.ny * (st.nz + 1);
    gridApplySourcesFaceKernel<0><<<gridDimFor(nf0), kGridBlockSize, 0, stream>>>(st, P);
    gridApplySourcesFaceKernel<1><<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st, P);
    gridApplySourcesFaceKernel<2><<<gridDimFor(nf2), kGridBlockSize, 0, stream>>>(st, P);
    gridAddForcesKernel<<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st, P);

    gridEnforceBoundaryKernel<0><<<gridDimFor(nf0), kGridBlockSize, 0, stream>>>(st);
    gridEnforceBoundaryKernel<1><<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st);
    gridEnforceBoundaryKernel<2><<<gridDimFor(nf2), kGridBlockSize, 0, stream>>>(st);

    gridAdvectVelocityKernel<0><<<gridDimFor(nf0), kGridBlockSize, 0, stream>>>(st, P);
    gridAdvectVelocityKernel<1><<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st, P);
    gridAdvectVelocityKernel<2><<<gridDimFor(nf2), kGridBlockSize, 0, stream>>>(st, P);
    st.vActive ^= 1; // subsequent phases see the advected velocity

    gridEnforceBoundaryKernel<0><<<gridDimFor(nf0), kGridBlockSize, 0, stream>>>(st);
    gridEnforceBoundaryKernel<1><<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st);
    gridEnforceBoundaryKernel<2><<<gridDimFor(nf2), kGridBlockSize, 0, stream>>>(st);

    gridComputeDivergenceKernel<<<gridDimFor(st.nCells), kGridBlockSize, 0, stream>>>(st, P);
    gridSolvePressure(stream, st, P);
    gridSubtractGradientKernel<0><<<gridDimFor(nf0), kGridBlockSize, 0, stream>>>(st, P);
    gridSubtractGradientKernel<1><<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st, P);
    gridSubtractGradientKernel<2><<<gridDimFor(nf2), kGridBlockSize, 0, stream>>>(st, P);

    gridEnforceBoundaryKernel<0><<<gridDimFor(nf0), kGridBlockSize, 0, stream>>>(st);
    gridEnforceBoundaryKernel<1><<<gridDimFor(nf1), kGridBlockSize, 0, stream>>>(st);
    gridEnforceBoundaryKernel<2><<<gridDimFor(nf2), kGridBlockSize, 0, stream>>>(st);

    gridAdvectDensityKernel<<<gridDimFor(st.nCells), kGridBlockSize, 0, stream>>>(st, P);
}

} // namespace waterfall::cuda
