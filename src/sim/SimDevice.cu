// CUDA implementation of SimDevice: all particle and grid state lives on the
// device, every simulation stage is a kernel launch on the GpuContext stream.
// The only host traffic is a 16-byte count fetch in view().

#include "sim/SimDevice.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

#include "gpu_context/GpuContext.h"
#include "sim/cuda/CompactKernels.cuh"
#include "sim/cuda/GridKernels.cuh"
#include "sim/cuda/InjectorKernels.cuh"
#include "sim/cuda/SPHKernels.cuh"
#include "sim/cuda/SprayKernels.cuh"

namespace waterfall {

namespace {

constexpr int kWaterCapacity = 2048;
constexpr int kSprayCapacity = 32768;
constexpr int kBlockSize = 256;
// Single-block CG fast path: dynamic shared memory must stay under the 48 KB
// default (20 bytes/cell + 131 B -> 2200 cells = 44.1 KB).
constexpr int kCGSingleBlockMaxCells = 2200;

// The tiny device-side state blob. This is the ONLY data ever copied back to
// the host (view() fetches these two counts for the renderer).
struct SimScalars {
    int waterCount = 0;
    int sprayCount = 0;
    float clock = 0.0f;
    int compactOldCount = 0;
};

template <typename T>
bool deviceAlloc(T*& ptr, size_t elements, const char* what, cudaStream_t stream) {
    (void)stream;
    if (elements == 0) {
        ptr = nullptr;
        return true;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&ptr), elements * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "Waterfall: cudaMalloc failed for %s (%zu elements)\n", what,
                     elements);
        return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------

struct SimDevice::Impl {
    cudaStream_t stream = nullptr;
    const Scene scene;

    SimScalars* scalars = nullptr;

    cuda::WaterBuffers water{};
    cuda::SprayBuffers spray{};
    int wActive = 0;
    int sActive = 0;

    unsigned char* keepWater = nullptr;
    unsigned char* keepSpray = nullptr;
    int* scanTemp = nullptr;        // capacity ints (spray-sized)
    int* scanBlockTotals = nullptr; // ceil(cap/256) ints
    int* scanBlockPrefix = nullptr; // ceil(cap/256) ints

    cuda::GridDeviceState grid{};

    explicit Impl(const Scene& s) : scene(s) {}

    ~Impl() {
        if (scalars) cudaFree(scalars);
        for (int s = 0; s < 2; ++s) {
            if (water.x[s]) cudaFree(water.x[s]);
            if (water.v[s]) cudaFree(water.v[s]);
            if (water.a[s]) cudaFree(water.a[s]);
            if (water.rho[s]) cudaFree(water.rho[s]);
            if (water.pres[s]) cudaFree(water.pres[s]);
            if (water.type[s]) cudaFree(water.type[s]);
            if (spray.x[s]) cudaFree(spray.x[s]);
            if (spray.v[s]) cudaFree(spray.v[s]);
            if (spray.age[s]) cudaFree(spray.age[s]);
        }
        if (keepWater) cudaFree(keepWater);
        if (keepSpray) cudaFree(keepSpray);
        if (scanTemp) cudaFree(scanTemp);
        if (scanBlockTotals) cudaFree(scanBlockTotals);
        if (scanBlockPrefix) cudaFree(scanBlockPrefix);
        freeGrid();
    }

    void freeGrid() {
        cuda::GridDeviceState g = grid;
        grid = cuda::GridDeviceState{};
        for (int s = 0; s < 2; ++s) {
            if (g.vx[s]) cudaFree(g.vx[s]);
            if (g.vy[s]) cudaFree(g.vy[s]);
            if (g.vz[s]) cudaFree(g.vz[s]);
            if (g.density[s]) cudaFree(g.density[s]);
        }
        if (g.pressure) cudaFree(g.pressure);
        if (g.divergence) cudaFree(g.divergence);
        if (g.solid) cudaFree(g.solid);
        if (g.sprayCount) cudaFree(g.sprayCount);
        if (g.spraySum) cudaFree(g.spraySum);
        if (g.cgP) cudaFree(g.cgP);
        if (g.cgR) cudaFree(g.cgR);
        if (g.cgZ) cudaFree(g.cgZ);
        if (g.cgAp) cudaFree(g.cgAp);
    }

    // (Re)build the grid arrays when the topology changed.
    bool ensureGrid(const Params& P) {
        if (grid.nCells != 0 && grid.nx == P.nx && grid.ny == P.ny && grid.nz == P.nz &&
            grid.h == P.gridH) {
            return true;
        }
        freeGrid();
        cuda::GridDeviceState g;
        g.nx = P.nx;
        g.ny = P.ny;
        g.nz = P.nz;
        g.h = P.gridH;
        g.nCells = P.nx * P.ny * P.nz;
        const int nxf = (P.nx + 1) * P.ny * P.nz;
        const int nyf = P.nx * (P.ny + 1) * P.nz;
        const int nzf = P.nx * P.ny * (P.nz + 1);
        bool ok = true;
        for (int s = 0; s < 2 && ok; ++s) {
            ok = deviceAlloc(g.vx[s], nxf, "grid.vx", stream) &&
                 deviceAlloc(g.vy[s], nyf, "grid.vy", stream) &&
                 deviceAlloc(g.vz[s], nzf, "grid.vz", stream) &&
                 deviceAlloc(g.density[s], g.nCells, "grid.density", stream);
        }
        ok = ok && deviceAlloc(g.pressure, g.nCells, "grid.pressure", stream) &&
             deviceAlloc(g.divergence, g.nCells, "grid.divergence", stream) &&
             deviceAlloc(g.solid, g.nCells, "grid.solid", stream) &&
             deviceAlloc(g.sprayCount, g.nCells, "grid.sprayCount", stream) &&
             deviceAlloc(g.spraySum, static_cast<size_t>(g.nCells) * 3, "grid.spraySum",
                         stream) &&
             deviceAlloc(g.cgP, g.nCells, "grid.cgP", stream) &&
             deviceAlloc(g.cgR, g.nCells, "grid.cgR", stream) &&
             deviceAlloc(g.cgZ, g.nCells, "grid.cgZ", stream) &&
             deviceAlloc(g.cgAp, g.nCells, "grid.cgAp", stream);
        if (!ok) return false;
        g.cgSingleBlock = g.nCells <= kCGSingleBlockMaxCells;
        g.cgMaxBlocks = (g.nCells + kBlockSize - 1) / kBlockSize;
        grid = g;
        return true;
    }
};

// ---------------------------------------------------------------------------
// SimDevice
// ---------------------------------------------------------------------------

SimDevice::SimDevice(gpu_context::GpuContext& gpu, const Scene& scene) {
    int nDev = 0;
    if (cudaGetDeviceCount(&nDev) != cudaSuccess || nDev <= 0 || gpu.stream() == nullptr) {
        return;
    }
    m_impl = std::make_unique<Impl>(scene);
    m_impl->stream = static_cast<cudaStream_t>(gpu.stream());
    cudaStream_t st = m_impl->stream;
    bool ok = true;
    ok = ok && deviceAlloc(m_impl->scalars, 1, "scalars", st);
    for (int s = 0; s < 2 && ok; ++s) {
        ok = ok && deviceAlloc(m_impl->water.x[s], kWaterCapacity, "water.x", st) &&
               deviceAlloc(m_impl->water.v[s], kWaterCapacity, "water.v", st) &&
               deviceAlloc(m_impl->water.a[s], kWaterCapacity, "water.a", st) &&
               deviceAlloc(m_impl->water.rho[s], kWaterCapacity, "water.rho", st) &&
               deviceAlloc(m_impl->water.pres[s], kWaterCapacity, "water.pres", st) &&
               deviceAlloc(m_impl->water.type[s], kWaterCapacity, "water.type", st) &&
               deviceAlloc(m_impl->spray.x[s], kSprayCapacity, "spray.x", st) &&
               deviceAlloc(m_impl->spray.v[s], kSprayCapacity, "spray.v", st) &&
               deviceAlloc(m_impl->spray.age[s], kSprayCapacity, "spray.age", st);
    }
    ok = ok && deviceAlloc(m_impl->keepWater, kWaterCapacity, "keepWater", st) &&
           deviceAlloc(m_impl->keepSpray, kSprayCapacity, "keepSpray", st) &&
           deviceAlloc(m_impl->scanTemp, kSprayCapacity, "scanTemp", st) &&
           deviceAlloc(m_impl->scanBlockTotals, (kSprayCapacity + kBlockSize - 1) / kBlockSize,
                       "scanBlockTotals", st) &&
           deviceAlloc(m_impl->scanBlockPrefix, (kSprayCapacity + kBlockSize - 1) / kBlockSize,
                       "scanBlockPrefix", st);
    if (!ok) {
        m_impl.reset();
        return;
    }
    m_available = true;
}

SimDevice::~SimDevice() = default;

void SimDevice::reset(const Params& P) {
    if (!m_available) return;
    auto& I = *m_impl;
    cudaStream_t st = I.stream;
    if (!I.ensureGrid(P)) return;

    I.wActive = 0;
    I.sActive = 0;
    I.grid.vActive = 0;
    I.grid.dActive = 0;

    cudaMemsetAsync(I.scalars, 0, sizeof(SimScalars), st);
    for (int s = 0; s < 2; ++s) {
        const int nxf = (P.nx + 1) * P.ny * P.nz;
        const int nyf = P.nx * (P.ny + 1) * P.nz;
        const int nzf = P.nx * P.ny * (P.nz + 1);
        cudaMemsetAsync(I.grid.vx[s], 0, static_cast<size_t>(nxf) * sizeof(float), st);
        cudaMemsetAsync(I.grid.vy[s], 0, static_cast<size_t>(nyf) * sizeof(float), st);
        cudaMemsetAsync(I.grid.vz[s], 0, static_cast<size_t>(nzf) * sizeof(float), st);
        cudaMemsetAsync(I.grid.density[s], 0, static_cast<size_t>(I.grid.nCells) * sizeof(float),
                        st);
    }
    cudaMemsetAsync(I.grid.pressure, 0, static_cast<size_t>(I.grid.nCells) * sizeof(float), st);
    cudaMemsetAsync(I.grid.divergence, 0, static_cast<size_t>(I.grid.nCells) * sizeof(float), st);
    cudaMemsetAsync(I.grid.solid, 0, static_cast<size_t>(I.grid.nCells) * sizeof(unsigned char),
                    st);
    cudaMemsetAsync(I.grid.sprayCount, 0, static_cast<size_t>(I.grid.nCells) * sizeof(int), st);
    cudaMemsetAsync(I.grid.spraySum, 0, static_cast<size_t>(I.grid.nCells) * 3 * sizeof(float),
                    st);

    const Vec3f fv = P.flowVelocity;
    const float speed = std::sqrt(fv.x * fv.x + fv.y * fv.y + fv.z * fv.z);
    const float injectDt = (speed > 0.0f) ? (P.flowColumnGap * P.spacing / speed) : 1.0f;
    cuda::injectResetClockKernel<<<1, 1, 0, st>>>(&I.scalars->clock, injectDt);

    cuda::InjectArgs ia;
    ia.clock = &I.scalars->clock;
    ia.count = &I.scalars->waterCount;
    ia.x = I.water.x[0];
    ia.v = I.water.v[0];
    ia.capacity = kWaterCapacity;
    ia.P = P;
    ia.scene = I.scene;
    ia.injectDt = injectDt;
    cuda::injectPrefill(st, ia);

    cuda::gridRebuildSolids(st, I.grid, I.scene);
}

void SimDevice::step(const Params& P) {
    if (!m_available) return;
    auto& I = *m_impl;
    cudaStream_t st = I.stream;
    const int* waterCount = &I.scalars->waterCount;
    const int* sprayCount = &I.scalars->sprayCount;

    const Vec3f fv = P.flowVelocity;
    const float speed = std::sqrt(fv.x * fv.x + fv.y * fv.y + fv.z * fv.z);
    const float injectDt = (speed > 0.0f) ? (P.flowColumnGap * P.spacing / speed) : 1.0f;

    // 1) Flow injection (column clock) + inlet hold.
    {
        cuda::InjectArgs ia;
        ia.clock = &I.scalars->clock;
        ia.count = &I.scalars->waterCount;
        ia.x = I.water.x[I.wActive];
        ia.v = I.water.v[I.wActive];
        ia.capacity = kWaterCapacity;
        ia.P = P;
        ia.scene = I.scene;
        ia.injectDt = injectDt;
        cuda::injectStep(st, ia);
        cuda::holdInlet(st, P, kWaterCapacity, waterCount, I.water.x[I.wActive],
                        I.water.v[I.wActive]);
    }

    // 2) SPH: densities/pressures -> accelerations -> integrate + collisions.
    {
        cuda::SphArgs sa;
        sa.count = waterCount;
        sa.x = I.water.x[I.wActive];
        sa.v = I.water.v[I.wActive];
        sa.a = I.water.a[I.wActive];
        sa.rho = I.water.rho[I.wActive];
        sa.pres = I.water.pres[I.wActive];
        sa.type = I.water.type[I.wActive];
        sa.P = P;
        sa.C = makeSphKernelConsts(P);
        sa.scene = I.scene;
        cuda::sphStep(st, sa, kWaterCapacity);
    }

    // 3) Basin drain: mark + compact, flip the active set.
    {
        cuda::drainBasinMarkKernel<<<1, kBlockSize, 0, st>>>(I.water, I.wActive, waterCount,
                                                             I.scene, P, I.keepWater);
        cuda::compactWater(st, I.water, I.wActive, 1 - I.wActive, kWaterCapacity, I.keepWater,
                           I.scanTemp, I.scanBlockTotals, I.scanBlockPrefix,
                           const_cast<int*>(waterCount), &I.scalars->compactOldCount);
        I.wActive ^= 1;
    }

    // 4) Spray: spawn from isolated water, integrate against the cloud,
    //    expire out-of-lifetime/out-of-bounds droplets.
    {
        cuda::SprayArgs sra;
        sra.waterCount = waterCount;
        sra.waterX = I.water.x[I.wActive];
        sra.waterV = I.water.v[I.wActive];
        sra.waterType = I.water.type[I.wActive];
        sra.sprayCount = &I.scalars->sprayCount;
        sra.sprayX = I.spray.x[I.sActive];
        sra.sprayV = I.spray.v[I.sActive];
        sra.sprayAge = I.spray.age[I.sActive];
        sra.sprayCapacity = kSprayCapacity;
        sra.grid = I.grid;
        sra.P = P;
        sra.scene = I.scene;
        cuda::spraySpawn(st, sra);
        cuda::sprayIntegrate(st, sra, kWaterCapacity);

        cuda::sprayExpiryMarkKernel<<<(kSprayCapacity + kBlockSize - 1) / kBlockSize, kBlockSize,
                                       0, st>>>(
            sprayCount, I.spray, I.sActive, P, I.keepSpray);
        cuda::compactSpray(st, I.spray, I.sActive, 1 - I.sActive, kSprayCapacity, I.keepSpray,
                           I.scanTemp, I.scanBlockTotals, I.scanBlockPrefix,
                           const_cast<int*>(sprayCount), &I.scalars->compactOldCount);
        I.sActive ^= 1;
    }

    // 5) Cloud: splat droplets, stable-fluids step on the MAC grid.
    {
        cuda::SplatSource src;
        src.count = sprayCount;
        src.x = I.spray.x[I.sActive];
        src.v = I.spray.v[I.sActive];
        cuda::gridStep(st, I.grid, src, P, kSprayCapacity);
        I.grid.vActive ^= 1;
        I.grid.dActive ^= 1;
    }
}

SimGpuView SimDevice::view() const {
    if (!m_available) return SimGpuView{};
    const auto& I = *m_impl;
    cudaStreamSynchronize(I.stream);
    SimScalars host{};
    // scalars is a device pointer — cudaMemcpy, not memcpy.
    if (cudaMemcpy(&host, I.scalars, sizeof(SimScalars), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return SimGpuView{};
    }
    SimGpuView view;
    view.water.positions = reinterpret_cast<const float*>(I.water.x[I.wActive]);
    view.water.count = static_cast<size_t>(host.waterCount);
    view.spray.positions = reinterpret_cast<const float*>(I.spray.x[I.sActive]);
    view.spray.count = static_cast<size_t>(host.sprayCount);
    view.cloud.density = I.grid.density[I.grid.dActive];
    view.cloud.nx = I.grid.nx;
    view.cloud.ny = I.grid.ny;
    view.cloud.nz = I.grid.nz;
    view.cloud.cellSize = I.grid.h;
    return view;
}

} // namespace waterfall
