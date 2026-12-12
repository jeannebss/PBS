// Headless pipeline smoke test: runs the full simulation (injection, SPH,
// drain/compaction, spray, MAC cloud + CG pressure solve) without a window
// or an OpenGL context, and prints the live counts each frame.
//
//   ./build/waterfall_smoke [frames]
//
// Exits non-zero on a CUDA failure or if the particle counts ever exceed
// their capacities.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include "gpu_context/GpuContext.h"
#include "sim/Simulation.h"

int main(int argc, char** argv) {
    const int frames = argc > 1 ? std::atoi(argv[1]) : 300;

    gpu_context::GpuContext gpu;
    if (!gpu.initWithCurrentGLContext() || !gpu.isCudaAvailable()) {
        std::fprintf(stderr, "smoke: no CUDA device available\n");
        return 1;
    }

    Simulation sim(gpu);
    if (!sim.available()) {
        std::fprintf(stderr, "smoke: simulation device unavailable\n");
        return 1;
    }

    {
        const auto v0 = sim.gpuView();
        std::printf("post-reset:  water=%5zu  spray=%6zu\n", v0.water.count, v0.spray.count);
    }

    int failures = 0;
    for (int i = 0; i < frames; ++i) {
        sim.step();
        const waterfall::SimGpuView v = sim.gpuView();
        if (v.water.count > 2048 || v.spray.count > 32768) {
            std::fprintf(stderr, "smoke: frame %d: count overflow water=%zu spray=%zu\n", i,
                         v.water.count, v.spray.count);
            ++failures;
        }
        if (i % 50 == 0 || i == frames - 1) {
            std::printf("frame %4d  water=%5zu  spray=%6zu  cloud=%dx%d d=%d\n", i,
                        v.water.count, v.spray.count, v.cloud.nx, v.cloud.ny, v.cloud.nz);
        }
        // gpuView() syncs the stream, so this catches failed launches from
        // the step above (e.g. a binary built for the wrong architecture).
        if (auto err = cudaGetLastError(); err != cudaSuccess) {
            std::fprintf(stderr, "smoke: frame %d: CUDA error: %s\n", i,
                         cudaGetErrorString(err));
            return 1;
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "smoke: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("smoke: OK (%d frames)\n", frames);
    return 0;
}
