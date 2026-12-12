#pragma once

#include <cstddef>

namespace waterfall {

// SPH particle classification (uint8 so it can live in a device array).
enum class PType : unsigned char {
    Main = 0,
    Surface = 1,
    Isolated = 2
};

// ---------------------------------------------------------------------------
// sim -> render data model.
//
// Everything the renderer needs is exposed as raw GPU pointers plus a count.
// No CPU-side copies: the sim owns the device memory, the renderer maps it
// through CudaGLBuffer and consumes it directly on the GPU.
// ---------------------------------------------------------------------------

struct WaterGpuView {
    const float* positions = nullptr; // 3 floats per particle
    size_t count = 0;
};

struct SprayGpuView {
    const float* positions = nullptr; // 3 floats per droplet
    size_t count = 0;
};

struct CloudGpuView {
    const float* density = nullptr; // nx*ny*nz floats, x fastest
    int nx = 0;
    int ny = 0;
    int nz = 0;
    float cellSize = 0.0f;
};

struct SimGpuView {
    WaterGpuView water;
    SprayGpuView spray;
    CloudGpuView cloud;
};

} // namespace waterfall
