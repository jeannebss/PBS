#pragma once

#include "sim/HostDevice.h"

namespace waterfall {

// Analytic scene (2D waterfall channel). Plain POD constants shared by the
// CPU (renderer terrain) and the GPU (SDF kernels) — single source of truth,
// no Eigen.
//
// Layout (x right, y up):
//   - solid cliff slab from x = 0 to cliffEdgeX, top at cliffTopY
//   - open channel above it (inlet flow at the top of the cliff)
//   - basin floor at basinFloorY beyond the cliff edge
//   - elliptic rock sitting on the basin floor
struct Scene {
    float cliffEdgeX = 1.0f;
    float cliffTopY = 3.0f;
    float basinFloorY = 0.2f;

    float rockCenterX = 2.2f;
    float rockCenterY = 0.55f;
    float rockRadiusX = 0.45f;
    float rockRadiusY = 0.35f;

    // y of the free surface at a given x (top of cliff vs basin floor).
    WF_HOST_DEVICE float surfaceY(float x) const {
        return (x < cliffEdgeX) ? cliffTopY : basinFloorY;
    }
};

} // namespace waterfall
