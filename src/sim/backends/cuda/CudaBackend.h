#pragma once

#include "sim/SimulationBackend.h"

#include <memory>
#include <vector>

// Diagnostic access to the device-side scene collision used by water and
// spray integration, for CPU/CUDA comparison tools. Not used by the app.
struct SceneCollisionQuery {
    Vec3 from;
    Vec3 to;
};

struct SceneCollisionResult {
    double signedDistance = 0.0; // device scene SDF at `to`
    bool hit = false;            // swept segment or end point inside a solid
    Vec3 closest;                // projected surface point when hit
    Vec3 normal;                 // outward surface normal when hit
};

// Throws std::runtime_error on CUDA failure.
std::vector<SceneCollisionResult> queryDeviceSceneCollisions(
    const std::vector<SceneCollisionQuery>& queries);

class CudaBackend final : public SimulationBackend {
public:
    CudaBackend();
    ~CudaBackend() override;

    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    bool available() const override;
    std::string unavailableReason() const override;
    void reset(const Params& params, const Scene& scene) override;
    void step(const Params& params, const Scene& scene) override;
    SimulationView view(
        MemorySpace preferredMemorySpace = MemorySpace::Host) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
