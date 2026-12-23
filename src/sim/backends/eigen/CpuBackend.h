#pragma once

#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/SimulationBackend.h"
#include "sim/backends/eigen/Types.h"
#include "sim/backends/eigen/grid/MACGrid.h"
#include "sim/backends/eigen/sph/Injection.h"
#include "sim/backends/eigen/sph/SPHSolver.h"
#include "sim/backends/eigen/spray/SplashingSpraySolver.h"

#include <memory>
#include <vector>

class CpuBackend : public SimulationBackend {
public:
    bool available() const override;
    void reset(const Params& params, const Scene& scene) override;
    void step(const Params& params, const Scene& scene) override;
    SimulationView view(
        MemorySpace preferredMemorySpace = MemorySpace::Host) const override;

private:
    Params params;
    Scene scene;
    WaterParticles water;
    SprayParticles spray;
    std::unique_ptr<MACGrid> grid;
    std::unique_ptr<Injector> injector;
    std::unique_ptr<SPH> sph;
    std::unique_ptr<SplashingSpraySolver> spraySolver;
    mutable std::vector<float> waterPositions;
    mutable std::vector<float> waterVelocities;
    mutable std::vector<float> sprayPositions;
    mutable std::vector<float> cloudDensity;
    mutable std::vector<float> cloudVelocity;
};
