#pragma once
#include "sim/Params.h"
#include "sim/backends/eigen/Types.h"
#include "sim/backends/eigen/grid/MACGrid.h"
#include "sim/Scene.h"

class SplashingSpraySolver {

public:
    SplashingSpraySolver(Params& P, WaterParticles& waterParticles, MACGrid& grid, SprayParticles& sprayParticles, const Scene& scene);
    void step();
private:
    Params& P;
    WaterParticles& waterParticles;
    MACGrid& grid;
    SprayParticles& sprayParticles;
    const Scene& scene;

    void generateFromIsolatedWater();
    void integrateSpray();
    bool isOutsideBounds(const Vec3& position) const;
    bool handleSceneCollision(size_t particleIndex);
    void removeExpiredAndOutOfBoundsParticles();
    void updateSprayCloud();
};