#pragma once
#include "Params.h"
#include "Types.h"
#include "grid/MACGrid.h"
#include "Scene.h"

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
    bool isOutsideBounds(const Eigen::Vector3d& position) const;
    bool handleSceneCollision(size_t particleIndex);
    void removeExpiredAndOutOfBoundsParticles();
    void updateSprayCloud();
};