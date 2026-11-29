#pragma once

#include "Params.h"
#include "Scene.h"
#include "Types.h"
#include "grid/MACGrid.h"
#include "sph/Injection.h"
#include "sph/SPHSolver.h"
#include "spray/SplashingSpraySolver.h"

class Simulation {
public:
    Simulation();

    void reset();
    void step();

    Params& params();
    const Params& params() const;

    WaterParticles& waterParticles();
    SprayParticles& sprayParticles();
    MACGrid& sprayCloud();

private:
    Params P;
    Scene scene;
    WaterParticles water;
    SprayParticles spray;
    MACGrid grid;
    Injector injector;
    SPH sph;
    SplashingSpraySolver spraySolver;
};
