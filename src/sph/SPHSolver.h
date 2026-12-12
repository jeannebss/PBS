#pragma once
#include "Kernels.h"
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/Types.h"

class SPH{
    public:
        SPH(const Params& P, WaterParticles& water, const Scene& scene);
        void step();

    private:
        Kernel kernel;
        const Params& P;
        WaterParticles& water;
        const Scene& scene;

        void computeDensities();
        void computeAccelerations();
        void integrate();
        void handleBoundaries();
};