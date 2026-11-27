#pragma once
#include "Kernels.h"
#include "Params.h"
#include "Scene.h"
#include "Types.h"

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