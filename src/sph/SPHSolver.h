#pragma once
#include "Kernels.h"
#include "Params.h"
#include "Types.h"

class SPH{
    public:
        SPH(const Params& P, WaterParticles& water);
        void step();

    private:
        Kernel kernel;
        Params P;
        WaterParticles& water;

        void computeDensities();
        void computeAccelerations();
        void integrate();
        void handleBoundaries();
};