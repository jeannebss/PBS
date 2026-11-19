#pragma once
#include "Kernels.h"
#include "Params.h"
#include "Types.h"

class SPH{
    public:
        SPH(const Params& P);
        void computeDensities(WaterParticles& water);
        void computeAccelerations(WaterParticles& water);
        void integrate(WaterParticles& water);

    private:
        Kernel kernel;
        Params P;
};