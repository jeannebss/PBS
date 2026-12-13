#pragma once
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/backends/eigen/Types.h"

class Injector {
    public:
        Injector(const Params& P, WaterParticles& water, const Scene& scene);
        void step();
        void holdInlet();
        void prefill();
        size_t drainBasin();

    private:
        const Params& P;
        WaterParticles& water;
        const Scene& scene;

        double injectDt;
        double clock;
        int layers;

        void injectColumn();
};
