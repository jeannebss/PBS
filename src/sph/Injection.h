#pragma once
#include "Params.h"
#include "Scene.h"
#include "Types.h"

class Injector {
    public:
        Injector(const Params& P, WaterParticles& water, const Scene& scene);
        void step();
        void holdInlet();
        void prefill();

    private:
        const Params& P;
        WaterParticles& water;
        const Scene& scene;

        double injectDt;
        double clock;

        void injectColumn();
};
