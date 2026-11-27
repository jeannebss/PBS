#pragma once
#include "Params.h"
#include "Types.h"

class Injector {
    public:
        Injector(const Params& P, WaterParticles& water);
        void step();
        void holdInlet();
        void prefill();

    private:
        const Params& P;
        WaterParticles& water;

        double injectDt;
        double clock;

        void injectColumn();
};
