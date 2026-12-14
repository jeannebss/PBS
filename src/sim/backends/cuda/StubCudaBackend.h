#pragma once

#include "sim/SimulationBackend.h"

class StubCudaBackend : public SimulationBackend {
public:
    bool available() const override;
    void reset(const Params& params, const Scene& scene) override;
    void step(const Params& params, const Scene& scene) override;
    SimulationView view() const override;
};
