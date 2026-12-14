#pragma once
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/SimulationBackend.h"
#include "sim/Types.h"

#include <memory>
#include <string>

class Simulation {
public:
    Simulation();

    bool available() const;
    std::string unavailableReason() const;
    void reset();
    void step();
    const SimulationView& view(
        MemorySpace preferredMemorySpace = MemorySpace::Host);

    Params& params();
    const Params& params() const;

private:
    Params P;
    Scene scene;
    std::unique_ptr<SimulationBackend> backend;
    mutable SimulationView currentView;
};
