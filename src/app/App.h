#pragma once

#include "sim/Params.h"
#include "sim/Simulation.h"
#include "sim/Types.h"

#include <string>

class App {
public:
    App();

    int run();
    bool available() const;
    std::string unavailableReason() const;
    Params& params();
    const Params& params() const;
    void reset();
    void step();
    const SimulationView& view(
        MemorySpace preferredMemorySpace = MemorySpace::Host);

private:
    Simulation simulation;
};
