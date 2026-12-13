#pragma once

#include "sim/Params.h"
#include "sim/Simulation.h"
#include "sim/Types.h"

class App {
public:
    App();

    bool available() const;
    Params& params();
    const Params& params() const;
    void reset();
    void step();
    const SimulationView& view();

private:
    Simulation simulation;
};
