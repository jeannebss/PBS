#include "sim/Simulation.h"

Simulation::Simulation()
    : P(), scene(), backend(createSimulationBackend()), currentView() {
    if (backend)
        reset();
}

bool Simulation::available() const {
    return backend ? backend->available() : false;
}

void Simulation::reset() {
    if (backend)
        backend->reset(P, scene);
}

void Simulation::step() {
    if (backend)
        backend->step(P, scene);
}

const SimulationView& Simulation::view() {
    currentView = backend ? backend->view() : SimulationView{};
    return currentView;
}

Params& Simulation::params() {
    return P;
}

const Params& Simulation::params() const {
    return P;
}
