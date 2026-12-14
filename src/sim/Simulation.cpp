#include "sim/Simulation.h"

Simulation::Simulation()
    : P(), scene(), backend(createSimulationBackend()), currentView() {
    if (backend && backend->available())
        reset();
}

bool Simulation::available() const {
    return backend ? backend->available() : false;
}

std::string Simulation::unavailableReason() const {
    return backend ? backend->unavailableReason() : "No simulation backend is configured";
}

void Simulation::reset() {
    if (backend)
        backend->reset(P, scene);
}

void Simulation::step() {
    if (backend)
        backend->step(P, scene);
}

const SimulationView& Simulation::view(MemorySpace preferredMemorySpace) {
    currentView = backend ? backend->view(preferredMemorySpace)
                          : SimulationView{};
    return currentView;
}

Params& Simulation::params() {
    return P;
}

const Params& Simulation::params() const {
    return P;
}
