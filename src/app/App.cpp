#include "app/App.h"

App::App() = default;

bool App::available() const {
    return simulation.available();
}

std::string App::unavailableReason() const {
    return simulation.unavailableReason();
}

Params& App::params() {
    return simulation.params();
}

const Params& App::params() const {
    return simulation.params();
}

void App::reset() {
    simulation.reset();
}

void App::step() {
    simulation.step();
}

const SimulationView& App::view(MemorySpace preferredMemorySpace) {
    return simulation.view(preferredMemorySpace);
}
