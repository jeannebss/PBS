#include "sim/backends/cuda/StubCudaBackend.h"

bool StubCudaBackend::available() const {
    return false;
}

void StubCudaBackend::reset(const Params&, const Scene&) {
}

void StubCudaBackend::step(const Params&, const Scene&) {
}

SimulationView StubCudaBackend::view() const {
    return {};
}
