#include "sim/SimulationBackend.h"
#include "sim/backends/cuda/StubCudaBackend.h"

#include <memory>

std::unique_ptr<SimulationBackend> createSimulationBackend() {
    return std::make_unique<StubCudaBackend>();
}
