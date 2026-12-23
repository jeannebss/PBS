#include "sim/SimulationBackend.h"
#include "sim/backends/cuda/CudaBackend.h"

#include <memory>

std::unique_ptr<SimulationBackend> createSimulationBackend() {
    return std::make_unique<CudaBackend>();
}
