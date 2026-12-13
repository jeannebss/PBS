#include "sim/SimulationBackend.h"
#include "sim/backends/eigen/CpuBackend.h"

std::unique_ptr<SimulationBackend> createSimulationBackend() {
    return std::make_unique<CpuBackend>();
}
