#pragma once

#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/Types.h"

#include <memory>
#include <string>

class SimulationBackend {
public:
    virtual ~SimulationBackend() = default;
    virtual bool available() const = 0;
    virtual std::string unavailableReason() const { return {}; }
    virtual void reset(const Params& params, const Scene& scene) = 0;
    virtual void step(const Params& params, const Scene& scene) = 0;
    // Consume borrowed views before the next step or reset.
    virtual SimulationView view(
        MemorySpace preferredMemorySpace = MemorySpace::Host) const = 0;
};

std::unique_ptr<SimulationBackend> createSimulationBackend();
