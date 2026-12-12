#pragma once

#include <memory>

#include "gpu_context/GpuContext.h"
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/SimDevice.h"
#include "sim/Types.h"

// CPU-side facade over the CUDA simulation. Owns the shared parameters and
// scene; all state and computation live on the GPU (SimDevice).
class Simulation {
public:
    explicit Simulation(gpu_context::GpuContext& gpu);

    Simulation(const Simulation&) = delete;
    Simulation& operator=(const Simulation&) = delete;

    bool available() const { return m_device->available(); }

    void reset();
    void step();

    waterfall::Params& params() { return m_params; }
    const waterfall::Params& params() const { return m_params; }

    const waterfall::Scene& scene() const { return m_scene; }

    // Sim->render data model: device pointers + live counts (see Types.h).
    waterfall::SimGpuView gpuView() const;

private:
    waterfall::Params m_params;
    waterfall::Scene m_scene;
    std::unique_ptr<waterfall::SimDevice> m_device;
};
