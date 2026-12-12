#include "sim/Simulation.h"

Simulation::Simulation(gpu_context::GpuContext& gpu)
    : m_params(),
      m_scene(),
      m_device(std::make_unique<waterfall::SimDevice>(gpu, m_scene)) {
    m_device->reset(m_params);
}

void Simulation::reset() {
    m_device->reset(m_params);
}

void Simulation::step() {
    m_device->step(m_params);
}

waterfall::SimGpuView Simulation::gpuView() const {
    return m_device->view();
}
