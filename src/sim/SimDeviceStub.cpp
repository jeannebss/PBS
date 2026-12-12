// No-CUDA stub of SimDevice (built when the CUDA toolkit is not available).
// Keeps the C++ core compilable and the app runnable (it exits with a clear
// message instead).

#include "sim/SimDevice.h"

#include "gpu_context/GpuContext.h"

namespace waterfall {

struct SimDevice::Impl {};

SimDevice::SimDevice(gpu_context::GpuContext& gpu, const Scene& scene)
    : m_impl(std::make_unique<Impl>()), m_available(false) {
    (void)gpu;
    (void)scene;
}

SimDevice::~SimDevice() = default;

void SimDevice::reset(const Params&) {}

void SimDevice::step(const Params&) {}

SimGpuView SimDevice::view() const { return SimGpuView{}; }

} // namespace waterfall
