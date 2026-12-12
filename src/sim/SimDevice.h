#pragma once

#include <memory>

#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/Types.h"

namespace gpu_context {
class GpuContext;
}

namespace waterfall {

// CUDA-backed simulation device. The public header is CUDA-free (PIMPL): all
// kernels, device allocations and launches live in SimDevice.cu (CUDA build)
// or SimDeviceStub.cpp (no-CUDA build, where available() == false).
//
// Data model: everything is device-resident (see Types.h for the render-side
// view). The only host traffic is a tiny count fetch in view().
class SimDevice {
public:
    SimDevice(gpu_context::GpuContext& gpu, const Scene& scene);
    ~SimDevice();

    SimDevice(const SimDevice&) = delete;
    SimDevice& operator=(const SimDevice&) = delete;

    bool available() const { return m_available; }

    void reset(const Params& P);
    void step(const Params& P);

    // Synchronizes the stream and fetches the live particle counts.
    SimGpuView view() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    bool m_available = false;
};

} // namespace waterfall
