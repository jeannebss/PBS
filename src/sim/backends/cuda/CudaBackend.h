#pragma once

#include "sim/SimulationBackend.h"

#include <memory>

class CudaBackend final : public SimulationBackend {
public:
    CudaBackend();
    ~CudaBackend() override;

    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    bool available() const override;
    std::string unavailableReason() const override;
    void reset(const Params& params, const Scene& scene) override;
    void step(const Params& params, const Scene& scene) override;
    SimulationView view(
        MemorySpace preferredMemorySpace = MemorySpace::Host) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
