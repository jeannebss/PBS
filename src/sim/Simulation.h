#pragma once

#include <vector>

#include "gpu_context/DeviceBuffer.h"
#include "gpu_context/GpuContext.h"
#include "grid/MACGrid.h"
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/Types.h"
#include "sph/Injection.h"
#include "sph/SPHSolver.h"
#include "spray/SplashingSpraySolver.h"

class Simulation {
public:
    explicit Simulation(gpu_context::GpuContext& gpu);

    void reset();
    void step();

    Params& params();
    const Params& params() const;

    const Scene& scene() const;
    SimGpuView gpuView() const;

    WaterParticles& waterParticles();
    SprayParticles& sprayParticles();
    MACGrid& sprayCloud();

private:
    void syncGpuBuffers();

    gpu_context::GpuContext& m_gpu;
    Params P;
    Scene m_scene;
    WaterParticles water;
    SprayParticles spray;
    MACGrid grid;
    Injector injector;
    SPH sph;
    SplashingSpraySolver spraySolver;

    // Staging scratch & CUDA device buffers backing SimGpuView.
    // Once solvers run directly in CUDA kernels, staging vectors can be removed.
    std::vector<float> m_waterPosStaging;
    std::vector<float> m_sprayPosStaging;
    std::vector<float> m_cloudDensityStaging;

    gpu_context::DeviceBuffer m_waterPosDevice;
    gpu_context::DeviceBuffer m_sprayPosDevice;
    gpu_context::DeviceBuffer m_cloudDensityDevice;
};
