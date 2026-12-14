#include "sim/backends/cuda/CudaBackend.h"
#include "sim/backends/eigen/CpuBackend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void validateView(const SimulationView& view) {
    require(view.waterCount > 0, "water simulation produced no particles");
    require(view.waterPositions.memorySpace == MemorySpace::Host,
            "CUDA view is not host-staged");
    require(view.waterVelocities.memorySpace == MemorySpace::Host,
            "CUDA velocity view is not host-staged");
    require(view.waterPositions.length == view.waterCount * 3,
            "water position view length does not match particle count");
    require(view.waterVelocities.length == view.waterCount * 3,
            "water velocity view length does not match particle count");

    for (std::size_t i = 0; i < view.waterPositions.length; ++i)
        require(std::isfinite(view.waterPositions.data[i]),
                "non-finite water position");

    for (std::size_t i = 0; i < view.waterVelocities.length; i += 3) {
        const double vx = view.waterVelocities.data[i];
        const double vy = view.waterVelocities.data[i + 1];
        const double vz = view.waterVelocities.data[i + 2];
        const double speed = std::sqrt(vx * vx + vy * vy + vz * vz);
        require(std::isfinite(speed), "non-finite water velocity");
        require(speed < 1000.0, "water speed exceeded safety limit");
    }
}

} // namespace

int main() {
    try {
        const Scene scene;
        constexpr double positionTolerance = 5.0e-3;
        constexpr double velocityTolerance = 5.0e-2;
        auto compare = [&](const Params& params, int steps, const char* name) {
            CpuBackend cpu;
            CudaBackend cuda;
            require(cpu.available(), "CPU backend unavailable");
            require(cuda.available(),
                    "CUDA backend unavailable; run on a CUDA-capable host");
            cpu.reset(params, scene);
            cuda.reset(params, scene);

            for (int step = 0; step < steps; ++step) {
                cpu.step(params, scene);
                cuda.step(params, scene);
            }

            const SimulationView cpuView = cpu.view();
            const SimulationView cudaView = cuda.view();
            validateView(cudaView);
            require(cpuView.waterCount == cudaView.waterCount,
                    "CPU and CUDA water particle counts differ");

            double maximumPositionError = 0.0;
            double maximumVelocityError = 0.0;
            for (std::size_t i = 0; i < cpuView.waterPositions.length; ++i) {
                maximumPositionError = std::max(
                    maximumPositionError,
                    std::abs(static_cast<double>(cpuView.waterPositions.data[i]) -
                             cudaView.waterPositions.data[i]));
            }
            for (std::size_t i = 0; i < cpuView.waterVelocities.length; ++i) {
                maximumVelocityError = std::max(
                    maximumVelocityError,
                    std::abs(static_cast<double>(cpuView.waterVelocities.data[i]) -
                             cudaView.waterVelocities.data[i]));
            }

            require(maximumPositionError <= positionTolerance,
                    "CPU/CUDA water position comparison exceeded tolerance");
            require(maximumVelocityError <= velocityTolerance,
                    "CPU/CUDA water velocity comparison exceeded tolerance");

            std::cout << "scenario=" << name << '\n'
                      << "steps=" << steps << '\n'
                      << "water_count=" << cudaView.waterCount << '\n'
                      << "max_position_error=" << maximumPositionError << '\n'
                      << "max_velocity_error=" << maximumVelocityError << '\n';
            return cudaView.waterCount;
        };

        Params small;
        small.dt = 0.001;
        small.spacing = 0.1;
        small.flowParticleNumber = 2;
        small.flowWidthNumber = 2;
        small.flowPrefillLength = 0.3;
        small.maxParticles = 128;
        small.maxSpray = 0;
        small.nx = 4;
        small.ny = 4;
        small.nz = 2;
        small.gridH = 1.0;
        compare(small, 10, "small-water");

        Params fastInlet = small;
        fastInlet.flowVelocity = Vec3{100.0, 0.0, 0.0};
        compare(fastInlet, 3, "adaptive-timestep");

        Params capacity = small;
        capacity.flowPrefillLength = 1.5;
        capacity.flowColumnGap = 0.05;
        capacity.maxParticles = 48;
        const std::size_t capacityCount = compare(capacity, 1, "capacity-compaction");
        require(capacityCount == capacity.maxParticles,
                "water capacity compaction did not reach configured capacity");
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "CUDA water check failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
