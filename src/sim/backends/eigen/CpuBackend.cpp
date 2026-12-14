#include "sim/backends/eigen/CpuBackend.h"

#include <algorithm>
#include <vector>

bool CpuBackend::available() const {
    return params.nx > 0 && params.ny > 0 && params.nz > 0 &&
           params.gridH > 0.0 && params.spacing > 0.0;
}

void CpuBackend::reset(const Params& newParams, const Scene& newScene) {
    params = newParams;
    scene = newScene;
    water = WaterParticles{};
    spray = SprayParticles{};

    grid = std::make_unique<MACGrid>(params);
    grid->setSolids([this](const Vec3& position) {
        Vec3 closest;
        Vec3 normal;
        return scene.insideSolid(position, closest, normal) ? -1.0 : 1.0;
    });
    injector = std::make_unique<Injector>(params, water, scene);
    sph = std::make_unique<SPH>(params, water, scene);
    spraySolver = std::make_unique<SplashingSpraySolver>(
        params, water, *grid, spray, scene);
    injector->prefill();
}

void CpuBackend::step(const Params& newParams, const Scene& newScene) {
    params = newParams;
    scene = newScene;
    double maxSpeed = 0.0;
    for (const Vec3& velocity : water.v)
        maxSpeed = std::max(maxSpeed, velocity.norm());
    if (maxSpeed > 0.0)
        params.dt = std::min(params.dt,
                             params.cflFactor * params.re() / maxSpeed);
    injector->step();
    injector->holdInlet();
    sph->step();
    injector->drainBasin();
    spraySolver->step();
}

SimulationView CpuBackend::view(MemorySpace preferredMemorySpace) const {
    (void)preferredMemorySpace;
    waterPositions.clear();
    waterPositions.reserve(water.size() * 3);
    for (const Vec3& position : water.x) {
        waterPositions.push_back(static_cast<float>(position.x()));
        waterPositions.push_back(static_cast<float>(position.y()));
        waterPositions.push_back(static_cast<float>(position.z()));
    }

    waterVelocities.clear();
    waterVelocities.reserve(water.size() * 3);
    for (const Vec3& velocity : water.v) {
        waterVelocities.push_back(static_cast<float>(velocity.x()));
        waterVelocities.push_back(static_cast<float>(velocity.y()));
        waterVelocities.push_back(static_cast<float>(velocity.z()));
    }

    sprayPositions.clear();
    sprayPositions.reserve(spray.size() * 3);
    for (const Vec3& position : spray.x) {
        sprayPositions.push_back(static_cast<float>(position.x()));
        sprayPositions.push_back(static_cast<float>(position.y()));
        sprayPositions.push_back(static_cast<float>(position.z()));
    }

    cloudDensity.clear();
    cloudVelocity.clear();
    if (grid) {
        const std::vector<double>& density = grid->density();
        cloudDensity.reserve(density.size());
        for (double value : density)
            cloudDensity.push_back(static_cast<float>(value));

        cloudVelocity.reserve(density.size() * 3);
        for (int z = 0; z < params.nz; ++z)
            for (int y = 0; y < params.ny; ++y)
                for (int x = 0; x < params.nx; ++x) {
                    const Vec3 position(
                        (x + 0.5) * params.gridH,
                        (y + 0.5) * params.gridH,
                        (z + 0.5) * params.gridH);
                    const Vec3 velocity = grid->sampleVelocity(position);
                    cloudVelocity.push_back(static_cast<float>(velocity.x()));
                    cloudVelocity.push_back(static_cast<float>(velocity.y()));
                    cloudVelocity.push_back(static_cast<float>(velocity.z()));
                }
    }

    SimulationView result;
    result.waterPositions = {waterPositions.data(), waterPositions.size(), MemorySpace::Host};
    result.waterVelocities = {waterVelocities.data(), waterVelocities.size(), MemorySpace::Host};
    result.sprayPositions = {sprayPositions.data(), sprayPositions.size(), MemorySpace::Host};
    result.cloudDensity = {cloudDensity.data(), cloudDensity.size(), MemorySpace::Host};
    result.cloudVelocity = {cloudVelocity.data(), cloudVelocity.size(), MemorySpace::Host};
    result.waterCount = water.size();
    result.sprayCount = spray.size();
    result.cloudNx = params.nx;
    result.cloudNy = params.ny;
    result.cloudNz = params.nz;
    result.cloudSpacing = params.gridH;
    return result;
}
