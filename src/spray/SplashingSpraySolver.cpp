#include "SplashingSpraySolver.h"
#include <algorithm>
#include <numbers>
#include <vector>


SplashingSpraySolver::SplashingSpraySolver(Params& P, WaterParticles& waterParticles, MACGrid& grid, SprayParticles& sprayParticles, const Scene& scene)
    : P(P), waterParticles(waterParticles), grid(grid),
      sprayParticles(sprayParticles), scene(scene) {}

void SplashingSpraySolver::step() {
    generateFromIsolatedWater();
    integrateSpray();
    removeExpiredAndOutOfBoundsParticles();
    updateSprayCloud();
}

void SplashingSpraySolver::generateFromIsolatedWater() {
    for (size_t i = 0; i < waterParticles.size() && sprayParticles.size() < P.maxSpray; ++i) {
        if (waterParticles.type[i] == PType::Isolated && waterParticles.x[i].x() > scene.cliffEdgeX()) {
            sprayParticles.x.push_back(waterParticles.x[i]);
            sprayParticles.v.push_back(waterParticles.v[i]);
            sprayParticles.age.push_back(0.0);
        }
    }
}

void SplashingSpraySolver::integrateSpray() {
    const double diameter = P.spacing;
    const double radius = 0.5 * diameter;
    const double volume = std::numbers::pi * diameter * diameter * diameter / 6.0;
    const double area = std::numbers::pi * radius * radius;
    const Eigen::Vector3d buoyancy = P.gravity * (1.0 - P.rhoAir / P.rho0);

    for (size_t i = 0; i < sprayParticles.size(); ++i) {
        sprayParticles.age[i] += P.dt;

        const Eigen::Vector3d airVelocity = grid.sampleVelocity(sprayParticles.x[i]);
        const Eigen::Vector3d relativeVelocity =
            sprayParticles.v[i] - airVelocity;

        const Eigen::Vector3d dragAcceleration =
            -0.5 * area * P.rhoAir * P.Cr *
            relativeVelocity.norm() * relativeVelocity /
            (P.rho0 * volume);

        sprayParticles.v[i] += (buoyancy + dragAcceleration) * P.dt;
        Eigen::Vector3d from = sprayParticles.x[i];
        sprayParticles.x[i] += sprayParticles.v[i] * P.dt;
        Eigen::Vector3d closest, normal;
        if (scene.segmentIntersectsSolid(from, sprayParticles.x[i], closest, normal)) {
            sprayParticles.x[i] = closest;
            double vn = sprayParticles.v[i].dot(normal);
            if (vn < 0.0)
                sprayParticles.v[i] -= (1.0 + P.wallDamping) * vn * normal;
        } else {
            handleSceneCollision(i);
        }
    }
}

bool SplashingSpraySolver::isOutsideBounds(const Eigen::Vector3d& position) const {
    for (int dim = 0; dim < P.dim; ++dim) {
        if (position[dim] < P.boxMin[dim] ||
            position[dim] > P.boxMax[dim]) {
            return true;
        }
    }
    return false;
}

bool SplashingSpraySolver::handleSceneCollision(size_t particleIndex) {
    Eigen::Vector3d closest;
    Eigen::Vector3d normal;
    if (!scene.insideSolid(sprayParticles.x[particleIndex], closest, normal)) {
        return false;
    }

    sprayParticles.x[particleIndex] = closest;
    double normalVelocity = sprayParticles.v[particleIndex].dot(normal);
    if (normalVelocity < 0.0) {
        sprayParticles.v[particleIndex] -=
            (1.0 + P.wallDamping) * normalVelocity * normal;
    }
    return true;
}

void SplashingSpraySolver::removeExpiredAndOutOfBoundsParticles() {
    std::vector<bool> keep(sprayParticles.size(), true);
    for (size_t i = 0; i < sprayParticles.size(); ++i) {
        if (sprayParticles.age[i] >= P.sprayLifetime ||
            isOutsideBounds(sprayParticles.x[i])) {
            keep[i] = false;
        }
    }

    size_t write = 0;
    for (size_t read = 0; read < sprayParticles.size(); ++read) {
        if (keep[read]) {
            sprayParticles.x[write] = sprayParticles.x[read];
            sprayParticles.v[write] = sprayParticles.v[read];
            sprayParticles.age[write] = sprayParticles.age[read];
            ++write;
        }
    }
    sprayParticles.x.resize(write);
    sprayParticles.v.resize(write);
    sprayParticles.age.resize(write);
}

void SplashingSpraySolver::updateSprayCloud() {
    grid.clearSources();
    grid.splatSpray(sprayParticles);
    grid.step(P);
}
