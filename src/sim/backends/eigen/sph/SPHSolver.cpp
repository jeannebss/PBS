#include "SPHSolver.h"
#include <algorithm>
#include <cmath>

SPH::SPH(const Params& P, WaterParticles& water, const Scene& scene)
    : kernel(P.re(), P.dim), P(P), water(water), scene(scene) {
    Vec3 boxSize = P.boxMax - P.boxMin;
    nx = static_cast<int>(std::ceil(boxSize.x() / P.re()));
    ny = static_cast<int>(std::ceil(boxSize.y() / P.re()));
    nz = P.dim == 2 ? 1 : static_cast<int>(std::ceil(boxSize.z() / P.re()));
    cells.resize(static_cast<size_t>(nx) * ny * nz);
}

int SPH::cellIndex(const Vec3& x, int di, int dj, int dk) const {
    Vec3 gridPos = (x - P.boxMin) / P.re();
    int i = std::clamp(static_cast<int>(std::floor(gridPos.x())), 0, nx - 1) + di;
    int j = std::clamp(static_cast<int>(std::floor(gridPos.y())), 0, ny - 1) + dj;
    int k = std::clamp(static_cast<int>(std::floor(gridPos.z())), 0, nz - 1) + dk;
    if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz)
        return -1;
    return (k * ny + j) * nx + i;
}

std::vector<int> SPH::neighborCells(const Vec3& x) const {
    std::vector<int> result;
    int dkMax = P.dim == 2 ? 0 : 1;
    for (int dk = -dkMax; dk <= dkMax; ++dk)
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di) {
                int cell = cellIndex(x, di, dj, dk);
                if (cell >= 0)
                    result.push_back(cell);
            }
    return result;
}

void SPH::buildCells() {
    for (auto& cell : cells)
        cell.clear();
    for (size_t i = 0; i < water.size(); ++i)
        cells[cellIndex(water.x[i])].push_back(i);
}

void SPH::computeDensities() {
    double mass = P.mass();
    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(water.size()); ++i) {
        double density = 0;
        for (int cell : neighborCells(water.x[i]))
            for (size_t j : cells[cell])
                density += mass * kernel.Wd(water.x[i] - water.x[j]);
        water.rho[i] = density;
        water.p[i] = 0;
        if (density >= P.rho0)
            water.p[i] = P.gasK * (density - P.rho0);
        if (density < P.rhoIso())
            water.type[i] = PType::Isolated;
        else if (density < P.rhoSur())
            water.type[i] = PType::Surface;
        else
            water.type[i] = PType::Main;
    }
}

void SPH::computeAccelerations() {
    double mass = P.mass();

    double Dp = P.spacing;
    double Vp = std::numbers::pi * Dp * Dp * Dp / 6;

    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(water.size()); ++i) {
        Vec3 gradP = Vec3{};
        Vec3 lapU  = Vec3{};
        for (int cell : neighborCells(water.x[i]))
            for (size_t j : cells[cell]) {
                Vec3 rij = water.x[i] - water.x[j];
                gradP += mass * (water.p[i] + water.p[j]) / (2 * water.rho[j]) * kernel.DWp(rij);
                lapU  += mass * (water.v[j] - water.v[i]) / water.rho[j] * kernel.DWv(rij);
            }
        Vec3 Fair = -0.5 * std::numbers::pi * (Dp / 2) * (Dp / 2) * P.rhoAir * P.Cr
                               * water.v[i].norm() * water.v[i];

        Vec3 f = P.gravity + Fair / (P.rho0 * Vp);
        water.a[i] += -gradP / water.rho[i] + P.nu * lapU + f;
    }
}

void SPH::integrate() {
    for (size_t i = 0;i < water.size();++i) {
        water.v[i] += water.a[i] * P.dt;
        water.x[i] += water.v[i] * P.dt;
    }
}

void SPH::handleBoundaries(const std::vector<Vec3>& previousPositions) {
    for (size_t i = 0; i < water.size(); ++i) {
        for (int dim = 0; dim < P.dim; ++dim) {
            if (water.x[i][dim] < P.boxMin[dim]) {
                water.x[i][dim] = P.boxMin[dim];
                if (water.v[i][dim] < 0)
                    water.v[i][dim] *= -P.wallDamping;
            }
            else if (water.x[i][dim] > P.boxMax[dim]) {
                water.x[i][dim] = P.boxMax[dim];
                if (water.v[i][dim] > 0)
                    water.v[i][dim] *= -P.wallDamping;
            }
        }

        Vec3 closest, normal;
        if (scene.segmentIntersectsSolid(previousPositions[i], water.x[i],
                                         closest, normal) ||
            scene.insideSolid(water.x[i], closest, normal)) {
            water.x[i] = closest;
            double vn = water.v[i].dot(normal);
            if (vn < 0)
                water.v[i] -= (1 + P.wallDamping) * vn * normal;
        }
    }
}

void SPH::step() {
    for (size_t i = 0; i < water.size(); ++i)
        water.a[i] = Vec3{};
    buildCells();
    computeDensities();
    computeAccelerations();
    const std::vector<Vec3> previousPositions = water.x;
    integrate();
    handleBoundaries(previousPositions);
}