#include "SPHSolver.h"

SPH::SPH(const Params& P, WaterParticles& water, const Scene& scene)
    : kernel(P.re(), P.dim), P(P), water(water), scene(scene) {

}

void SPH::computeDensities() {
    double mass = P.mass();
    for (size_t i = 0;i < water.size();++i) {
        double density = 0;
        for (size_t j = 0; j < water.size();++j) {
            density += mass * kernel.Wd(water.x[i] - water.x[j]);
        }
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

    for (size_t i = 0;i < water.size();++i) {
        Eigen::Vector3d gradP = Eigen::Vector3d::Zero();
        Eigen::Vector3d lapU  = Eigen::Vector3d::Zero();
        for (size_t j = 0; j < water.size();++j) {
            Eigen::Vector3d rij = water.x[i] - water.x[j];
            gradP += mass * (water.p[i] + water.p[j]) / (2 * water.rho[j]) * kernel.DWp(rij);
            lapU  += mass * (water.v[j] - water.v[i]) / water.rho[j] * kernel.DWv(rij);
        }
        Eigen::Vector3d Fair = -0.5 * std::numbers::pi * (Dp / 2) * (Dp / 2) * P.rhoAir * P.Cr
                               * water.v[i].norm() * water.v[i];

        Eigen::Vector3d f = P.gravity + Fair / (P.rho0 * Vp);
        water.a[i] += -gradP / water.rho[i] + P.nu * lapU + f;
    }
}

void SPH::integrate() {
    for (size_t i = 0;i < water.size();++i) {
        water.v[i] += water.a[i] * P.dt;
        Eigen::Vector3d from = water.x[i];
        water.x[i] += water.v[i] * P.dt;
        Eigen::Vector3d closest, normal;
        if (scene.segmentIntersectsSolid(from, water.x[i], closest, normal)) {
            water.x[i] = closest;
            double vn = water.v[i].dot(normal);
            if (vn < 0.0)
                water.v[i] -= (1.0 + P.wallDamping) * vn * normal;
        }
    }
}

void SPH::handleBoundaries() {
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

        Eigen::Vector3d closest, normal;
        if (scene.insideSolid(water.x[i], closest, normal)) {
            water.x[i] = closest;
            double vn = water.v[i].dot(normal);
            if (vn < 0)
                water.v[i] -= (1 + P.wallDamping) * vn * normal;
        }
    }
}

void SPH::step() {
    for (size_t i = 0; i < water.size(); ++i)
        water.a[i] = Eigen::Vector3d::Zero();
    computeDensities();
    computeAccelerations();
    integrate();
    handleBoundaries();
}