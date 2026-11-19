#include "SPHSolver.h"

SPH::SPH(const Params& P) : kernel(P.re(), P.dim), P(P) {

}

void SPH::computeDensities(WaterParticles& water) {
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
    }
}

void SPH::computeAccelerations(WaterParticles& water) {
    double mass = P.mass();
    for (size_t i = 0;i < water.size();++i) {
        Eigen::Vector3d gradP = Eigen::Vector3d::Zero();
        Eigen::Vector3d lapU  = Eigen::Vector3d::Zero();
        for (size_t j = 0; j < water.size();++j) {
            Eigen::Vector3d rij = water.x[i] - water.x[j];
            gradP += mass * (water.p[i] + water.p[j]) / (2 * water.rho[j]) * kernel.DWp(rij);
            lapU  += mass * (water.v[j] - water.v[i]) / water.rho[j] * kernel.DWv(rij);
        }
        water.a[i] += -gradP / water.rho[i] + P.nu * lapU + P.gravity;
    }
}

void SPH::integrate(WaterParticles& water) {
    for (size_t i = 0;i < water.size();++i) {
        water.v[i] += water.a[i] * P.dt;
        water.x[i] += water.v[i] * P.dt;
    }
}