#include "Injection.h"

Injector::Injector(const Params& P, WaterParticles& water) : P(P), water(water) {
    injectDt = P.flowColumnGap * P.spacing / P.flowVelocity.norm();
    clock = injectDt;
}

void Injector::step() {
    clock += P.dt;
    while (clock >= injectDt) {
        injectColumn();
        clock -= injectDt;
    }
}

void Injector::holdInlet() {
    double xMax = P.flowPos.x() + P.flowInletLength;
    double yMin = P.flowPos.y() - 0.5 * P.spacing;
    double yMax = P.flowPos.y() + (P.flowParticleNumber - 0.5) * P.spacing;
    for (size_t i = 0; i < water.size(); ++i) {
        const Eigen::Vector3d& x = water.x[i];
        if (x.x() < xMax && x.y() > yMin && x.y() < yMax)
            water.v[i] = P.flowVelocity;
    }
}

void Injector::prefill() {
    double xStart = P.flowPos.x() + P.flowColumnGap * P.spacing;
    double xEnd   = P.flowPos.x() + P.flowPrefillLength;
    for (double x = xStart; x <= xEnd; x += P.spacing) {
        double baseY = P.flowPos.y();   // TODO: sit on the terrain surface below x (from the Scene)
        for (int i = 0; i < P.flowParticleNumber; ++i) {
            Eigen::Vector3d pos(x, baseY + i * P.spacing, P.flowPos.z());
            water.addParticle(pos, P.flowVelocity);
        }
    }
}

void Injector::injectColumn() {
    for (int i = 0; i < P.flowParticleNumber; ++i) {
        water.addParticle(P.flowPos + Eigen::Vector3d(0, i * P.spacing, 0), P.flowVelocity);
    }
}
