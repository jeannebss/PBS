#include "Injection.h"
#include <algorithm>

Injector::Injector(const Params& P, WaterParticles& water, const Scene& scene)
    : P(P), water(water), scene(scene) {
    injectDt = P.flowColumnGap * P.spacing / P.flowVelocity.norm();
    clock = injectDt;
    layers = P.dim == 2 ? 1 : P.flowWidthNumber;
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
        double baseY = scene.surfaceY(x) + 0.5 * P.spacing;
        for (int i = 0; i < layers; ++i)
            for (int j = 0; j < P.flowParticleNumber; ++j) {
                Eigen::Vector3d pos(x, baseY + j * P.spacing, P.flowPos.z() + i * P.spacing);
                water.addParticle(pos, P.flowVelocity);
            }
    }
}

size_t Injector::drainBasin() {
    if (water.size() <= P.maxParticles) return 0;

    std::vector<std::pair<double, size_t>> basin;
    for (size_t i = 0; i < water.size(); ++i)
        if (water.x[i].x() > scene.cliffEdgeX()) basin.push_back({water.x[i].y(), i});

    std::sort(basin.begin(), basin.end());

    size_t excess = std::min(water.size() - P.maxParticles, basin.size());
    std::vector<bool> keep(water.size(), true);
    for (size_t k = 0; k < excess; ++k) keep[basin[k].second] = false;
    water.removeParticles(keep);
    return excess;
}

void Injector::injectColumn() {
    for (int i = 0; i < layers; ++i)
        for (int j = 0; j < P.flowParticleNumber; ++j)
            water.addParticle(P.flowPos + Eigen::Vector3d(0, j * P.spacing, i * P.spacing), P.flowVelocity);
}
