#include "sim/Simulation.h"

Simulation::Simulation()
    : P(),
      scene(),
      water(),
      spray(),
      grid(P),
      injector(P, water, scene),
      sph(P, water, scene),
      spraySolver(P, water, grid, spray, scene) {
    grid.setSolids([this](const Eigen::Vector3d& position) {
        Eigen::Vector3d closest;
        Eigen::Vector3d normal;
        return scene.insideSolid(position, closest, normal) ? -1.0 : 1.0;
    });

    reset();
}

void Simulation::reset() {
    water.x.clear();
    water.v.clear();
    water.a.clear();
    water.rho.clear();
    water.p.clear();
    water.type.clear();

    spray.x.clear();
    spray.v.clear();
    spray.age.clear();

    grid.clearSources();
    injector.prefill();
}

void Simulation::step() {
    injector.step();
    injector.holdInlet();
    sph.step();
    injector.drainBasin();
    spraySolver.step();
}

Params& Simulation::params() {
    return P;
}

const Params& Simulation::params() const {
    return P;
}

WaterParticles& Simulation::waterParticles() {
    return water;
}

SprayParticles& Simulation::sprayParticles() {
    return spray;
}

MACGrid& Simulation::sprayCloud() {
    return grid;
}
