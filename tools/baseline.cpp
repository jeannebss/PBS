#include "sim/Simulation.h"

#include <Eigen/Dense>
#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    const int steps = argc > 1 ? std::stoi(argv[1]) : 300;
    const unsigned fixedSeed = 0;
    Simulation simulation;
    simulation.params().dt = 0.002;

    for (int i = 0; i < steps; ++i)
        simulation.step();

    const WaterParticles& water = simulation.waterParticles();
    const SprayParticles& spray = simulation.sprayParticles();
    const MACGrid& grid = simulation.sprayCloud();

    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    double maxSpeed = 0.0;
    for (size_t i = 0; i < water.size(); ++i) {
        centroid += water.x[i];
        maxSpeed = std::max(maxSpeed, water.v[i].norm());
    }
    if (!water.size())
        centroid.setZero();
    else
        centroid /= static_cast<double>(water.size());

    double cloudDensityTotal = 0.0;
    for (double density : grid.density())
        cloudDensityTotal += density;

    std::cout << std::fixed << std::setprecision(9)
              << "fixed_seed=" << fixedSeed << '\n'
              << "steps=" << steps << '\n'
              << "water_count=" << water.size() << '\n'
              << "spray_count=" << spray.size() << '\n'
              << "centroid=" << centroid.x() << ',' << centroid.y() << ',' << centroid.z() << '\n'
              << "max_speed=" << maxSpeed << '\n'
              << "cloud_density_total=" << cloudDensityTotal << '\n';
}
