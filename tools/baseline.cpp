#include "sim/Simulation.h"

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

    const SimulationView& view = simulation.view();
    double centroidX = 0.0;
    double centroidY = 0.0;
    double centroidZ = 0.0;
    double maxSpeed = 0.0;
    for (std::size_t i = 0; i < view.waterCount; ++i) {
        const float x = view.waterPositions.data[i * 3];
        const float y = view.waterPositions.data[i * 3 + 1];
        const float z = view.waterPositions.data[i * 3 + 2];
        centroidX += x;
        centroidY += y;
        centroidZ += z;
    }
    for (std::size_t i = 0; i + 2 < view.waterVelocities.length; i += 3) {
        const double vx = view.waterVelocities.data[i];
        const double vy = view.waterVelocities.data[i + 1];
        const double vz = view.waterVelocities.data[i + 2];
        maxSpeed = std::max(maxSpeed, std::sqrt(vx * vx + vy * vy + vz * vz));
    }
    if (view.waterCount != 0) {
        centroidX /= static_cast<double>(view.waterCount);
        centroidY /= static_cast<double>(view.waterCount);
        centroidZ /= static_cast<double>(view.waterCount);
    }

    double cloudDensityTotal = 0.0;
    for (std::size_t i = 0; i < view.cloudDensity.length; ++i)
        cloudDensityTotal += view.cloudDensity.data[i];

    std::cout << std::fixed << std::setprecision(9)
              << "fixed_seed=" << fixedSeed << '\n'
              << "steps=" << steps << '\n'
              << "water_count=" << view.waterCount << '\n'
              << "spray_count=" << view.sprayCount << '\n'
              << "centroid=" << centroidX << ',' << centroidY << ',' << centroidZ << '\n'
              << "max_speed=" << maxSpeed << '\n'
              << "cloud_density_total=" << cloudDensityTotal << '\n';
}
