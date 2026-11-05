#pragma once
#include <Eigen/Dense>
#include <vector>

enum class PType { Main, Surface, Isolated };

struct WaterParticles {
    std::vector<Eigen::Vector3d> x, v;
    std::vector<double> rho, p;
    std::vector<PType> type;
    size_t size() const { return x.size(); }
};

struct SprayParticles {
    std::vector<Eigen::Vector3d> x, v;
    std::vector<double> age;
    size_t size() const { return x.size(); }
};