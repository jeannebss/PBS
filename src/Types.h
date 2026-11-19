#pragma once
#include <Eigen/Dense>
#include <vector>

enum class PType { Main, Surface, Isolated };

struct WaterParticles {
    std::vector<Eigen::Vector3d> x, v;
    std::vector<Eigen::Vector3d> a;
    std::vector<double> rho, p;
    std::vector<PType> type;
    size_t size() const { return x.size(); }

    void addParticle(const Eigen::Vector3d& pos, const Eigen::Vector3d& vel,
                     PType t = PType::Main) {
        x.push_back(pos);
        v.push_back(vel);
        a.push_back(Eigen::Vector3d::Zero());
        rho.push_back(0.0);
        p.push_back(0.0);
        type.push_back(t);
    }
};

struct SprayParticles {
    std::vector<Eigen::Vector3d> x, v;
    std::vector<double> age;
    size_t size() const { return x.size(); }
};