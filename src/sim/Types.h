#pragma once
#include <Eigen/Dense>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

enum class PType : std::uint8_t { Main, Surface, Isolated };

// Non-owning CUDA device pointer views exposed by Simulation to Renderer.
// Packed float3 layout (x, y, z) keeps render and gpu_context decoupled from Eigen.
struct WaterGpuView {
    const float* positions = nullptr;
    std::size_t count = 0;
};

struct SprayGpuView {
    const float* positions = nullptr;
    std::size_t count = 0;
};

struct CloudGpuView {
    const float* density = nullptr;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    float cellSize = 0.0f;
};

struct SimGpuView {
    WaterGpuView water;
    SprayGpuView spray;
    CloudGpuView cloud;
};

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
    void removeParticles(const std::vector<bool>& keep) {
        assert(v.size() == x.size());
        assert(a.size() == x.size());
        assert(rho.size() == x.size());
        assert(p.size() == x.size());
        assert(type.size() == x.size());
        assert(keep.size() == x.size());

        size_t write = 0;
        for (size_t read = 0; read < x.size(); ++read) {
            if (keep[read]) {
                x[write] = x[read];
                v[write] = v[read];
                a[write] = a[read];
                rho[write] = rho[read];
                p[write] = p[read];
                type[write] = type[read];
                write += 1;
            }
        }
        x.resize(write);
        v.resize(write);
        a.resize(write);
        rho.resize(write);
        p.resize(write);
        type.resize(write);
    }
};

struct SprayParticles {
    std::vector<Eigen::Vector3d> x, v;
    std::vector<double> age;
    size_t size() const { return x.size(); }
};