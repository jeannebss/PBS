#pragma once

#include "sim/Types.h"
#include <cstddef>
#include <vector>

enum class PType { Main, Surface, Isolated };

struct WaterParticles {
    std::vector<Vec3> x, v, a;
    std::vector<double> rho, p;
    std::vector<PType> type;
    std::size_t size() const { return x.size(); }
    void addParticle(const Vec3& position, const Vec3& velocity, PType typeValue = PType::Main) {
        x.push_back(position);
        v.push_back(velocity);
        a.push_back(Vec3{});
        rho.push_back(0.0);
        p.push_back(0.0);
        type.push_back(typeValue);
    }
    void removeParticles(const std::vector<bool>& keep) {
        std::size_t write = 0;
        for (std::size_t read = 0; read < x.size(); ++read) {
            if (!keep[read])
                continue;
            x[write] = x[read];
            v[write] = v[read];
            a[write] = a[read];
            rho[write] = rho[read];
            p[write] = p[read];
            type[write] = type[read];
            ++write;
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
    std::vector<Vec3> x, v;
    std::vector<double> age;
    std::size_t size() const { return x.size(); }
};
