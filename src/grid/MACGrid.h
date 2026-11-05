#pragma once
#include "Params.h"
#include "Types.h"

class MACGrid {
public:
    explicit MACGrid(const Params& P);

    Eigen::Vector3d sampleVelocity(const Eigen::Vector3d& x) const;

    void clearSources();
    void splatSpray(const SprayParticles& s);

    void step(const Params& P);
};