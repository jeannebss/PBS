#pragma once
#include "Kernels.h"
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/backends/eigen/Types.h"

class SPH{
    public:
        SPH(const Params& P, WaterParticles& water, const Scene& scene);
        void step();

    private:
        Kernel kernel;
        const Params& P;
        WaterParticles& water;
        const Scene& scene;

        int nx, ny, nz;
        std::vector<std::vector<size_t>> cells;

        int cellIndex(const Vec3& x, int di = 0, int dj = 0, int dk = 0) const;
        std::vector<int> neighborCells(const Vec3& x) const;
        void buildCells();
        void computeDensities();
        void computeAccelerations();
        void integrate();
        void handleBoundaries(const std::vector<Vec3>& previousPositions);
};