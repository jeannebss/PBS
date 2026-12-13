#pragma once
#include "Kernels.h"
#include "Params.h"
#include "Scene.h"
#include "Types.h"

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

        int cellIndex(const Eigen::Vector3d& x, int di = 0, int dj = 0, int dk = 0) const;
        std::vector<int> neighborCells(const Eigen::Vector3d& x) const;
        void buildCells();
        void computeDensities();
        void computeAccelerations();
        void integrate();
        void handleBoundaries();
};