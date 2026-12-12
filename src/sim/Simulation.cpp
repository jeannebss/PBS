#include "sim/Simulation.h"

namespace {
void packPositions(const std::vector<Eigen::Vector3d>& src, std::vector<float>& dst) {
    dst.resize(src.size() * 3);
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[3 * i + 0] = static_cast<float>(src[i].x());
        dst[3 * i + 1] = static_cast<float>(src[i].y());
        dst[3 * i + 2] = static_cast<float>(src[i].z());
    }
}
} // namespace

Simulation::Simulation(gpu_context::GpuContext& gpu)
    : m_gpu(gpu),
      P(),
      m_scene(),
      water(),
      spray(),
      grid(P),
      injector(P, water, m_scene),
      sph(P, water, m_scene),
      spraySolver(P, water, grid, spray, m_scene) {
    grid.setSolids([this](const Eigen::Vector3d& position) {
        Eigen::Vector3d closest;
        Eigen::Vector3d normal;
        return m_scene.insideSolid(position, closest, normal) ? -1.0 : 1.0;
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
    syncGpuBuffers();
}

void Simulation::step() {
    injector.step();
    injector.holdInlet();
    sph.step();
    injector.drainBasin();
    spraySolver.step();
    syncGpuBuffers();
}

void Simulation::syncGpuBuffers() {
    packPositions(water.x, m_waterPosStaging);
    if (!m_waterPosStaging.empty()) {
        m_waterPosDevice.upload(m_waterPosStaging.data(),
                                m_waterPosStaging.size() * sizeof(float), m_gpu);
    }

    packPositions(spray.x, m_sprayPosStaging);
    if (!m_sprayPosStaging.empty()) {
        m_sprayPosDevice.upload(m_sprayPosStaging.data(),
                                m_sprayPosStaging.size() * sizeof(float), m_gpu);
    }

    const std::vector<double>& density = grid.density();
    m_cloudDensityStaging.resize(density.size());
    for (std::size_t i = 0; i < density.size(); ++i) {
        m_cloudDensityStaging[i] = static_cast<float>(density[i]);
    }
    if (!m_cloudDensityStaging.empty()) {
        m_cloudDensityDevice.upload(m_cloudDensityStaging.data(),
                                    m_cloudDensityStaging.size() * sizeof(float), m_gpu);
    }
}

Params& Simulation::params() {
    return P;
}

const Params& Simulation::params() const {
    return P;
}

const Scene& Simulation::scene() const {
    return m_scene;
}

SimGpuView Simulation::gpuView() const {
    SimGpuView view{};
    view.water.positions = static_cast<const float*>(m_waterPosDevice.devicePtr());
    view.water.count = water.size();

    view.spray.positions = static_cast<const float*>(m_sprayPosDevice.devicePtr());
    view.spray.count = spray.size();

    view.cloud.density = static_cast<const float*>(m_cloudDensityDevice.devicePtr());
    view.cloud.nx = P.nx;
    view.cloud.ny = P.ny;
    view.cloud.nz = P.nz;
    view.cloud.cellSize = static_cast<float>(P.gridH);
    return view;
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
