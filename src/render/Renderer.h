#pragma once

#include <cstddef>

#include "gpu_context/CudaGLBuffer.h"
#include "render/RenderParams.h"

class Simulation;

namespace waterfall {
struct Scene;
struct SimGpuView;
} // namespace waterfall

namespace gpu_context {
class GpuContext;
}

namespace render {

// Owns OpenGL shaders/VAOs, maps Simulation CUDA pointers into CUDA-OpenGL interop buffers,
// draws ImGui controls bound to Simulation::params(), and renders the scene.
class Renderer {
public:
    Renderer(RenderParams& params, gpu_context::GpuContext& gpu, const waterfall::Scene& scene);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void drawGui(Simulation& sim);
    void draw(const waterfall::SimGpuView& view, const Simulation& sim);

    RenderParams& params();
    const RenderParams& params() const;

private:
    void initShaders();
    void initTerrain(const waterfall::Scene& scene);
    void initParticleBuffers();
    void ensureCloudGrid(int nx, int ny, int nz, float cellSize);
    void release();

    RenderParams& m_params;
    gpu_context::GpuContext& m_gpu;

    unsigned int m_terrainProgram = 0;
    unsigned int m_particleProgram = 0;
    unsigned int m_cloudProgram = 0;

    unsigned int m_terrainVao = 0;
    unsigned int m_terrainVbo = 0;
    std::size_t m_terrainVertexCount = 0;

    unsigned int m_waterVao = 0;
    gpu_context::CudaGLBuffer m_waterBuffer;

    unsigned int m_sprayVao = 0;
    gpu_context::CudaGLBuffer m_sprayBuffer;

    unsigned int m_cloudVao = 0;
    unsigned int m_cloudCenterVbo = 0;
    gpu_context::CudaGLBuffer m_cloudDensityBuffer;
    int m_cloudNx = 0;
    int m_cloudNy = 0;
    int m_cloudNz = 0;
    float m_cloudCellSize = 0.0f;
};

} // namespace render
