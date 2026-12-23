#pragma once

#include "gpu_context/CudaGLBuffer.h"
#include "render/WaterSurface.h"
#include "sim/Params.h"
#include "sim/Types.h"

#include <cstddef>
#include <string>
#include <vector>

class GpuContext;
struct GLFWwindow;

class Renderer {
public:
    Renderer() = default;
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool initialize(GpuContext& gpuContext, const Params& params,
                    const SimulationView& initialView,
                    bool cudaInteropAvailable, std::string& error);
    bool upload(const SimulationView& view, std::string& error);
    void draw(const SimulationView& view, int framebufferWidth,
              int framebufferHeight);
    bool shutdown(std::string& error);

    bool usesDeviceViews() const;
    // Multiplies the opacity of every drawn cloud cell; clamped to [0, 1].
    void setCloudOpacity(float opacity);
    void setCloudExtinction(float extinction);
    // Screen-space surfaces for the water and the spray on, or both drawn as
    // point sprites.
    void setWaterSurface(bool enabled);
    void zoom(float offset);
    void updateCameraInput(GLFWwindow* window, int framebufferHeight,
                           bool captureMouse);

private:
    CudaGLBuffer waterBuffer;
    CudaGLBuffer sprayBuffer;
    CudaGLBuffer cloudBuffer;
    WaterSurface waterSurface;
    WaterSurface spraySurface;
    bool waterSurfaceEnabled = true;
    std::vector<float> cloudPositions;
    unsigned int program = 0;
    unsigned int vao = 0;
    unsigned int terrainBuffer = 0;
    unsigned int terrainNormalBuffer = 0;
    unsigned int terrainIndexBuffer = 0;
    unsigned int axisBuffer = 0;
    int terrainIndexCount = 0;
    int tintLocation = -1;
    int particleShapeLocation = -1;
    int particleDiameterLocation = -1;
    int cloudModeLocation = -1;
    int viewProjectionLocation = -1;
    int lightingLocation = -1;
    int pointScaleLocation = -1;
    float axisLineWidth = 1.0f;
    float cloudOpacity = 1.0f;
    float cloudExtinction = 6.0f;
    struct Camera {
        // Aims at half the cliff height so the whole fall is in view.
        float target[3] = {
            2.0f, static_cast<float>(0.5 * SceneGeometry::kCliffTopY), 0.8f};
        float yaw = 0.8f;
        float pitch = 0.4f;
        float distance = 8.0f;
    };
    Camera camera;
};
