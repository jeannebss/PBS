#pragma once

#include <memory>

#include "gpu_context/GpuContext.h"
#include "render/RenderParams.h"
#include "render/Renderer.h"
#include "render/Window.h"
#include "sim/Simulation.h"

class App {
public:
    App();
    ~App();

    App(const App&) = delete;
    App& operator=(const App&) = delete;

    int run();

    waterfall::Params& simParams();
    render::RenderParams& renderParams();

private:
    render::RenderParams m_renderParams;
    render::Window m_window;
    gpu_context::GpuContext m_gpu;
    Simulation m_sim;
    std::unique_ptr<render::Renderer> m_renderer;
};
