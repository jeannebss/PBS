#include "app/App.h"

#include <cstdio>

App::App()
    : m_renderParams(),
      m_window(m_renderParams),
      m_gpu(),
      m_sim([this]() -> gpu_context::GpuContext& {
          if (m_window.isValid()) {
              m_gpu.initWithCurrentGLContext();
          }
          return m_gpu;
      }()) {
    if (m_window.isValid()) {
        m_renderer = std::make_unique<render::Renderer>(m_renderParams, m_gpu, m_sim.scene());
    }
}

App::~App() = default;

int App::run() {
    if (!m_window.isValid() || !m_renderer) {
        return 1;
    }
    if (!m_sim.available()) {
        std::fprintf(stderr,
                     "Waterfall: no CUDA device is available. The simulation requires a "
                     "CUDA-capable GPU.\n");
        return 1;
    }

    while (!m_window.shouldClose()) {
        m_window.beginFrame();

        m_renderer->drawGui(m_sim);

        if (m_renderParams.running || m_renderParams.stepRequested) {
            const int stepCount = m_renderParams.running ? m_renderParams.substepsPerFrame : 1;
            for (int step = 0; step < stepCount; ++step) {
                m_sim.step();
            }
            m_renderParams.stepRequested = false;
        }

        m_renderer->draw(m_sim.gpuView(), m_sim);

        m_window.endFrame();
    }

    return 0;
}

waterfall::Params& App::simParams() {
    return m_sim.params();
}

render::RenderParams& App::renderParams() {
    return m_renderParams;
}
