#pragma once

#include "render/RenderParams.h"

struct GLFWwindow;

namespace render {

// Owns the GLFW window, OpenGL 3.3 context (via GLAD), and ImGui platform/renderer backends.
class Window {
public:
    explicit Window(RenderParams& params);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    bool isValid() const;
    bool shouldClose() const;

    void beginFrame();
    void endFrame();

    RenderParams& params();
    const RenderParams& params() const;
    GLFWwindow* handle() const;

private:
    RenderParams& m_params;
    GLFWwindow* m_window = nullptr;
    bool m_imguiInitialized = false;
    bool m_glfwInitialized = false;
};

} // namespace render
