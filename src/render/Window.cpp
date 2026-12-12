#include "render/Window.h"

#include <cstdio>

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

namespace render {

namespace {
void onWindowSize(GLFWwindow* win, int width, int height) {
    auto* params = static_cast<RenderParams*>(glfwGetWindowUserPointer(win));
    if (params != nullptr) {
        params->windowWidth = width;
        params->windowHeight = height;
    }
}

void onFramebufferSize(GLFWwindow* win, int width, int height) {
    auto* params = static_cast<RenderParams*>(glfwGetWindowUserPointer(win));
    if (params != nullptr) {
        params->framebufferWidth = width;
        params->framebufferHeight = height;
    }
    glViewport(0, 0, width, height);
}
} // namespace

Window::Window(RenderParams& params) : m_params(params) {
    if (!glfwInit()) {
        std::fprintf(stderr, "[render::Window] Failed to initialize GLFW.\n");
        return;
    }
    m_glfwInitialized = true;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    m_window = glfwCreateWindow(m_params.windowWidth, m_params.windowHeight,
                                m_params.windowTitle.c_str(), nullptr, nullptr);
    if (m_window == nullptr) {
        std::fprintf(stderr, "[render::Window] Failed to create GLFW window.\n");
        return;
    }

    glfwMakeContextCurrent(m_window);
    glfwSwapInterval(m_params.vsync ? 1 : 0);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        std::fprintf(stderr, "[render::Window] Failed to initialize GLAD.\n");
        glfwDestroyWindow(m_window);
        m_window = nullptr;
        return;
    }

    glfwSetWindowUserPointer(m_window, &m_params);
    glfwSetWindowSizeCallback(m_window, onWindowSize);
    glfwSetFramebufferSizeCallback(m_window, onFramebufferSize);

    glfwGetWindowSize(m_window, &m_params.windowWidth, &m_params.windowHeight);
    glfwGetFramebufferSize(m_window, &m_params.framebufferWidth, &m_params.framebufferHeight);
    glViewport(0, 0, m_params.framebufferWidth, m_params.framebufferHeight);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(m_window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
    m_imguiInitialized = true;
}

Window::~Window() {
    if (m_imguiInitialized) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        m_imguiInitialized = false;
    }
    if (m_window != nullptr) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;
    }
    if (m_glfwInitialized) {
        glfwTerminate();
        m_glfwInitialized = false;
    }
}

bool Window::isValid() const {
    return m_window != nullptr && m_imguiInitialized;
}

bool Window::shouldClose() const {
    return m_window == nullptr || glfwWindowShouldClose(m_window) != 0;
}

void Window::beginFrame() {
    glfwPollEvents();

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void Window::endFrame() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(m_window);
}

RenderParams& Window::params() {
    return m_params;
}

const RenderParams& Window::params() const {
    return m_params;
}

GLFWwindow* Window::handle() const {
    return m_window;
}

} // namespace render
