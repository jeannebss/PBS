#include "app/App.h"

#include "gpu_context/GpuContext.h"
#include "render/Renderer.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void glfwErrorCallback(int, const char* description) {
    std::fprintf(stderr, "GLFW error: %s\n", description);
}

void scrollCallback(GLFWwindow* window, double, double yOffset) {
    if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse)
        return;
    auto* renderer =
        static_cast<Renderer*>(glfwGetWindowUserPointer(window));
    if (renderer)
        renderer->zoom(static_cast<float>(yOffset));
}

} // namespace

App::App() = default;

int App::run() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit())
        return EXIT_FAILURE;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window =
        glfwCreateWindow(1280, 720, "Waterfall", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    Renderer renderer;
    glfwSetWindowUserPointer(window, &renderer);
    glfwSetScrollCallback(window, scrollCallback);

    int exitCode = EXIT_SUCCESS;
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    const bool imguiGlfwReady = ImGui_ImplGlfw_InitForOpenGL(window, true);
    const bool imguiOpenGlReady =
        imguiGlfwReady && ImGui_ImplOpenGL3_Init("#version 330");
    if (!imguiGlfwReady || !imguiOpenGlReady) {
        std::fprintf(stderr, "Could not initialize Dear ImGui backends\n");
        exitCode = EXIT_FAILURE;
    }

    GpuContext gpuContext;
    const bool cudaInteropAvailable = gpuContext.initialize();
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (!cudaInteropAvailable)
        std::fprintf(stderr,
                     "CUDA/OpenGL interop unavailable; using host-staged rendering: %s\n",
                     gpuContext.unavailableReason().c_str());
#endif

    const bool backendAvailable = available();
    if (!backendAvailable)
        std::fprintf(stderr, "Simulation backend unavailable: %s\n",
                     unavailableReason().c_str());
    Params& simulationParams = params();
    const SimulationView& initialView = view(MemorySpace::Host);

    std::string rendererError;
    const bool rendererReady =
        imguiOpenGlReady &&
        renderer.initialize(gpuContext, simulationParams, initialView,
                            cudaInteropAvailable, rendererError);
    if (!rendererReady) {
        if (rendererError.empty())
            rendererError = "Renderer initialization was skipped";
        std::fprintf(stderr, "Renderer initialization failed: %s\n",
                     rendererError.c_str());
        exitCode = EXIT_FAILURE;
    }

    bool running = backendAvailable;
    bool stepRequested = false;
    int substeps = 1;
    float dt = static_cast<float>(simulationParams.dt);
    float gravity = static_cast<float>(simulationParams.gravity.y());
    float viscosity = static_cast<float>(simulationParams.nu);
    float drag = static_cast<float>(simulationParams.Cr);
    float airDensity = static_cast<float>(simulationParams.rhoAir);
    float sprayLifetime = static_cast<float>(simulationParams.sprayLifetime);
    float cloudBuoyancy = static_cast<float>(simulationParams.cloudBuoyancy);
    float cloudDamping = static_cast<float>(simulationParams.cloudDamping);
    float cloudExtinction =
        static_cast<float>(simulationParams.cloudExtinction);
    float cloudOpacity = static_cast<float>(simulationParams.cloudOpacity);
    bool waterSurface = true;

    while (rendererReady && exitCode == EXIT_SUCCESS &&
           !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int framebufferWidth;
        int framebufferHeight;
        glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
        if (framebufferWidth <= 0 || framebufferHeight <= 0) {
            glfwWaitEvents();
            continue;
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        renderer.updateCameraInput(window, framebufferHeight,
                                   ImGui::GetIO().WantCaptureMouse);

        ImGui::SetNextWindowSize(ImVec2(300, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("Simulation");
        ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
        ImGui::TextUnformatted(
            "Camera: left-drag orbit, right-drag pan, wheel zoom");
        ImGui::TextUnformatted("Axes: X red, Y green, Z blue");
        if (!backendAvailable)
            ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                               "Backend unavailable");
        ImGui::Checkbox("Running", &running);
        ImGui::SliderInt("Substeps/frame", &substeps, 1, 20);
        ImGui::Separator();
        ImGui::SliderFloat("Timestep", &dt, 0.0001f, 0.01f);
        ImGui::SliderFloat("Gravity", &gravity, -20.0f, 20.0f);
        ImGui::SliderFloat("SPH viscosity", &viscosity, 0.0f, 0.5f);
        ImGui::SliderFloat("Drag coefficient", &drag, 0.0f, 2.0f);
        ImGui::SliderFloat("Air density", &airDensity, 0.0f, 3.0f);
        ImGui::SliderFloat("Spray lifetime", &sprayLifetime, 0.1f, 5.0f);
        ImGui::SliderFloat("Cloud buoyancy", &cloudBuoyancy, 0.0f, 10.0f);
        ImGui::SliderFloat("Cloud damping", &cloudDamping, 0.0f, 10.0f);
        ImGui::SliderFloat("Cloud extinction", &cloudExtinction, 0.0f, 30.0f);
        ImGui::SliderFloat("Cloud opacity", &cloudOpacity, 0.0f, 1.0f);
        ImGui::Checkbox("Water surface", &waterSurface);
        if (ImGui::Button("Step"))
            stepRequested = true;
        ImGui::SameLine();
        if (ImGui::Button("Reset") && backendAvailable)
            reset();
        ImGui::End();

        simulationParams.dt = dt;
        simulationParams.gravity.y() = gravity;
        simulationParams.nu = viscosity;
        simulationParams.Cr = drag;
        simulationParams.rhoAir = airDensity;
        simulationParams.sprayLifetime = sprayLifetime;
        simulationParams.cloudBuoyancy = cloudBuoyancy;
        simulationParams.cloudDamping = cloudDamping;
        simulationParams.cloudExtinction = cloudExtinction;
        simulationParams.cloudOpacity = cloudOpacity;
        renderer.setCloudExtinction(cloudExtinction);
        renderer.setCloudOpacity(cloudOpacity);
        renderer.setWaterSurface(waterSurface);

        if (backendAvailable && (running || stepRequested)) {
            const int count = running ? substeps : 1;
            for (int i = 0; i < count; ++i)
                step();
            stepRequested = false;
        }

        const SimulationView* simulationView = &view(
            renderer.usesDeviceViews() ? MemorySpace::ComputeDevice
                                       : MemorySpace::Host);
        std::string uploadError;
        bool uploaded = renderer.upload(*simulationView, uploadError);
        if (!uploaded && renderer.usesDeviceViews()) {
            std::fprintf(stderr,
                         "CUDA/OpenGL upload failed; retrying with host-staged views: %s\n",
                         uploadError.c_str());
            simulationView = &view(MemorySpace::Host);
            uploaded = renderer.upload(*simulationView, uploadError);
        }
        if (!uploaded) {
            std::fprintf(stderr, "Render data upload failed: %s\n",
                         uploadError.c_str());
            exitCode = EXIT_FAILURE;
            break;
        }

        renderer.draw(*simulationView, framebufferWidth, framebufferHeight);
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    std::string cleanupError;
    if (!renderer.shutdown(cleanupError)) {
        std::fprintf(stderr, "Renderer cleanup failed: %s\n",
                     cleanupError.c_str());
        exitCode = EXIT_FAILURE;
    }
    if (!gpuContext.shutdown(cleanupError)) {
        std::fprintf(stderr, "CUDA/OpenGL context shutdown failed: %s\n",
                     cleanupError.c_str());
        exitCode = EXIT_FAILURE;
    }
    if (imguiOpenGlReady)
        ImGui_ImplOpenGL3_Shutdown();
    if (imguiGlfwReady)
        ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}

bool App::available() const {
    return simulation.available();
}

std::string App::unavailableReason() const {
    return simulation.unavailableReason();
}

Params& App::params() {
    return simulation.params();
}

const Params& App::params() const {
    return simulation.params();
}

void App::reset() {
    simulation.reset();
}

void App::step() {
    simulation.step();
}

const SimulationView& App::view(MemorySpace preferredMemorySpace) {
    return simulation.view(preferredMemorySpace);
}
