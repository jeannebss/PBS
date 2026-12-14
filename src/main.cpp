#include "app/App.h"
#include "gpu_context/CudaGLBuffer.h"
#include "gpu_context/GpuContext.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

GLuint compileShader(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compile error: %s\n", log);
        std::exit(EXIT_FAILURE);
    }
    return shader;
}

GLuint createProgram() {
    const char* vertexShader = R"(
#version 330 core
layout(location = 0) in vec3 position;
uniform vec4 tint;
out vec4 vertexTint;
void main() {
    vec2 projected = vec2(position.x / 4.0 * 2.0 - 1.0,
                          position.y / 4.0 * 2.0 - 1.0);
    gl_Position = vec4(projected, 0.0, 1.0);
    gl_PointSize = 5.0;
    vertexTint = tint;
}
)";
    const char* fragmentShader = R"(
#version 330 core
in vec4 vertexTint;
out vec4 outColor;
void main() {
    outColor = vertexTint;
}
)";
    GLuint program = glCreateProgram();
    GLuint vs = compileShader(GL_VERTEX_SHADER, vertexShader);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fragmentShader);
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    return program;
}

void drawArrays(GLuint vao, const CudaGLBuffer& buffer, GLsizei count,
                GLuint program, GLint tintLocation,
                float r, float g, float b) {
    if (count == 0)
        return;
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer.handle());
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glUniform4f(tintLocation, r, g, b, 1.0f);
    glDrawArrays(GL_POINTS, 0, count);
}

void glfwErrorCallback(int, const char* description) {
    std::fprintf(stderr, "GLFW error: %s\n", description);
}

} // namespace

int main() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit())
        return EXIT_FAILURE;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "Waterfall", nullptr, nullptr);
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

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    GpuContext gpuContext;
    const bool cudaInteropAvailable = gpuContext.initialize();
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (!cudaInteropAvailable)
        std::fprintf(stderr,
                     "CUDA/OpenGL interop unavailable; using host-staged rendering: %s\n",
                     gpuContext.unavailableReason().c_str());
#endif

    App app;
    const bool backendAvailable = app.available();
    if (!backendAvailable) {
        std::fprintf(stderr,
                     "Simulation backend unavailable: %s\n",
                     app.unavailableReason().c_str());
    }
    Params& params = app.params();
    bool running = backendAvailable;
    bool stepRequested = false;
    int substeps = 1;
    float dt = static_cast<float>(params.dt);
    float gravity = static_cast<float>(params.gravity.y());
    float nu = static_cast<float>(params.nu);
    float drag = static_cast<float>(params.Cr);
    float airDensity = static_cast<float>(params.rhoAir);
    float sprayLifetime = static_cast<float>(params.sprayLifetime);
    float cloudBuoyancy = static_cast<float>(params.cloudBuoyancy);

    GLuint program = createProgram();
    glUseProgram(program);
    GLint tintLocation = glGetUniformLocation(program, "tint");
    GLuint vao, terrainBuffer;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &terrainBuffer);

    const SimulationView& initialView = app.view(MemorySpace::Host);
    CudaGLBuffer waterBuffer;
    CudaGLBuffer sprayBuffer;
    CudaGLBuffer cloudBuffer;
    std::string bufferError;
    std::string interopBufferError;
    const std::size_t waterCapacity = std::max(
        params.maxParticles, initialView.waterCount) * 3 * sizeof(float);
    const std::size_t sprayCapacity =
        std::max<std::size_t>(1, params.maxSpray) * 3 * sizeof(float);
    const std::size_t cloudCapacity =
        initialView.cloudDensity.length * 3 * sizeof(float);
    bool renderBuffersReady =
        waterBuffer.create(gpuContext, waterCapacity, bufferError);
    if (renderBuffersReady && cudaInteropAvailable &&
        !waterBuffer.supportsDeviceUpload())
        interopBufferError = bufferError;
    if (renderBuffersReady)
        renderBuffersReady =
            sprayBuffer.create(gpuContext, sprayCapacity, bufferError);
    if (renderBuffersReady && cudaInteropAvailable &&
        !sprayBuffer.supportsDeviceUpload()) {
        if (!interopBufferError.empty())
            interopBufferError += "; ";
        interopBufferError += bufferError;
    }
    if (renderBuffersReady)
        renderBuffersReady = cloudBuffer.create(
            gpuContext, cloudCapacity, bufferError, false);
    if (!renderBuffersReady)
        std::fprintf(stderr, "Render buffer initialization failed: %s\n",
                     bufferError.c_str());

    const bool useDeviceViews =
        cudaInteropAvailable && waterBuffer.supportsDeviceUpload() &&
        sprayBuffer.supportsDeviceUpload();
    if (cudaInteropAvailable && !useDeviceViews) {
        std::fprintf(stderr,
                     "CUDA/OpenGL buffer registration failed; using host-staged rendering: %s\n",
                     interopBufferError.c_str());
    }

    const std::vector<float> terrainPositions = {
        -0.10f, 0.20f, -0.02f, 1.00f, 0.20f, -0.02f, 1.00f, 3.00f, -0.02f,
        -0.10f, 0.20f, -0.02f, 1.00f, 3.00f, -0.02f, -0.10f, 3.00f, -0.02f,
        1.00f, 0.00f, -0.02f, 4.00f, 0.00f, -0.02f, 4.00f, 0.20f, -0.02f,
        1.00f, 0.00f, -0.02f, 4.00f, 0.20f, -0.02f, 1.00f, 0.20f, -0.02f,
    };

    int exitCode = renderBuffersReady ? EXIT_SUCCESS : EXIT_FAILURE;
    while (renderBuffersReady && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int framebufferWidth, framebufferHeight;
        glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
        glViewport(0, 0, framebufferWidth, framebufferHeight);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowSize(ImVec2(300, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("Simulation");
        if (!backendAvailable)
            ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                               "Backend unavailable");
        ImGui::Checkbox("Running", &running);
        ImGui::SliderInt("Substeps/frame", &substeps, 1, 20);
        ImGui::Separator();
        ImGui::SliderFloat("Timestep", &dt, 0.0001f, 0.01f);
        ImGui::SliderFloat("Gravity", &gravity, -20.0f, 20.0f);
        ImGui::SliderFloat("SPH viscosity", &nu, 0.0f, 0.5f);
        ImGui::SliderFloat("Drag coefficient", &drag, 0.0f, 2.0f);
        ImGui::SliderFloat("Air density", &airDensity, 0.0f, 3.0f);
        ImGui::SliderFloat("Spray lifetime", &sprayLifetime, 0.1f, 5.0f);
        ImGui::SliderFloat("Cloud buoyancy", &cloudBuoyancy, 0.0f, 0.02f);
        if (ImGui::Button("Step"))
            stepRequested = true;
        ImGui::SameLine();
        if (ImGui::Button("Reset") && backendAvailable)
            app.reset();
        ImGui::End();

        params.dt = dt;
        params.gravity.y() = gravity;
        params.nu = nu;
        params.Cr = drag;
        params.rhoAir = airDensity;
        params.sprayLifetime = sprayLifetime;
        params.cloudBuoyancy = cloudBuoyancy;

        if (backendAvailable && (running || stepRequested)) {
            int count = running ? substeps : 1;
            for (int i = 0; i < count; ++i)
                app.step();
            stepRequested = false;
        }

        const SimulationView* view = &app.view(
            useDeviceViews ? MemorySpace::ComputeDevice : MemorySpace::Host);
        std::vector<float> cloudPositions;
        const auto buildCloudPositions =
            [&](const SimulationView& simulationView) {
                cloudPositions.clear();
                cloudPositions.reserve(simulationView.cloudDensity.length * 3);
                if (simulationView.cloudDensity.memorySpace != MemorySpace::Host ||
                    !simulationView.cloudDensity.data)
                    return;
                for (int k = 0; k < simulationView.cloudNz; ++k)
                    for (int j = 0; j < simulationView.cloudNy; ++j)
                        for (int i = 0; i < simulationView.cloudNx; ++i) {
                            const float density =
                                simulationView.cloudDensity.data[
                                    i + simulationView.cloudNx *
                                            (j + simulationView.cloudNy * k)];
                            if (density > 0.001f)
                                cloudPositions.insert(
                                    cloudPositions.end(),
                                    {(i + 0.5f) * static_cast<float>(
                                         simulationView.cloudSpacing),
                                     (j + 0.5f) * static_cast<float>(
                                         simulationView.cloudSpacing),
                                     (k + 0.5f) * static_cast<float>(
                                         simulationView.cloudSpacing)});
                        }
            };
        const auto uploadFrame =
            [&](const SimulationView& simulationView, std::string& error) {
                if (!waterBuffer.upload(simulationView.waterPositions, error) ||
                    !sprayBuffer.upload(simulationView.sprayPositions, error))
                    return false;
                const FloatArrayView cloudView{
                    cloudPositions.data(), cloudPositions.size(),
                    MemorySpace::Host};
                return cloudBuffer.upload(cloudView, error);
            };
        buildCloudPositions(*view);
        std::string uploadError;
        bool uploaded = uploadFrame(*view, uploadError);
        if (!uploaded && useDeviceViews) {
            std::fprintf(stderr,
                         "CUDA/OpenGL upload failed; retrying with host-staged views: %s\n",
                         uploadError.c_str());
            view = &app.view(MemorySpace::Host);
            buildCloudPositions(*view);
            uploaded = uploadFrame(*view, uploadError);
        }
        if (!uploaded) {
            std::fprintf(stderr, "Render data upload failed: %s\n",
                         uploadError.c_str());
            exitCode = EXIT_FAILURE;
            break;
        }

        glClearColor(0.04f, 0.055f, 0.08f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_PROGRAM_POINT_SIZE);
        glUseProgram(program);

        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, terrainBuffer);
        glBufferData(GL_ARRAY_BUFFER, terrainPositions.size() * sizeof(float),
                     terrainPositions.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glUniform4f(tintLocation, 0.42f, 0.38f, 0.32f, 1.0f);
        glDrawArrays(GL_TRIANGLES, 0,
                     static_cast<GLsizei>(terrainPositions.size() / 3));

        drawArrays(vao, cloudBuffer,
                   static_cast<GLsizei>(cloudPositions.size() / 3),
                   program, tintLocation, 0.55f, 0.75f, 1.0f);
        drawArrays(vao, sprayBuffer,
                   static_cast<GLsizei>(view->sprayCount),
                   program, tintLocation, 0.75f, 0.92f, 1.0f);
        drawArrays(vao, waterBuffer,
                   static_cast<GLsizei>(view->waterCount),
                   program, tintLocation, 0.08f, 0.45f, 0.95f);

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    std::string cleanupError;
    const auto releaseBuffer = [&](CudaGLBuffer& buffer, const char* name) {
        if (!buffer.release(cleanupError)) {
            std::fprintf(stderr, "%s buffer release failed: %s\n", name,
                         cleanupError.c_str());
            exitCode = EXIT_FAILURE;
        }
    };
    releaseBuffer(waterBuffer, "Water");
    releaseBuffer(sprayBuffer, "Spray");
    releaseBuffer(cloudBuffer, "Cloud");
    if (!gpuContext.shutdown(cleanupError)) {
        std::fprintf(stderr, "CUDA/OpenGL context shutdown failed: %s\n",
                     cleanupError.c_str());
        exitCode = EXIT_FAILURE;
    }
    releaseBuffer(waterBuffer, "Water");
    releaseBuffer(sprayBuffer, "Spray");
    releaseBuffer(cloudBuffer, "Cloud");
    glDeleteBuffers(1, &terrainBuffer);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(program);
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}
