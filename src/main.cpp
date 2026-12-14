#include "app/App.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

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

void drawArrays(GLuint vao, GLuint buffer, const std::vector<float>& data,
                GLsizei count, GLuint program, GLint tintLocation,
                float r, float g, float b) {
    if (count == 0)
        return;
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, data.size() * sizeof(float), data.data(), GL_DYNAMIC_DRAW);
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
    GLuint vao, waterBuffer, sprayBuffer, cloudBuffer, terrainBuffer;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &waterBuffer);
    glGenBuffers(1, &sprayBuffer);
    glGenBuffers(1, &cloudBuffer);
    glGenBuffers(1, &terrainBuffer);

    const std::vector<float> terrainPositions = {
        -0.10f, 0.20f, -0.02f, 1.00f, 0.20f, -0.02f, 1.00f, 3.00f, -0.02f,
        -0.10f, 0.20f, -0.02f, 1.00f, 3.00f, -0.02f, -0.10f, 3.00f, -0.02f,
        1.00f, 0.00f, -0.02f, 4.00f, 0.00f, -0.02f, 4.00f, 0.20f, -0.02f,
        1.00f, 0.00f, -0.02f, 4.00f, 0.20f, -0.02f, 1.00f, 0.20f, -0.02f,
    };

    while (!glfwWindowShouldClose(window)) {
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

        const SimulationView& view = app.view();
        std::vector<float> waterPositions;
        if (view.waterPositions.memorySpace == MemorySpace::Host &&
            view.waterPositions.data != nullptr) {
            waterPositions.assign(view.waterPositions.data,
                                  view.waterPositions.data +
                                      view.waterPositions.length);
        }

        std::vector<float> sprayPositions;
        if (view.sprayPositions.memorySpace == MemorySpace::Host &&
            view.sprayPositions.data != nullptr) {
            sprayPositions.assign(view.sprayPositions.data,
                                  view.sprayPositions.data +
                                      view.sprayPositions.length);
        }

        std::vector<float> cloudPositions;
        cloudPositions.reserve(view.cloudDensity.length * 3);
        if (view.cloudDensity.memorySpace == MemorySpace::Host &&
            view.cloudDensity.data != nullptr) {
            for (int k = 0; k < view.cloudNz; ++k)
                for (int j = 0; j < view.cloudNy; ++j)
                    for (int i = 0; i < view.cloudNx; ++i) {
                    float density = view.cloudDensity.data[
                        i + view.cloudNx * (j + view.cloudNy * k)];
                    if (density > 0.001f)
                        cloudPositions.insert(cloudPositions.end(),
                                              {(i + 0.5f) * static_cast<float>(view.cloudSpacing),
                                               (j + 0.5f) * static_cast<float>(view.cloudSpacing),
                                               (k + 0.5f) * static_cast<float>(view.cloudSpacing)});
                }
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

        drawArrays(vao, cloudBuffer, cloudPositions,
                   static_cast<GLsizei>(cloudPositions.size() / 3),
                   program, tintLocation, 0.55f, 0.75f, 1.0f);
        drawArrays(vao, sprayBuffer, sprayPositions,
                   static_cast<GLsizei>(sprayPositions.size() / 3),
                   program, tintLocation, 0.75f, 0.92f, 1.0f);
        drawArrays(vao, waterBuffer, waterPositions,
                   static_cast<GLsizei>(waterPositions.size() / 3),
                   program, tintLocation, 0.08f, 0.45f, 0.95f);

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    glDeleteBuffers(1, &terrainBuffer);
    glDeleteBuffers(1, &cloudBuffer);
    glDeleteBuffers(1, &sprayBuffer);
    glDeleteBuffers(1, &waterBuffer);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(program);
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return EXIT_SUCCESS;
}
