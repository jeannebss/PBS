#include "app/App.h"
#include "gpu_context/CudaGLBuffer.h"
#include "gpu_context/GpuContext.h"
#if !WATERFALL_HAS_CUDA
#include "sim/Scene.h"
#endif

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

#if !WATERFALL_HAS_CUDA
using Vec3f = std::array<float, 3>;
using Matrix4 = std::array<float, 16>;

struct Camera {
    Vec3f target{2.0f, 1.5f, 0.8f};
    float yaw = 0.8f;
    float pitch = 0.4f;
    float distance = 8.0f;
};

Camera camera;

Vec3f subtract(const Vec3f& a, const Vec3f& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

Vec3f normalized(const Vec3f& value) {
    const float length =
        std::sqrt(value[0] * value[0] + value[1] * value[1] +
                  value[2] * value[2]);
    return {value[0] / length, value[1] / length, value[2] / length};
}

float dot(const Vec3f& a, const Vec3f& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Matrix4 multiply(const Matrix4& a, const Matrix4& b) {
    Matrix4 result{};
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                result[column * 4 + row] +=
                    a[k * 4 + row] * b[column * 4 + k];
    return result;
}

Matrix4 perspective(float aspect) {
    constexpr float kNear = 0.05f;
    constexpr float kFar = 100.0f;
    const float scale = 1.0f / std::tan(45.0f * 0.5f * 3.14159265f / 180.0f);
    Matrix4 result{};
    result[0] = scale / aspect;
    result[5] = scale;
    result[10] = (kFar + kNear) / (kNear - kFar);
    result[11] = -1.0f;
    result[14] = (2.0f * kFar * kNear) / (kNear - kFar);
    return result;
}

Matrix4 viewMatrix(const Camera& viewCamera) {
    const float cosPitch = std::cos(viewCamera.pitch);
    const Vec3f offset{viewCamera.distance * cosPitch *
                           std::sin(viewCamera.yaw),
                       viewCamera.distance * std::sin(viewCamera.pitch),
                       viewCamera.distance * cosPitch *
                           std::cos(viewCamera.yaw)};
    const Vec3f eye{viewCamera.target[0] + offset[0],
                    viewCamera.target[1] + offset[1],
                    viewCamera.target[2] + offset[2]};
    const Vec3f forward = normalized(subtract(viewCamera.target, eye));
    const Vec3f right = normalized(cross(forward, {0.0f, 1.0f, 0.0f}));
    const Vec3f up = cross(right, forward);

    Matrix4 result{};
    result[0] = right[0];
    result[1] = up[0];
    result[2] = -forward[0];
    result[4] = right[1];
    result[5] = up[1];
    result[6] = -forward[1];
    result[8] = right[2];
    result[9] = up[2];
    result[10] = -forward[2];
    result[12] = -dot(right, eye);
    result[13] = -dot(up, eye);
    result[14] = dot(forward, eye);
    result[15] = 1.0f;
    return result;
}

void cameraScrollCallback(GLFWwindow*, double, double yOffset) {
    if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse)
        return;
    camera.distance = std::clamp(
        camera.distance * std::exp(static_cast<float>(-yOffset) * 0.12f),
        2.2f, 30.0f);
}

void updateCameraInput(GLFWwindow* window, int framebufferHeight) {
    static double previousX = 0.0;
    static double previousY = 0.0;
    static bool hasPreviousCursor = false;
    double cursorX, cursorY;
    glfwGetCursorPos(window, &cursorX, &cursorY);
    if (!hasPreviousCursor) {
        previousX = cursorX;
        previousY = cursorY;
        hasPreviousCursor = true;
        return;
    }

    const double deltaX = cursorX - previousX;
    const double deltaY = cursorY - previousY;
    previousX = cursorX;
    previousY = cursorY;
    if (ImGui::GetIO().WantCaptureMouse || framebufferHeight <= 0)
        return;

    const bool orbiting =
        glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    const bool panning =
        glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (orbiting) {
        camera.yaw += static_cast<float>(deltaX) * 0.006f;
        camera.pitch = std::clamp(
            camera.pitch + static_cast<float>(deltaY) * 0.006f,
            -1.45f, 1.45f);
    } else if (panning) {
        const float scale =
            2.0f * camera.distance * std::tan(45.0f * 0.5f *
                                              3.14159265f / 180.0f) /
            static_cast<float>(framebufferHeight);
        const Vec3f right{std::cos(camera.yaw), 0.0f,
                          -std::sin(camera.yaw)};
        const Vec3f up{-std::sin(camera.yaw) * std::sin(camera.pitch),
                       std::cos(camera.pitch),
                       -std::cos(camera.yaw) * std::sin(camera.pitch)};
        for (int axis = 0; axis < 3; ++axis)
            camera.target[axis] +=
                static_cast<float>(-deltaX) * scale * right[axis] +
                static_cast<float>(deltaY) * scale * up[axis];
    }
}
#endif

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
#if WATERFALL_HAS_CUDA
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
#else
    const char* vertexShader = R"(
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 viewProjection;
uniform vec4 tint;
uniform bool useLighting;
uniform float pointScale;
uniform float particleDiameter;
out vec4 vertexTint;
out float lighting;
void main() {
    gl_Position = viewProjection * vec4(position, 1.0);
    gl_PointSize = particleDiameter > 0.0
        ? clamp(particleDiameter * pointScale / max(gl_Position.w, 0.001),
                2.0, 20.0)
        : 5.0;
    vertexTint = tint;
    lighting = useLighting ? 0.28 + 0.72 *
        max(dot(normalize(normal), normalize(vec3(-0.4, 0.8, 0.5))), 0.0) : 1.0;
}
)";
    const char* fragmentShader = R"(
#version 330 core
uniform bool useParticleShape;
in vec4 vertexTint;
in float lighting;
out vec4 outColor;
void main() {
    if (useParticleShape) {
        vec2 point = gl_PointCoord * 2.0 - 1.0;
        float radiusSquared = dot(point, point);
        if (radiusSquared > 1.0)
            discard;
        vec3 normal = vec3(point, sqrt(max(0.0, 1.0 - radiusSquared)));
        vec3 lightDirection = normalize(vec3(-0.4, 0.8, 0.5));
        float diffuse = 0.3 + 0.7 * max(dot(normal, lightDirection), 0.0);
        float highlight = pow(max(dot(normal, normalize(vec3(-0.5, 0.6, 1.0))),
                                  0.0), 24.0) * 0.25;
        outColor = vec4(vertexTint.rgb * diffuse + highlight, vertexTint.a);
        return;
    }
    outColor = vec4(vertexTint.rgb * lighting, vertexTint.a);
}
)";
#endif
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
                GLint particleShapeLocation, GLint particleDiameterLocation,
                float r, float g, float b, float particleDiameter = 0.0f) {
    if (count == 0)
        return;
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer.handle());
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glDisableVertexAttribArray(1);
    glVertexAttrib3f(1, 0.0f, 1.0f, 0.0f);
#if !WATERFALL_HAS_CUDA
    glUniform1i(glGetUniformLocation(program, "useLighting"), GL_FALSE);
    glUniform1i(particleShapeLocation, particleDiameter > 0.0f);
    glUniform1f(particleDiameterLocation, particleDiameter);
#endif
    glUniform4f(tintLocation, r, g, b, 1.0f);
    glDrawArrays(GL_POINTS, 0, count);
}

void glfwErrorCallback(int, const char* description) {
    std::fprintf(stderr, "GLFW error: %s\n", description);
}

bool validateParticlePositionView(const FloatArrayView& positions,
                                  std::size_t count, const char* label,
                                  std::string& error) {
    if (count > std::numeric_limits<std::size_t>::max() / 3) {
        error = std::string(label) + " particle count overflows position length";
        return false;
    }
    if (count > static_cast<std::size_t>(
                    std::numeric_limits<GLsizei>::max())) {
        error = std::string(label) + " particle count exceeds OpenGL draw limit";
        return false;
    }
    const std::size_t expectedLength = count * 3;
    if (positions.length != expectedLength) {
        error = std::string(label) + " position view has " +
                std::to_string(positions.length) + " floats for " +
                std::to_string(count) + " particles; expected " +
                std::to_string(expectedLength);
        return false;
    }
    if (expectedLength != 0 && !positions.data) {
        error = std::string(label) + " position view has a null data pointer";
        return false;
    }
    return true;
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
#if !WATERFALL_HAS_CUDA
    glfwSetScrollCallback(window, cameraScrollCallback);
#endif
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
    GLint particleShapeLocation =
        glGetUniformLocation(program, "useParticleShape");
    GLint particleDiameterLocation =
        glGetUniformLocation(program, "particleDiameter");
#if !WATERFALL_HAS_CUDA
    GLint viewProjectionLocation =
        glGetUniformLocation(program, "viewProjection");
    GLint lightingLocation = glGetUniformLocation(program, "useLighting");
    GLint pointScaleLocation = glGetUniformLocation(program, "pointScale");
#endif
    GLuint vao, terrainBuffer;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &terrainBuffer);
#if !WATERFALL_HAS_CUDA
    GLuint terrainNormalBuffer, terrainIndexBuffer, axisBuffer;
    glGenBuffers(1, &terrainNormalBuffer);
    glGenBuffers(1, &terrainIndexBuffer);
    glGenBuffers(1, &axisBuffer);
#endif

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

#if WATERFALL_HAS_CUDA
    const std::vector<float> terrainPositions = {
        -0.10f, 0.20f, -0.02f, 1.00f, 0.20f, -0.02f, 1.00f, 3.00f, -0.02f,
        -0.10f, 0.20f, -0.02f, 1.00f, 3.00f, -0.02f, -0.10f, 3.00f, -0.02f,
        1.00f, 0.00f, -0.02f, 4.00f, 0.00f, -0.02f, 4.00f, 0.20f, -0.02f,
        1.00f, 0.00f, -0.02f, 4.00f, 0.20f, -0.02f, 1.00f, 0.20f, -0.02f,
    };
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, terrainBuffer);
    glBufferData(GL_ARRAY_BUFFER, terrainPositions.size() * sizeof(float),
                 terrainPositions.data(), GL_STATIC_DRAW);
#else
    const SceneMesh sceneMesh = Scene{}.renderMesh();
    std::vector<float> terrainPositions;
    std::vector<float> terrainNormals;
    terrainPositions.reserve(sceneMesh.positions.size() * 3);
    terrainNormals.reserve(sceneMesh.normals.size() * 3);
    for (const Vec3& position : sceneMesh.positions)
        terrainPositions.insert(terrainPositions.end(),
                                {static_cast<float>(position.x()),
                                 static_cast<float>(position.y()),
                                 static_cast<float>(position.z())});
    for (const Vec3& normal : sceneMesh.normals)
        terrainNormals.insert(terrainNormals.end(),
                              {static_cast<float>(normal.x()),
                               static_cast<float>(normal.y()),
                               static_cast<float>(normal.z())});
    const std::vector<float> axes = {
        -0.12f, 0.0f, -0.12f, 0.62f, 0.0f, -0.12f,
        -0.12f, 0.0f, -0.12f, -0.12f, 0.62f, -0.12f,
        -0.12f, 0.0f, -0.12f, -0.12f, 0.0f, 0.62f,
    };
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, terrainBuffer);
    glBufferData(GL_ARRAY_BUFFER, terrainPositions.size() * sizeof(float),
                 terrainPositions.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, terrainNormalBuffer);
    glBufferData(GL_ARRAY_BUFFER, terrainNormals.size() * sizeof(float),
                 terrainNormals.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, terrainIndexBuffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 sceneMesh.indices.size() * sizeof(std::uint32_t),
                 sceneMesh.indices.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, axisBuffer);
    glBufferData(GL_ARRAY_BUFFER, axes.size() * sizeof(float), axes.data(),
                 GL_STATIC_DRAW);
#endif

#if !WATERFALL_HAS_CUDA
    GLfloat lineWidthRange[2] = {1.0f, 1.0f};
    glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE, lineWidthRange);
    const GLfloat axisLineWidth =
        std::clamp(2.0f, lineWidthRange[0], lineWidthRange[1]);
#endif

    int exitCode = renderBuffersReady ? EXIT_SUCCESS : EXIT_FAILURE;
    while (renderBuffersReady && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int framebufferWidth, framebufferHeight;
        glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
        if (framebufferWidth <= 0 || framebufferHeight <= 0) {
            glfwWaitEvents();
            continue;
        }
        glViewport(0, 0, framebufferWidth, framebufferHeight);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
#if !WATERFALL_HAS_CUDA
        updateCameraInput(window, framebufferHeight);
#endif

        ImGui::SetNextWindowSize(ImVec2(300, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("Simulation");
#if !WATERFALL_HAS_CUDA
        ImGui::TextUnformatted(
            "Camera: left-drag orbit, right-drag pan, wheel zoom");
        ImGui::TextUnformatted("Axes: X red, Y green, Z blue");
#endif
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
                if (!validateParticlePositionView(
                        simulationView.waterPositions,
                        simulationView.waterCount, "Water", error) ||
                    !validateParticlePositionView(
                        simulationView.sprayPositions,
                        simulationView.sprayCount, "Spray", error))
                    return false;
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
#if !WATERFALL_HAS_CUDA
        glEnable(GL_DEPTH_TEST);
#endif
        glEnable(GL_PROGRAM_POINT_SIZE);
        glUseProgram(program);
#if !WATERFALL_HAS_CUDA
        const Matrix4 viewProjection = multiply(
            perspective(static_cast<float>(framebufferWidth) /
                        static_cast<float>(framebufferHeight)),
            viewMatrix(camera));
        glUniformMatrix4fv(viewProjectionLocation, 1, GL_FALSE,
                           viewProjection.data());
        glUniform1f(
            pointScaleLocation,
            static_cast<float>(framebufferHeight) /
                (2.0f * std::tan(45.0f * 0.5f * 3.14159265f / 180.0f)));
#endif

        glBindVertexArray(vao);
#if WATERFALL_HAS_CUDA
        glBindBuffer(GL_ARRAY_BUFFER, terrainBuffer);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glUniform4f(tintLocation, 0.42f, 0.38f, 0.32f, 1.0f);
        glDrawArrays(GL_TRIANGLES, 0,
                     static_cast<GLsizei>(terrainPositions.size() / 3));
#else
        glEnableVertexAttribArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, terrainBuffer);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(1);
        glBindBuffer(GL_ARRAY_BUFFER, terrainNormalBuffer);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glUniform1i(particleShapeLocation, GL_FALSE);
        glUniform1f(particleDiameterLocation, 0.0f);
        glUniform1i(lightingLocation, GL_TRUE);
        glUniform4f(tintLocation, 0.42f, 0.38f, 0.32f, 1.0f);
        glDrawElements(GL_TRIANGLES,
                       static_cast<GLsizei>(sceneMesh.indices.size()),
                       GL_UNSIGNED_INT, nullptr);

        glBindBuffer(GL_ARRAY_BUFFER, axisBuffer);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glDisableVertexAttribArray(1);
        glVertexAttrib3f(1, 0.0f, 1.0f, 0.0f);
        glUniform1i(particleShapeLocation, GL_FALSE);
        glUniform1f(particleDiameterLocation, 0.0f);
        glUniform1i(lightingLocation, GL_FALSE);
        glLineWidth(axisLineWidth);
        glUniform4f(tintLocation, 0.95f, 0.25f, 0.20f, 1.0f);
        glDrawArrays(GL_LINES, 0, 2);
        glUniform4f(tintLocation, 0.25f, 0.90f, 0.30f, 1.0f);
        glDrawArrays(GL_LINES, 2, 2);
        glUniform4f(tintLocation, 0.25f, 0.55f, 1.00f, 1.0f);
        glDrawArrays(GL_LINES, 4, 2);
#endif

        drawArrays(vao, cloudBuffer,
                   static_cast<GLsizei>(cloudPositions.size() / 3),
                   program, tintLocation, particleShapeLocation,
                   particleDiameterLocation, 0.55f, 0.75f, 1.0f);
        drawArrays(vao, sprayBuffer,
                   static_cast<GLsizei>(view->sprayCount),
                   program, tintLocation, particleShapeLocation,
                   particleDiameterLocation, 0.45f, 0.88f, 1.0f, 0.014f);
        drawArrays(vao, waterBuffer,
                   static_cast<GLsizei>(view->waterCount),
                   program, tintLocation, particleShapeLocation,
                   particleDiameterLocation, 0.06f, 0.38f, 1.0f, 0.038f);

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
#if !WATERFALL_HAS_CUDA
    glDeleteBuffers(1, &terrainNormalBuffer);
    glDeleteBuffers(1, &terrainIndexBuffer);
    glDeleteBuffers(1, &axisBuffer);
#endif
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(program);
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}
