#include "render/Renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include <glad/glad.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>

#include "gpu_context/GpuContext.h"
#include "sim/Params.h"
#include "sim/Scene.h"
#include "sim/Simulation.h"
#include "sim/Types.h"

namespace render {

namespace {

const char* kTerrainVertexShader = R"(
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uViewProj;
void main() {
    gl_Position = uViewProj * vec4(aPos, 1.0);
}
)";

const char* kTerrainFragmentShader = R"(
#version 330 core
uniform vec4 uColor;
out vec4 FragColor;
void main() {
    FragColor = uColor;
}
)";

const char* kParticleVertexShader = R"(
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uViewProj;
uniform float uPointSizePx;
void main() {
    gl_Position = uViewProj * vec4(aPos, 1.0);
    gl_PointSize = uPointSizePx;
}
)";

const char* kParticleFragmentShader = R"(
#version 330 core
uniform vec4 uColor;
out vec4 FragColor;
void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;
    float shade = 0.8 + 0.2 * (1.0 - r2 * 4.0);
    FragColor = vec4(uColor.rgb * shade, uColor.a);
}
)";

const char* kCloudVertexShader = R"(
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aDensity;
uniform mat4 uViewProj;
uniform float uPointSizePx;
uniform float uDensityScale;
out float vAlpha;
void main() {
    gl_Position = uViewProj * vec4(aPos, 1.0);
    gl_PointSize = uPointSizePx;
    vAlpha = clamp(aDensity / max(uDensityScale, 1e-4), 0.0, 1.0);
}
)";

const char* kCloudFragmentShader = R"(
#version 330 core
in float vAlpha;
uniform vec3 uColor;
out vec4 FragColor;
void main() {
    if (vAlpha <= 0.005) discard;
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;
    float falloff = smoothstep(0.25, 0.0, r2);
    FragColor = vec4(uColor, vAlpha * falloff * 0.75);
}
)";

unsigned int compileShader(GLenum type, const char* source) {
    unsigned int shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    int ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[render::Renderer] Shader compile error: %s\n", log);
    }
    return shader;
}

unsigned int linkProgram(const char* vsSrc, const char* fsSrc) {
    unsigned int vs = compileShader(GL_VERTEX_SHADER, vsSrc);
    unsigned int fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
    unsigned int prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    int ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[render::Renderer] Program link error: %s\n", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

void pushQuad(std::vector<float>& out, float x0, float y0, float x1, float y1, float z) {
    const float verts[] = {
        x0, y0, z,  x1, y0, z,  x1, y1, z,
        x0, y0, z,  x1, y1, z,  x0, y1, z,
    };
    out.insert(out.end(), std::begin(verts), std::end(verts));
}

glm::mat4 computeViewProj(const RenderParams& params) {
    const float fbW = static_cast<float>(std::max(params.framebufferWidth, 1));
    const float fbH = static_cast<float>(std::max(params.framebufferHeight, 1));
    const float aspect = fbW / fbH;
    const float halfH = params.viewHalfHeight;
    const float halfW = halfH * aspect;
    return glm::ortho(
        params.viewCenter.x - halfW, params.viewCenter.x + halfW,
        params.viewCenter.y - halfH, params.viewCenter.y + halfH,
        -10.0f, 10.0f);
}

float worldRadiusToPixels(float worldRadius, const RenderParams& params) {
    const float fbH = static_cast<float>(std::max(params.framebufferHeight, 1));
    const float pixelsPerMeter = fbH / (2.0f * std::max(params.viewHalfHeight, 1e-4f));
    return std::max(2.0f, 2.0f * worldRadius * pixelsPerMeter);
}

} // namespace

Renderer::Renderer(RenderParams& params, gpu_context::GpuContext& gpu, const Scene& scene)
    : m_params(params), m_gpu(gpu) {
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    initShaders();
    initTerrain(scene);
    initParticleBuffers();
}

Renderer::~Renderer() {
    release();
}

void Renderer::initShaders() {
    m_terrainProgram = linkProgram(kTerrainVertexShader, kTerrainFragmentShader);
    m_particleProgram = linkProgram(kParticleVertexShader, kParticleFragmentShader);
    m_cloudProgram = linkProgram(kCloudVertexShader, kCloudFragmentShader);
}

void Renderer::initTerrain(const Scene& scene) {
    std::vector<float> vertices;
    const float z = -0.02f;
    const float cliffX = static_cast<float>(scene.cliffEdgeX());
    const float cliffTop = static_cast<float>(scene.cliffTopY());
    const float floorY = static_cast<float>(scene.basinFloorY());

    // Cliff block and basin floor
    pushQuad(vertices, -0.10f, floorY, cliffX, cliffTop, z);
    pushQuad(vertices, cliffX, 0.0f, 4.0f, floorY, z);

    // Elliptical rock
    const Eigen::Vector2d rockC = scene.rockCenter();
    const Eigen::Vector2d rockR = scene.rockRadii();
    constexpr int segments = 32;
    for (int i = 0; i < segments; ++i) {
        const float a0 = static_cast<float>(2.0 * std::numbers::pi * i / segments);
        const float a1 = static_cast<float>(2.0 * std::numbers::pi * ((i + 1) % segments) / segments);
        vertices.push_back(static_cast<float>(rockC.x()));
        vertices.push_back(static_cast<float>(rockC.y()));
        vertices.push_back(z);

        vertices.push_back(static_cast<float>(rockC.x() + rockR.x() * std::cos(a0)));
        vertices.push_back(static_cast<float>(rockC.y() + rockR.y() * std::sin(a0)));
        vertices.push_back(z);

        vertices.push_back(static_cast<float>(rockC.x() + rockR.x() * std::cos(a1)));
        vertices.push_back(static_cast<float>(rockC.y() + rockR.y() * std::sin(a1)));
        vertices.push_back(z);
    }

    m_terrainVertexCount = vertices.size() / 3;

    glGenVertexArrays(1, &m_terrainVao);
    glGenBuffers(1, &m_terrainVbo);
    glBindVertexArray(m_terrainVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_terrainVbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(float)),
                 vertices.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
    glBindVertexArray(0);
}

void Renderer::initParticleBuffers() {
    glGenVertexArrays(1, &m_waterVao);
    glGenVertexArrays(1, &m_sprayVao);
    glGenVertexArrays(1, &m_cloudVao);
    glGenBuffers(1, &m_cloudCenterVbo);

    // Pre-allocate small initial GPU-GL interop buffers so VAOs can bind cleanly.
    m_waterBuffer.ensureSize(sizeof(float) * 3, m_gpu);
    m_sprayBuffer.ensureSize(sizeof(float) * 3, m_gpu);
    m_cloudDensityBuffer.ensureSize(sizeof(float), m_gpu);
}

void Renderer::ensureCloudGrid(int nx, int ny, int nz, float cellSize) {
    if (nx == m_cloudNx && ny == m_cloudNy && nz == m_cloudNz && cellSize == m_cloudCellSize) {
        return;
    }
    m_cloudNx = nx;
    m_cloudNy = ny;
    m_cloudNz = nz;
    m_cloudCellSize = cellSize;

    const std::size_t cellCount = static_cast<std::size_t>(nx) * ny * nz;
    std::vector<float> centers;
    centers.reserve(cellCount * 3);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                centers.push_back((i + 0.5f) * cellSize);
                centers.push_back((j + 0.5f) * cellSize);
                centers.push_back((k + 0.5f) * cellSize);
            }
        }
    }

    glBindVertexArray(m_cloudVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_cloudCenterVbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(centers.size() * sizeof(float)),
                 centers.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
    glBindVertexArray(0);
}

void Renderer::drawGui(Simulation& sim) {
    Params& P = sim.params();

    ImGui::Begin("Waterfall Controls");
    ImGui::Text("Window: %d x %d (FB: %d x %d)",
                m_params.windowWidth, m_params.windowHeight,
                m_params.framebufferWidth, m_params.framebufferHeight);
    ImGui::Text("CUDA Interop: %s", m_gpu.isCudaAvailable() ? "Active" : "CPU fallback");
    ImGui::Separator();

    ImGui::Checkbox("Running", &m_params.running);
    ImGui::SameLine();
    if (ImGui::Button("Step")) {
        m_params.stepRequested = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset")) {
        sim.reset();
    }
    ImGui::SliderInt("Substeps/frame", &m_params.substepsPerFrame, 1, 20);

    if (ImGui::CollapsingHeader("Simulation Params", ImGuiTreeNodeFlags_DefaultOpen)) {
        float dt = static_cast<float>(P.dt);
        float gravityY = static_cast<float>(P.gravity.y());
        float nu = static_cast<float>(P.nu);
        float drag = static_cast<float>(P.Cr);
        float airDensity = static_cast<float>(P.rhoAir);
        float sprayLife = static_cast<float>(P.sprayLifetime);
        float buoyancy = static_cast<float>(P.cloudBuoyancy);

        if (ImGui::SliderFloat("Timestep", &dt, 0.0001f, 0.01f, "%.4f")) P.dt = dt;
        if (ImGui::SliderFloat("Gravity Y", &gravityY, -20.0f, 20.0f)) P.gravity.y() = gravityY;
        if (ImGui::SliderFloat("SPH viscosity", &nu, 0.0f, 0.5f)) P.nu = nu;
        if (ImGui::SliderFloat("Drag coefficient", &drag, 0.0f, 2.0f)) P.Cr = drag;
        if (ImGui::SliderFloat("Air density", &airDensity, 0.0f, 3.0f)) P.rhoAir = airDensity;
        if (ImGui::SliderFloat("Spray lifetime", &sprayLife, 0.1f, 5.0f)) P.sprayLifetime = sprayLife;
        if (ImGui::SliderFloat("Cloud buoyancy", &buoyancy, 0.0f, 0.02f, "%.4f")) P.cloudBuoyancy = buoyancy;
    }

    if (ImGui::CollapsingHeader("Render Params", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Terrain", &m_params.showTerrain);
        ImGui::SameLine();
        ImGui::Checkbox("Cloud", &m_params.showCloud);
        ImGui::SameLine();
        ImGui::Checkbox("Water", &m_params.showWater);
        ImGui::SameLine();
        ImGui::Checkbox("Spray", &m_params.showSpray);
        ImGui::SliderFloat("Cloud density scale", &m_params.cloudDensityScale, 1.0f, 2000.0f);
        ImGui::SliderFloat("Zoom (half height)", &m_params.viewHalfHeight, 0.5f, 6.0f);
    }

    ImGui::End();
}

void Renderer::draw(const SimGpuView& view, const Simulation& sim) {
    const Params& P = sim.params();
    const glm::mat4 viewProj = computeViewProj(m_params);

    // 1. Copy Simulation's CUDA pointers into CUDA-OpenGL interop buffers
    if (m_params.showWater && view.water.count > 0 && view.water.positions != nullptr) {
        m_waterBuffer.copyFromDevice(view.water.positions,
                                     view.water.count * 3 * sizeof(float), m_gpu);
    }
    if (m_params.showSpray && view.spray.count > 0 && view.spray.positions != nullptr) {
        m_sprayBuffer.copyFromDevice(view.spray.positions,
                                     view.spray.count * 3 * sizeof(float), m_gpu);
    }
    const std::size_t cloudCount =
        static_cast<std::size_t>(view.cloud.nx) * view.cloud.ny * view.cloud.nz;
    if (m_params.showCloud && cloudCount > 0 && view.cloud.density != nullptr) {
        ensureCloudGrid(view.cloud.nx, view.cloud.ny, view.cloud.nz, view.cloud.cellSize);
        m_cloudDensityBuffer.copyFromDevice(view.cloud.density,
                                            cloudCount * sizeof(float), m_gpu);
    }

    m_gpu.synchronize();

    // 2. Draw terrain
    if (m_params.showTerrain && m_terrainVertexCount > 0) {
        glUseProgram(m_terrainProgram);
        glUniformMatrix4fv(glGetUniformLocation(m_terrainProgram, "uViewProj"),
                           1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform4f(glGetUniformLocation(m_terrainProgram, "uColor"),
                    0.42f, 0.38f, 0.32f, 1.0f);
        glBindVertexArray(m_terrainVao);
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(m_terrainVertexCount));
    }

    // 3. Draw cloud density
    if (m_params.showCloud && cloudCount > 0) {
        glUseProgram(m_cloudProgram);
        glUniformMatrix4fv(glGetUniformLocation(m_cloudProgram, "uViewProj"),
                           1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform1f(glGetUniformLocation(m_cloudProgram, "uPointSizePx"),
                    worldRadiusToPixels(view.cloud.cellSize * 0.55f, m_params));
        glUniform1f(glGetUniformLocation(m_cloudProgram, "uDensityScale"),
                    m_params.cloudDensityScale);
        glUniform3f(glGetUniformLocation(m_cloudProgram, "uColor"),
                    0.70f, 0.86f, 1.0f);

        glBindVertexArray(m_cloudVao);
        glBindBuffer(GL_ARRAY_BUFFER, m_cloudDensityBuffer.glHandle());
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, sizeof(float), nullptr);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(cloudCount));
    }

    // 4. Draw water particles
    if (m_params.showWater && view.water.count > 0) {
        glUseProgram(m_particleProgram);
        glUniformMatrix4fv(glGetUniformLocation(m_particleProgram, "uViewProj"),
                           1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform1f(glGetUniformLocation(m_particleProgram, "uPointSizePx"),
                    worldRadiusToPixels(static_cast<float>(P.spacing) * m_params.waterRadiusScale, m_params));
        glUniform4f(glGetUniformLocation(m_particleProgram, "uColor"),
                    0.08f, 0.45f, 0.95f, 1.0f);

        glBindVertexArray(m_waterVao);
        glBindBuffer(GL_ARRAY_BUFFER, m_waterBuffer.glHandle());
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(view.water.count));
    }

    // 5. Draw spray particles
    if (m_params.showSpray && view.spray.count > 0) {
        glUseProgram(m_particleProgram);
        glUniformMatrix4fv(glGetUniformLocation(m_particleProgram, "uViewProj"),
                           1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform1f(glGetUniformLocation(m_particleProgram, "uPointSizePx"),
                    worldRadiusToPixels(static_cast<float>(P.spacing) * m_params.sprayRadiusScale, m_params));
        glUniform4f(glGetUniformLocation(m_particleProgram, "uColor"),
                    0.75f, 0.92f, 1.0f, 0.95f);

        glBindVertexArray(m_sprayVao);
        glBindBuffer(GL_ARRAY_BUFFER, m_sprayBuffer.glHandle());
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(view.spray.count));
    }

    glBindVertexArray(0);
    glUseProgram(0);
}

void Renderer::release() {
    m_waterBuffer.release();
    m_sprayBuffer.release();
    m_cloudDensityBuffer.release();

    if (m_terrainVbo != 0) glDeleteBuffers(1, &m_terrainVbo);
    if (m_cloudCenterVbo != 0) glDeleteBuffers(1, &m_cloudCenterVbo);
    if (m_terrainVao != 0) glDeleteVertexArrays(1, &m_terrainVao);
    if (m_waterVao != 0) glDeleteVertexArrays(1, &m_waterVao);
    if (m_sprayVao != 0) glDeleteVertexArrays(1, &m_sprayVao);
    if (m_cloudVao != 0) glDeleteVertexArrays(1, &m_cloudVao);

    if (m_terrainProgram != 0) glDeleteProgram(m_terrainProgram);
    if (m_particleProgram != 0) glDeleteProgram(m_particleProgram);
    if (m_cloudProgram != 0) glDeleteProgram(m_cloudProgram);

    m_terrainVbo = m_cloudCenterVbo = 0;
    m_terrainVao = m_waterVao = m_sprayVao = m_cloudVao = 0;
    m_terrainProgram = m_particleProgram = m_cloudProgram = 0;
}

RenderParams& Renderer::params() {
    return m_params;
}

const RenderParams& Renderer::params() const {
    return m_params;
}

} // namespace render
