#include "render/Renderer.h"

#include "gpu_context/GpuContext.h"
#if !WATERFALL_HAS_CUDA
#include "sim/Scene.h"
#endif

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

#if !WATERFALL_HAS_CUDA
using Vec3f = std::array<float, 3>;
using Matrix4 = std::array<float, 16>;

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

Matrix4 viewMatrix(const float* target, float yaw, float pitch,
                   float distance) {
    const float cosPitch = std::cos(pitch);
    const Vec3f offset{distance * cosPitch * std::sin(yaw),
                       distance * std::sin(pitch),
                       distance * cosPitch * std::cos(yaw)};
    const Vec3f eye{target[0] + offset[0], target[1] + offset[1],
                    target[2] + offset[2]};
    const Vec3f forward = normalized(subtract(
        {target[0], target[1], target[2]}, eye));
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
        glDeleteShader(shader);
        return 0;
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
layout(location = 2) in float opacity;
out vec4 vertexTint;
out float lighting;
out float cellOpacity;
void main() {
    gl_Position = viewProjection * vec4(position, 1.0);
    gl_PointSize = particleDiameter > 0.0
        ? clamp(particleDiameter * pointScale / max(gl_Position.w, 0.001),
                2.0, 20.0)
        : 5.0;
    vertexTint = tint;
    lighting = useLighting ? 0.28 + 0.72 *
        max(dot(normalize(normal), normalize(vec3(-0.4, 0.8, 0.5))), 0.0) : 1.0;
    cellOpacity = opacity;
}
)";
    const char* fragmentShader = R"(
#version 330 core
uniform bool useParticleShape;
uniform bool useCloud;
in vec4 vertexTint;
in float lighting;
in float cellOpacity;
out vec4 outColor;
void main() {
    if (useCloud) {
        vec2 point = gl_PointCoord * 2.0 - 1.0;
        float radiusSquared = dot(point, point);
        if (radiusSquared >= 1.0)
            discard;
        float edgeFade = 1.0 - smoothstep(0.35, 1.0, radiusSquared);
        float depthShade = 0.75 + 0.25 *
            sqrt(max(0.0, 1.0 - radiusSquared));
        outColor = vec4(vertexTint.rgb * depthShade,
                        vertexTint.a * cellOpacity * edgeFade);
        return;
    }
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
    const GLuint vertex = compileShader(GL_VERTEX_SHADER, vertexShader);
    if (!vertex)
        return 0;
    const GLuint fragment = compileShader(GL_FRAGMENT_SHADER, fragmentShader);
    if (!fragment) {
        glDeleteShader(vertex);
        return 0;
    }
    const GLuint result = glCreateProgram();
    glAttachShader(result, vertex);
    glAttachShader(result, fragment);
    glLinkProgram(result);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint linked = GL_FALSE;
    glGetProgramiv(result, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024];
        glGetProgramInfoLog(result, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader link error: %s\n", log);
        glDeleteProgram(result);
        return 0;
    }
    return result;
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

#if !WATERFALL_HAS_CUDA
void drawCloud(GLuint vao, const CudaGLBuffer& buffer, GLsizei count,
               GLuint program, GLint tintLocation, GLint cloudModeLocation,
               GLint particleShapeLocation, GLint particleDiameterLocation,
               float cellDiameter) {
    if (count == 0)
        return;
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer.handle());
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE,
                          static_cast<GLsizei>(4 * sizeof(float)), nullptr);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(
        2, 1, GL_FLOAT, GL_FALSE, static_cast<GLsizei>(4 * sizeof(float)),
        reinterpret_cast<const void*>(3 * sizeof(float)));
    glUniform1i(cloudModeLocation, GL_TRUE);
    glUniform1i(particleShapeLocation, GL_FALSE);
    glUniform1f(particleDiameterLocation, cellDiameter);
    glUniform4f(tintLocation, 0.55f, 0.75f, 1.0f, 1.0f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDrawArrays(GL_POINTS, 0, count);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisableVertexAttribArray(2);
    glVertexAttrib1f(2, 1.0f);
    glUniform1i(cloudModeLocation, GL_FALSE);
}
#endif

} // namespace

bool Renderer::initialize(GpuContext& gpuContext, const Params& params,
                          const SimulationView& initialView,
                          bool cudaInteropAvailable, std::string& error) {
    error.clear();
    program = createProgram();
    if (!program) {
        error = "Could not create the OpenGL render program";
        return false;
    }
    tintLocation = glGetUniformLocation(program, "tint");
    particleShapeLocation = glGetUniformLocation(program, "useParticleShape");
    particleDiameterLocation = glGetUniformLocation(program, "particleDiameter");
#if !WATERFALL_HAS_CUDA
    cloudModeLocation = glGetUniformLocation(program, "useCloud");
    viewProjectionLocation = glGetUniformLocation(program, "viewProjection");
    lightingLocation = glGetUniformLocation(program, "useLighting");
    pointScaleLocation = glGetUniformLocation(program, "pointScale");
#endif

    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &terrainBuffer);
#if !WATERFALL_HAS_CUDA
    glGenBuffers(1, &terrainNormalBuffer);
    glGenBuffers(1, &terrainIndexBuffer);
    glGenBuffers(1, &axisBuffer);
#endif

    const std::size_t waterCapacity =
        std::max(params.maxParticles, initialView.waterCount) * 3 *
        sizeof(float);
    const std::size_t sprayCapacity =
        std::max<std::size_t>(1, params.maxSpray) * 3 * sizeof(float);
    const std::size_t cloudCapacity =
        initialView.cloudDensity.length *
#if WATERFALL_HAS_CUDA
        3
#else
        4
#endif
        * sizeof(float);
    if (!waterBuffer.create(gpuContext, waterCapacity, error))
        return false;

    std::string interopError;
    if (cudaInteropAvailable && !waterBuffer.supportsDeviceUpload())
        interopError = error;
    if (!sprayBuffer.create(gpuContext, sprayCapacity, error))
        return false;
    if (cudaInteropAvailable && !sprayBuffer.supportsDeviceUpload()) {
        if (!interopError.empty())
            interopError += "; ";
        interopError += error;
    }
    if (!cloudBuffer.create(gpuContext, cloudCapacity, error, false))
        return false;

    if (cudaInteropAvailable && !usesDeviceViews())
        std::fprintf(stderr,
                     "CUDA/OpenGL buffer registration failed; using host-staged rendering: %s\n",
                     interopError.c_str());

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
    terrainIndexCount = static_cast<int>(terrainPositions.size() / 3);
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
    terrainIndexCount = static_cast<int>(sceneMesh.indices.size());

    GLfloat lineWidthRange[2] = {1.0f, 1.0f};
    glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE, lineWidthRange);
    axisLineWidth = std::clamp(2.0f, lineWidthRange[0], lineWidthRange[1]);
#endif
    return true;
}

bool Renderer::upload(const SimulationView& view, std::string& error) {
    error.clear();
    if (!validateParticlePositionView(view.waterPositions, view.waterCount,
                                     "Water", error) ||
        !validateParticlePositionView(view.sprayPositions, view.sprayCount,
                                     "Spray", error))
        return false;

#if !WATERFALL_HAS_CUDA
    struct CloudCell {
        std::array<float, 4> values;
        float viewDepth;
    };
    std::vector<CloudCell> cloudCells;
    cloudCells.reserve(view.cloudDensity.length);
    const float cosPitch = std::cos(camera.pitch);
    const Vec3f target{camera.target[0], camera.target[1], camera.target[2]};
    const Vec3f eye{
        target[0] + camera.distance * cosPitch * std::sin(camera.yaw),
        target[1] + camera.distance * std::sin(camera.pitch),
        target[2] + camera.distance * cosPitch * std::cos(camera.yaw)};
    const Vec3f forward = normalized(subtract(target, eye));
    if (view.cloudDensity.memorySpace == MemorySpace::Host &&
        view.cloudDensity.data && view.cloudSpacing > 0.0) {
        for (int k = 0; k < view.cloudNz; ++k)
            for (int j = 0; j < view.cloudNy; ++j)
                for (int i = 0; i < view.cloudNx; ++i) {
                    const float density = view.cloudDensity.data[
                        i + view.cloudNx * (j + view.cloudNy * k)];
                    if (!std::isfinite(density) || density <= 0.0f)
                        continue;
                    const float opacity = std::clamp(
                        1.0f - std::exp(-density *
                                        static_cast<float>(view.cloudSpacing) *
                                        0.004f),
                        0.0f, 0.45f);
                    if (opacity < 0.01f)
                        continue;
                    const Vec3f position{
                        (i + 0.5f) * static_cast<float>(view.cloudSpacing),
                        (j + 0.5f) * static_cast<float>(view.cloudSpacing),
                        (k + 0.5f) * static_cast<float>(view.cloudSpacing)};
                    cloudCells.push_back(
                        {{position[0], position[1], position[2], opacity},
                         dot(subtract(position, eye), forward)});
                }
    }
    std::sort(cloudCells.begin(), cloudCells.end(),
              [](const CloudCell& a, const CloudCell& b) {
                  return a.viewDepth > b.viewDepth;
              });
    cloudPositions.clear();
    cloudPositions.reserve(cloudCells.size() * 4);
    for (const CloudCell& cell : cloudCells)
        cloudPositions.insert(cloudPositions.end(), cell.values.begin(),
                              cell.values.end());
#else
    cloudPositions.clear();
    cloudPositions.reserve(view.cloudDensity.length * 3);
    if (view.cloudDensity.memorySpace == MemorySpace::Host &&
        view.cloudDensity.data) {
        for (int k = 0; k < view.cloudNz; ++k)
            for (int j = 0; j < view.cloudNy; ++j)
                for (int i = 0; i < view.cloudNx; ++i) {
                    const float density = view.cloudDensity.data[
                        i + view.cloudNx * (j + view.cloudNy * k)];
                    if (density > 0.001f)
                        cloudPositions.insert(
                            cloudPositions.end(),
                            {(i + 0.5f) * static_cast<float>(view.cloudSpacing),
                             (j + 0.5f) * static_cast<float>(view.cloudSpacing),
                             (k + 0.5f) * static_cast<float>(view.cloudSpacing)});
                }
    }
#endif

    if (!waterBuffer.upload(view.waterPositions, error) ||
        !sprayBuffer.upload(view.sprayPositions, error))
        return false;
    const FloatArrayView cloudView{
        cloudPositions.data(), cloudPositions.size(), MemorySpace::Host};
    return cloudBuffer.upload(cloudView, error);
}

void Renderer::draw(const SimulationView& view, int framebufferWidth,
                    int framebufferHeight) {
    if (framebufferWidth <= 0 || framebufferHeight <= 0)
        return;
    glViewport(0, 0, framebufferWidth, framebufferHeight);
    glClearColor(0.04f, 0.055f, 0.08f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
#if !WATERFALL_HAS_CUDA
    glEnable(GL_DEPTH_TEST);
#endif
    glEnable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(program);
#if !WATERFALL_HAS_CUDA
    glUniform1i(cloudModeLocation, GL_FALSE);
    const Matrix4 viewProjection = multiply(
        perspective(static_cast<float>(framebufferWidth) /
                    static_cast<float>(framebufferHeight)),
        viewMatrix(camera.target, camera.yaw, camera.pitch, camera.distance));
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
    glDrawArrays(GL_TRIANGLES, 0, terrainIndexCount);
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
    glDrawElements(GL_TRIANGLES, terrainIndexCount, GL_UNSIGNED_INT, nullptr);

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

#if !WATERFALL_HAS_CUDA
    drawArrays(vao, sprayBuffer, static_cast<GLsizei>(view.sprayCount), program,
               tintLocation, particleShapeLocation, particleDiameterLocation,
               0.45f, 0.88f, 1.0f, 0.014f);
    drawArrays(vao, waterBuffer, static_cast<GLsizei>(view.waterCount), program,
               tintLocation, particleShapeLocation, particleDiameterLocation,
               0.06f, 0.38f, 1.0f, 0.038f);
    drawCloud(vao, cloudBuffer,
              static_cast<GLsizei>(cloudPositions.size() / 4), program,
              tintLocation, cloudModeLocation, particleShapeLocation,
              particleDiameterLocation,
              static_cast<float>(view.cloudSpacing) * 1.2f);
#else
    drawArrays(vao, cloudBuffer,
               static_cast<GLsizei>(cloudPositions.size() / 3), program,
               tintLocation, particleShapeLocation, particleDiameterLocation,
               0.55f, 0.75f, 1.0f);
    drawArrays(vao, sprayBuffer, static_cast<GLsizei>(view.sprayCount), program,
               tintLocation, particleShapeLocation, particleDiameterLocation,
               0.45f, 0.88f, 1.0f, 0.014f);
    drawArrays(vao, waterBuffer, static_cast<GLsizei>(view.waterCount), program,
               tintLocation, particleShapeLocation, particleDiameterLocation,
               0.06f, 0.38f, 1.0f, 0.038f);
#endif
}

bool Renderer::shutdown(std::string& error) {
    error.clear();
    bool success = true;
    const auto releaseBuffer = [&](CudaGLBuffer& buffer, const char* name) {
        std::string releaseError;
        if (buffer.release(releaseError))
            return;
        if (!error.empty())
            error += "; ";
        error += name;
        error += ": ";
        error += releaseError;
        success = false;
    };
    releaseBuffer(waterBuffer, "Water buffer");
    releaseBuffer(sprayBuffer, "Spray buffer");
    releaseBuffer(cloudBuffer, "Cloud buffer");
    if (axisBuffer)
        glDeleteBuffers(1, &axisBuffer);
    if (terrainIndexBuffer)
        glDeleteBuffers(1, &terrainIndexBuffer);
    if (terrainNormalBuffer)
        glDeleteBuffers(1, &terrainNormalBuffer);
    if (terrainBuffer)
        glDeleteBuffers(1, &terrainBuffer);
    if (vao)
        glDeleteVertexArrays(1, &vao);
    if (program)
        glDeleteProgram(program);
    axisBuffer = terrainIndexBuffer = terrainNormalBuffer = terrainBuffer = 0;
    vao = program = 0;
    return success;
}

bool Renderer::usesDeviceViews() const {
    return waterBuffer.supportsDeviceUpload() &&
           sprayBuffer.supportsDeviceUpload();
}

void Renderer::zoom(float offset) {
#if !WATERFALL_HAS_CUDA
    camera.distance = std::clamp(
        camera.distance * std::exp(-offset * 0.12f), 2.2f, 30.0f);
#else
    (void)offset;
#endif
}

void Renderer::updateCameraInput(GLFWwindow* window, int framebufferHeight,
                                 bool captureMouse) {
#if !WATERFALL_HAS_CUDA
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
    if (captureMouse || framebufferHeight <= 0)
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
#else
    (void)window;
    (void)framebufferHeight;
    (void)captureMouse;
#endif
}
