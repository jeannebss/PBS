#include "render/WaterSurface.h"

#include "render/ShaderProgram.h"

#include <glad/glad.h>

#include <cstdio>
#include <initializer_list>

namespace {

// Blur radius and depth range relative to the sphere radius.
constexpr float kBlurRadiusScale = 3.0f;
constexpr float kDepthRangeScale = 2.0f;
// Each iteration blurs horizontally into the scratch target, then
// vertically back into the depth target.
constexpr int kBlurIterations = 2;

const char* kSphereVertex = R"(
#version 330 core
layout(location = 0) in vec3 position;
uniform mat4 view;
uniform mat4 projection;
uniform float radius;
uniform float pointScale;
out vec3 viewCenter;
void main() {
    vec4 viewPosition = view * vec4(position, 1.0);
    viewCenter = viewPosition.xyz;
    gl_Position = projection * viewPosition;
    gl_PointSize = max(2.0 * radius * pointScale / gl_Position.w, 1.0);
}
)";

// Writes the linear view depth of the sphere surface, or in the thickness
// pass the length of the pixel ray inside the sphere.
const char* kSphereFragment = R"(
#version 330 core
uniform mat4 projection;
uniform float radius;
uniform bool thicknessPass;
in vec3 viewCenter;
out float value;
void main() {
    vec2 offset = gl_PointCoord * 2.0 - 1.0;
    float distanceSquared = dot(offset, offset);
    if (distanceSquared > 1.0)
        discard;
    float height = sqrt(1.0 - distanceSquared);
    // gl_PointCoord runs downwards in y.
    vec3 surface = viewCenter + radius * vec3(offset.x, -offset.y, height);
    vec4 clip = projection * vec4(surface, 1.0);
    gl_FragDepth = 0.5 * clip.z / clip.w + 0.5;
    value = thicknessPass ? 2.0 * radius * height : -surface.z;
}
)";

const char* kScreenVertex = R"(
#version 330 core
void main() {
    // One triangle that covers the whole screen.
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
)";

// One direction of a narrow-range Gaussian blur (after Truong and Yuksel,
// 2018). Neighbours more than depthRange behind the centre are clamped to
// that range, so edges round off instead of sinking into what lies behind;
// neighbours more than depthRange in front are skipped, so water in front
// does not drag the surface behind it forwards. Depth 0 marks pixels without
// water: they stay empty, and as neighbours they lie infinitely far behind,
// so they too are clamped and every edge rounds off the same way.
const char* kBlurFragment = R"(
#version 330 core
uniform sampler2D depthTexture;
uniform ivec2 direction;
uniform float worldRadius;
uniform float depthRange;
uniform float pointScale;
out float smoothed;
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(depthTexture, pixel, 0).r;
    if (depth <= 0.0) {
        smoothed = 0.0;
        return;
    }
    ivec2 last = textureSize(depthTexture, 0) - 1;
    int radius = int(min(worldRadius * pointScale / depth, 48.0));
    float sigma = max(0.5 * float(radius), 1.0);
    float sum = 0.0;
    float weightSum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        float neighbour = texelFetch(
            depthTexture, clamp(pixel + i * direction, ivec2(0), last), 0).r;
        if (neighbour <= 0.0 || neighbour > depth + depthRange)
            neighbour = depth + depthRange;
        else if (neighbour < depth - depthRange)
            continue;
        float spatial = float(i) / sigma;
        float weight = exp(-0.5 * spatial * spatial);
        sum += neighbour * weight;
        weightSum += weight;
    }
    smoothed = sum / weightSum;
}
)";

// Rebuilds view-space positions and normals from the smoothed depth and
// shades them. The output is premultiplied: the background keeps the share
// (1 - fresnel) * (1 - opacity), where opacity follows Beer-Lambert. Behind
// the front of the surface in front, the output is dimmed by Beer-Lambert
// over the part of that surface's thickness in front of this one.
const char* kShadeFragment = R"(
#version 330 core
uniform sampler2D depthTexture;
uniform sampler2D thicknessTexture;
uniform sampler2D inFrontDepthTexture;
uniform sampler2D inFrontThicknessTexture;
uniform float inFrontAbsorption; // 0 when there is no surface in front
uniform mat4 view;
uniform mat4 projection;
uniform vec3 waterColor;
uniform float absorption;
out vec4 color;

const vec3 kSkyColor = vec3(0.30, 0.40, 0.50);

float depthAt(ivec2 pixel) {
    ivec2 last = textureSize(depthTexture, 0) - 1;
    return texelFetch(depthTexture, clamp(pixel, ivec2(0), last), 0).r;
}

vec3 positionAt(ivec2 pixel, float depth) {
    vec2 ndc = (vec2(pixel) + 0.5) / vec2(textureSize(depthTexture, 0)) *
               2.0 - 1.0;
    return vec3(ndc.x / projection[0][0], ndc.y / projection[1][1], -1.0) *
           depth;
}

// The smaller of the forward and backward differences, so that normals do
// not bend across depth edges.
vec3 tangent(ivec2 pixel, ivec2 step, vec3 center) {
    float forwardDepth = depthAt(pixel + step);
    float backwardDepth = depthAt(pixel - step);
    if (forwardDepth <= 0.0 && backwardDepth <= 0.0)
        return vec3(vec2(step), 0.0);
    vec3 forward = positionAt(pixel + step, forwardDepth) - center;
    vec3 backward = center - positionAt(pixel - step, backwardDepth);
    if (forwardDepth <= 0.0)
        return backward;
    if (backwardDepth <= 0.0)
        return forward;
    return abs(forward.z) < abs(backward.z) ? forward : backward;
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = depthAt(pixel);
    if (depth <= 0.0)
        discard;
    vec3 position = positionAt(pixel, depth);
    vec3 normal = normalize(cross(tangent(pixel, ivec2(1, 0), position),
                                  tangent(pixel, ivec2(0, 1), position)));
    vec3 toEye = normalize(-position);
    vec3 toLight = normalize(mat3(view) * vec3(-0.4, 0.8, 0.5));
    float fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(normal, toEye), 0.0), 5.0);
    float diffuse = 0.35 + 0.65 * max(dot(normal, toLight), 0.0);
    float specular =
        pow(max(dot(normal, normalize(toLight + toEye)), 0.0), 80.0);
    float thickness = texelFetch(thicknessTexture, pixel, 0).r;
    float opacity = 1.0 - exp(-absorption * thickness);
    color = vec4((1.0 - fresnel) * opacity * diffuse * waterColor +
                     fresnel * kSkyColor + 0.6 * specular,
                 1.0 - (1.0 - fresnel) * (1.0 - opacity));
    if (inFrontAbsorption > 0.0) {
        float frontDepth = texelFetch(inFrontDepthTexture, pixel, 0).r;
        if (frontDepth > 0.0 && depth > frontDepth)
            color *= exp(-inFrontAbsorption *
                         min(depth - frontDepth,
                             texelFetch(inFrontThicknessTexture, pixel, 0).r));
    }
    vec4 clip = projection * vec4(position, 1.0);
    gl_FragDepth = 0.5 * clip.z / clip.w + 0.5;
}
)";

} // namespace

bool WaterSurface::initialize(float sphereRadius, const float* color,
                              float absorption) {
    radius = sphereRadius;
    this->absorption = absorption;
    sphereProgram = createShaderProgram(kSphereVertex, kSphereFragment);
    blurProgram = createShaderProgram(kScreenVertex, kBlurFragment);
    shadeProgram = createShaderProgram(kScreenVertex, kShadeFragment);
    if (!sphereProgram || !blurProgram || !shadeProgram)
        return false;
    glUseProgram(shadeProgram);
    glUniform1i(glGetUniformLocation(shadeProgram, "thicknessTexture"), 1);
    glUniform1i(glGetUniformLocation(shadeProgram, "inFrontDepthTexture"), 2);
    glUniform1i(
        glGetUniformLocation(shadeProgram, "inFrontThicknessTexture"), 3);
    glUniform3fv(glGetUniformLocation(shadeProgram, "waterColor"), 1, color);
    glUniform1f(glGetUniformLocation(shadeProgram, "absorption"), absorption);
    glUseProgram(0);

    glGenVertexArrays(1, &vao);
    glGenRenderbuffers(1, &depthBuffer);
    for (Target* target : {&depthTarget, &scratchTarget, &thicknessTarget}) {
        glGenTextures(1, &target->texture);
        glBindTexture(GL_TEXTURE_2D, target->texture);
        // texelFetch ignores filtering, but the texture is incomplete without
        // a non-mipmap minification filter.
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glGenFramebuffers(1, &target->framebuffer);
        glBindFramebuffer(GL_FRAMEBUFFER, target->framebuffer);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, target->texture, 0);
    }
    // A renderbuffer name only becomes an object once it is bound.
    glBindRenderbuffer(GL_RENDERBUFFER, depthBuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, depthTarget.framebuffer);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                              GL_RENDERBUFFER, depthBuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    ready = true;
    return true;
}

bool WaterSurface::resize(int newWidth, int newHeight) {
    if (newWidth == width && newHeight == height)
        return true;
    width = newWidth;
    height = newHeight;
    const auto allocate = [&](const Target& target, GLint format) {
        glBindTexture(GL_TEXTURE_2D, target.texture);
        glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, GL_RED,
                     GL_FLOAT, nullptr);
    };
    allocate(depthTarget, GL_R32F);
    allocate(scratchTarget, GL_R32F);
    allocate(thicknessTarget, GL_R16F);
    glBindRenderbuffer(GL_RENDERBUFFER, depthBuffer);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width,
                          height);
    for (const Target* target : {&depthTarget, &scratchTarget,
                                 &thicknessTarget}) {
        glBindFramebuffer(GL_FRAMEBUFFER, target->framebuffer);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
            GL_FRAMEBUFFER_COMPLETE) {
            std::fprintf(stderr, "Surface framebuffer is incomplete; "
                                 "drawing particles as points\n");
            ready = false;
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return ready;
}

bool WaterSurface::draw(unsigned int positionBuffer, int count,
                        const float* view, const float* projection,
                        int framebufferWidth, int framebufferHeight,
                        const WaterSurface* inFront) {
    drawn = false;
    GLint outputFramebuffer = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &outputFramebuffer);
    const bool drawable = ready && resize(framebufferWidth, framebufferHeight);
    glBindFramebuffer(GL_FRAMEBUFFER, outputFramebuffer);
    if (!drawable)
        return false;
    if (count <= 0)
        return true;
    // Pixels per world unit at unit depth; projection[5] is 1 / tan(fovY / 2).
    const float pointScale = 0.5f * static_cast<float>(height) * projection[5];

    // 1. Depth of the nearest sphere surface, depth-tested among spheres.
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, positionBuffer);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glUseProgram(sphereProgram);
    glUniformMatrix4fv(glGetUniformLocation(sphereProgram, "view"), 1,
                       GL_FALSE, view);
    glUniformMatrix4fv(glGetUniformLocation(sphereProgram, "projection"), 1,
                       GL_FALSE, projection);
    glUniform1f(glGetUniformLocation(sphereProgram, "radius"), radius);
    glUniform1f(glGetUniformLocation(sphereProgram, "pointScale"), pointScale);
    const GLint thicknessPass =
        glGetUniformLocation(sphereProgram, "thicknessPass");
    glBindFramebuffer(GL_FRAMEBUFFER, depthTarget.framebuffer);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUniform1i(thicknessPass, GL_FALSE);
    glDrawArrays(GL_POINTS, 0, count);

    // 2. Thickness: every sphere adds its chord length, without depth test.
    glBindFramebuffer(GL_FRAMEBUFFER, thicknessTarget.framebuffer);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glUniform1i(thicknessPass, GL_TRUE);
    glDrawArrays(GL_POINTS, 0, count);
    glDisable(GL_BLEND);
    glDisableVertexAttribArray(0);

    // 3. Smooth the depth with the separable blur.
    glUseProgram(blurProgram);
    glUniform1f(glGetUniformLocation(blurProgram, "worldRadius"),
                kBlurRadiusScale * radius);
    glUniform1f(glGetUniformLocation(blurProgram, "depthRange"),
                kDepthRangeScale * radius);
    glUniform1f(glGetUniformLocation(blurProgram, "pointScale"), pointScale);
    const GLint direction = glGetUniformLocation(blurProgram, "direction");
    glActiveTexture(GL_TEXTURE0);
    for (int i = 0; i < kBlurIterations; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, scratchTarget.framebuffer);
        glBindTexture(GL_TEXTURE_2D, depthTarget.texture);
        glUniform2i(direction, 1, 0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindFramebuffer(GL_FRAMEBUFFER, depthTarget.framebuffer);
        glBindTexture(GL_TEXTURE_2D, scratchTarget.texture);
        glUniform2i(direction, 0, 1);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    // 4. Shade into the caller's framebuffer, depth-tested against the opaque
    //    scene. The water does not write depth: it is translucent, and the
    //    cloud drawn afterwards would otherwise be cut out behind it. A
    //    surface in front dims this one through its depth and thickness.
    glBindFramebuffer(GL_FRAMEBUFFER, outputFramebuffer);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(shadeProgram);
    glUniformMatrix4fv(glGetUniformLocation(shadeProgram, "view"), 1,
                       GL_FALSE, view);
    glUniformMatrix4fv(glGetUniformLocation(shadeProgram, "projection"), 1,
                       GL_FALSE, projection);
    const bool dimmed = inFront && inFront->drawn;
    glUniform1f(glGetUniformLocation(shadeProgram, "inFrontAbsorption"),
                dimmed ? inFront->absorption : 0.0f);
    if (dimmed) {
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D, inFront->thicknessTarget.texture);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, inFront->depthTarget.texture);
    }
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, thicknessTarget.texture);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, depthTarget.texture);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    drawn = true;
    return true;
}

void WaterSurface::release() {
    for (Target* target : {&depthTarget, &scratchTarget, &thicknessTarget}) {
        if (target->framebuffer)
            glDeleteFramebuffers(1, &target->framebuffer);
        if (target->texture)
            glDeleteTextures(1, &target->texture);
        *target = Target{};
    }
    if (depthBuffer)
        glDeleteRenderbuffers(1, &depthBuffer);
    if (vao)
        glDeleteVertexArrays(1, &vao);
    for (unsigned int* program : {&sphereProgram, &blurProgram,
                                  &shadeProgram}) {
        if (*program)
            glDeleteProgram(*program);
        *program = 0;
    }
    depthBuffer = vao = 0;
    width = height = 0;
    ready = false;
}
