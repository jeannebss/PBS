#pragma once

// Screen-space water surface. Draws the water particles as spheres into
// offscreen depth and thickness textures, smooths the depth with a bilateral
// blur, then shades the smoothed surface into the default framebuffer.
class WaterSurface {
public:
    WaterSurface() = default;
    WaterSurface(const WaterSurface&) = delete;
    WaterSurface& operator=(const WaterSurface&) = delete;

    bool initialize(float particleSpacing);
    // Draws into the bound framebuffer, which must match the given size,
    // have a depth buffer, be covered by the viewport and already hold the
    // opaque scene. view and projection are column-major 4x4
    // matrices. Leaves blending off and depth testing on. Returns false if the
    // surface cannot be drawn, so the caller can draw points instead.
    bool draw(unsigned int positionBuffer, int count, const float* view,
              const float* projection, int framebufferWidth,
              int framebufferHeight);
    void release();

private:
    struct Target {
        unsigned int framebuffer = 0;
        unsigned int texture = 0;
    };

    bool resize(int newWidth, int newHeight);

    Target depthTarget;     // linear view depth of the nearest sphere
    Target scratchTarget;   // intermediate result of the separable blur
    Target thicknessTarget; // summed sphere thickness along each pixel ray
    unsigned int depthBuffer = 0;
    unsigned int sphereProgram = 0;
    unsigned int blurProgram = 0;
    unsigned int shadeProgram = 0;
    unsigned int vao = 0;
    float radius = 0.0f;
    int width = 0;
    int height = 0;
    bool ready = false;
};
