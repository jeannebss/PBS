#pragma once

// Screen-space liquid surface, used for the water and for the spray. Draws
// particles as spheres into offscreen depth and thickness textures, smooths
// the depth with a narrow-range blur, then shades the smoothed surface into
// the bound framebuffer.
class WaterSurface {
public:
    WaterSurface() = default;
    WaterSurface(const WaterSurface&) = delete;
    WaterSurface& operator=(const WaterSurface&) = delete;

    // color is the RGB of light that passes through the liquid, absorption
    // its Beer-Lambert coefficient per world unit.
    bool initialize(float sphereRadius, const float* color, float absorption);
    // Draws into the bound framebuffer, which must match the given size,
    // have a depth buffer, be covered by the viewport and already hold the
    // opaque scene. view and projection are column-major 4x4
    // matrices. Leaves blending off and depth testing on. Returns false if the
    // surface cannot be drawn, so the caller can draw points instead.
    // inFront, if given, is a surface drawn earlier in the same frame: where
    // this surface lies behind its front, it is dimmed by inFront's
    // absorption over the part of inFront's thickness in front of it.
    bool draw(unsigned int positionBuffer, int count, const float* view,
              const float* projection, int framebufferWidth,
              int framebufferHeight, const WaterSurface* inFront = nullptr);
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
    float absorption = 0.0f;
    int width = 0;
    int height = 0;
    bool ready = false;
    bool drawn = false; // the textures hold the surface of the last draw
};
