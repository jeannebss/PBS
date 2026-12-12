#pragma once

#include <glm/vec2.hpp>
#include <string>

namespace render {

// Window, loop, and visualization parameters accessible from outside the render module.
struct RenderParams {
    int windowWidth = 1280;
    int windowHeight = 720;
    int framebufferWidth = 1280;
    int framebufferHeight = 720;
    std::string windowTitle = "Waterfall";
    bool vsync = true;

    // Simulation playback controls driven by ImGui and read by App.
    bool running = true;
    bool stepRequested = false;
    int substepsPerFrame = 1;

    // Camera (2D orthographic domain view by default)
    glm::vec2 viewCenter{2.0f, 1.8f};
    float viewHalfHeight = 2.2f;

    // Visual toggles & scaling
    float waterRadiusScale = 0.75f;
    float sprayRadiusScale = 0.35f;
    float cloudDensityScale = 500.0f;
    bool showTerrain = true;
    bool showCloud = true;
    bool showWater = true;
    bool showSpray = true;
};

} // namespace render
