#include "polyscope/polyscope.h"
#include "polyscope/point_cloud.h"
#include "polyscope/surface_mesh.h"

#include "sim/Simulation.h"
#include <cmath>

namespace {
polyscope::SurfaceMesh* registerTerrain() {
    std::vector<glm::vec3> vertices;
    std::vector<std::vector<size_t>> faces;

    const float z = -0.02f;

    // Cliff and basin floor, drawn as visible filled polygons.
    size_t base = vertices.size();
    vertices.insert(vertices.end(), {
        {-0.10f, 0.20f, z},
        {1.00f, 0.20f, z},
        {1.00f, 3.00f, z},
        {-0.10f, 3.00f, z},
    });
    faces.push_back({base, base + 1, base + 2});
    faces.push_back({base, base + 2, base + 3});

    base = vertices.size();
    vertices.insert(vertices.end(), {
        {1.00f, 0.00f, z},
        {4.00f, 0.00f, z},
        {4.00f, 0.20f, z},
        {1.00f, 0.20f, z},
    });
    faces.push_back({base, base + 1, base + 2});
    faces.push_back({base, base + 2, base + 3});

    // Elliptical rock.
    constexpr int segments = 32;
    const size_t rockCenter = vertices.size();
    vertices.push_back({2.20f, 0.55f, z});
    for (int i = 0; i < segments; ++i) {
        const float angle =
            static_cast<float>(2.0 * 3.14159265358979323846 * i / segments);
        vertices.push_back({
            2.20f + 0.45f * std::cos(angle),
            0.55f + 0.35f * std::sin(angle),
            z,
        });
    }
    for (int i = 0; i < segments; ++i) {
        faces.push_back({
            rockCenter,
            rockCenter + 1 + i,
            rockCenter + 1 + ((i + 1) % segments),
        });
    }

    auto* terrain =
        polyscope::registerSurfaceMesh("terrain", vertices, faces);
    terrain->setSurfaceColor(glm::vec3(0.42f, 0.38f, 0.32f));
    terrain->setEdgeColor(glm::vec3(0.18f, 0.16f, 0.14f));
    terrain->setMaterial("clay");
    return terrain;
}
}

int main() {
    Simulation simulation;
    Params& P = simulation.params();
    WaterParticles& water = simulation.waterParticles();
    SprayParticles& spray = simulation.sprayParticles();
    MACGrid& grid = simulation.sprayCloud();

    polyscope::init();
    polyscope::options::openImGuiWindowForUserCallback = true;

    auto* waterCloud = polyscope::registerPointCloud("water particles", water.x);
    waterCloud->setPointRadius(P.spacing * 0.75, false);
    waterCloud->setPointColor(glm::vec3(0.08f, 0.45f, 0.95f));
    waterCloud->setMaterial("clay");

    auto* sprayCloud = polyscope::registerPointCloud("splashing spray", spray.x);
    sprayCloud->setPointRadius(P.spacing * 0.35, false);
    sprayCloud->setPointColor(glm::vec3(0.75f, 0.92f, 1.0f));
    sprayCloud->setMaterial("wax");

    registerTerrain();

    std::vector<glm::vec3> cloudPoints;
    cloudPoints.reserve(static_cast<size_t>(P.nx) * P.ny * P.nz);
    for (int k = 0; k < P.nz; ++k) {
        for (int j = 0; j < P.ny; ++j) {
            for (int i = 0; i < P.nx; ++i) {
                cloudPoints.push_back(glm::vec3(
                    static_cast<float>((i + 0.5) * P.gridH),
                    static_cast<float>((j + 0.5) * P.gridH),
                    static_cast<float>((k + 0.5) * P.gridH)));
            }
        }
    }

    std::vector<float> cloudDensity(cloudPoints.size(), 0.0f);
    std::vector<float> cloudOpacity(cloudPoints.size(), 0.0f);
    auto* cloudCloud =
        polyscope::registerPointCloud("spray cloud", cloudPoints);
    cloudCloud->setPointRadius(P.gridH * 0.45, false);
    cloudCloud->setPointColor(glm::vec3(0.65f, 0.82f, 1.0f));
    cloudCloud->setMaterial("wax");

    auto* cloudQuantity =
        cloudCloud->addScalarQuantity("cloud density", cloudDensity);
    cloudQuantity->setEnabled(true);
    cloudQuantity->setColorMap("coolwarm");

    auto* opacityQuantity =
        cloudCloud->addScalarQuantity("cloud opacity", cloudOpacity);
    opacityQuantity->setEnabled(false);
    cloudCloud->setTransparencyQuantity(opacityQuantity);

    bool running = true;
    bool stepRequested = false;
    int substepsPerFrame = 1;
    float uiDt = static_cast<float>(P.dt);
    float uiGravityY = static_cast<float>(P.gravity.y());
    float uiNu = static_cast<float>(P.nu);
    float uiDragCoefficient = static_cast<float>(P.Cr);
    float uiAirDensity = static_cast<float>(P.rhoAir);
    float uiSprayLifetime = static_cast<float>(P.sprayLifetime);
    float uiCloudBuoyancy = static_cast<float>(P.cloudBuoyancy);
    float cloudOpacityScale = static_cast<float>(P.beta);

    polyscope::state::userCallback = [&]() {
        ImGui::Checkbox("Running", &running);
        ImGui::SliderInt("Substeps/frame", &substepsPerFrame, 1, 20);

        ImGui::Separator();
        ImGui::SliderFloat("Timestep", &uiDt, 0.0001f, 0.01f);
        ImGui::SliderFloat("Gravity", &uiGravityY, -20.0f, 20.0f);
        ImGui::SliderFloat("SPH viscosity", &uiNu, 0.0f, 0.5f);
        ImGui::SliderFloat("Drag coefficient", &uiDragCoefficient, 0.0f, 2.0f);
        ImGui::SliderFloat("Air density", &uiAirDensity, 0.0f, 3.0f);
        ImGui::SliderFloat("Spray lifetime", &uiSprayLifetime, 0.1f, 5.0f);
        ImGui::SliderFloat("Cloud buoyancy", &uiCloudBuoyancy, 0.0f, 0.02f);
        ImGui::SliderFloat("Cloud density scale", &cloudOpacityScale, 1.0f, 2000.0f);
        P.dt = uiDt;
        P.gravity.y() = uiGravityY;
        P.nu = uiNu;
        P.Cr = uiDragCoefficient;
        P.rhoAir = uiAirDensity;
        P.sprayLifetime = uiSprayLifetime;
        P.cloudBuoyancy = uiCloudBuoyancy;

        if (ImGui::Button("Step")) {
            stepRequested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            simulation.reset();
        }

        if (running || stepRequested) {
            int stepCount = running ? substepsPerFrame : 1;
            for (int step = 0; step < stepCount; ++step) {
                simulation.step();
            }
            stepRequested = false;
        }

        if (waterCloud->nPoints() != water.size()) {
            waterCloud->remove();
            waterCloud = polyscope::registerPointCloud("water particles", water.x);
            waterCloud->setPointRadius(P.spacing * 0.75, false);
            waterCloud->setPointColor(glm::vec3(0.08f, 0.45f, 0.95f));
            waterCloud->setMaterial("clay");
        } else {
            waterCloud->updatePointPositions(water.x);
        }

        if (sprayCloud->nPoints() != spray.size()) {
            sprayCloud->remove();
            sprayCloud = polyscope::registerPointCloud("splashing spray", spray.x);
            sprayCloud->setPointRadius(P.spacing * 0.35, false);
            sprayCloud->setPointColor(glm::vec3(0.75f, 0.92f, 1.0f));
            sprayCloud->setMaterial("wax");
        } else {
            sprayCloud->updatePointPositions(spray.x);
        }

        const std::vector<double>& density = grid.density();
        cloudDensity.resize(density.size());
        cloudOpacity.resize(density.size());
        for (size_t i = 0; i < density.size(); ++i) {
            const float normalized =
                std::clamp(static_cast<float>(density[i]) / cloudOpacityScale,
                           0.0f, 1.0f);
            cloudDensity[i] = normalized;
            cloudOpacity[i] = normalized;
        }
        cloudQuantity->values.ensureHostBufferAllocated();
        cloudQuantity->values.data = cloudDensity;
        cloudQuantity->values.markHostBufferUpdated();

        opacityQuantity->values.ensureHostBufferAllocated();
        opacityQuantity->values.data = cloudOpacity;
        opacityQuantity->values.markHostBufferUpdated();
    };

    polyscope::show();
}