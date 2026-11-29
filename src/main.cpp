#include "polyscope/polyscope.h"
#include "polyscope/point_cloud.h"
#include "polyscope/volume_grid.h"

#include "sim/Simulation.h"

int main() {
    Simulation simulation;
    Params& P = simulation.params();
    WaterParticles& water = simulation.waterParticles();
    SprayParticles& spray = simulation.sprayParticles();
    MACGrid& grid = simulation.sprayCloud();

    polyscope::init();
    polyscope::options::openImGuiWindowForUserCallback = true;

    auto* waterCloud = polyscope::registerPointCloud("water particles", water.x);
    waterCloud->setPointRadius(P.spacing);

    auto* sprayCloud = polyscope::registerPointCloud("splashing spray", spray.x);
    sprayCloud->setPointRadius(P.spacing * 0.5);

    glm::vec3 gridLow{
        static_cast<float>(P.boxMin.x()),
        static_cast<float>(P.boxMin.y()),
        static_cast<float>(P.boxMin.z())};
    glm::vec3 gridHigh{
        static_cast<float>(P.boxMax.x()),
        static_cast<float>(P.boxMax.y()),
        static_cast<float>(P.boxMax.z())};
    auto* psGrid = polyscope::registerVolumeGrid(
        "spray cloud",
        {static_cast<uint32_t>(P.nx + 1),
         static_cast<uint32_t>(P.ny + 1),
         static_cast<uint32_t>(P.nz + 1)},
        gridLow,
        gridHigh);

    std::vector<float> cloudDensity(static_cast<size_t>(P.nx) * P.ny * P.nz, 0.0f);
    auto* cloudQuantity =
        psGrid->addCellScalarQuantity("cloud density", cloudDensity);
    cloudQuantity->setEnabled(true);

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
            waterCloud->setPointRadius(P.spacing);
        } else {
            waterCloud->updatePointPositions(water.x);
        }

        if (sprayCloud->nPoints() != spray.size()) {
            sprayCloud->remove();
            sprayCloud = polyscope::registerPointCloud("splashing spray", spray.x);
            sprayCloud->setPointRadius(P.spacing * 0.5);
        } else {
            sprayCloud->updatePointPositions(spray.x);
        }

        const std::vector<double>& density = grid.density();
        cloudDensity.resize(density.size());
        for (size_t i = 0; i < density.size(); ++i) {
            cloudDensity[i] = static_cast<float>(density[i]);
        }
        cloudQuantity->values.ensureHostBufferAllocated();
        cloudQuantity->values.data = cloudDensity;
        cloudQuantity->values.markHostBufferUpdated();
    };

    polyscope::show();
}