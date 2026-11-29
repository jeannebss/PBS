// cloud_demo: stand-alone test bed for the cloud solver (src/grid/).
//
// Runs MACGrid without SPH or the real spray module. A fake emitter throws
// droplets up from the basin, and the grid is driven through the same calls
// the coupling will make every step:
//     clearSources() -> splatSpray(spray) -> step(P)
// sampleVelocity(x) is drawn as arrows at the cell centres.
//
// Conventions the drawing code assumes:
//   - The domain is [0, nx*h] x [0, ny*h] x [0, nz*h], with h = gridH.
//   - density() holds nx*ny*nz values, cell (i, j, k) at index
//     i + nx * (j + ny * k) (x fastest, as Polyscope orders cells).
//   - nz == 1 is the 2D case: one layer of cells, viewed from the front.

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numbers>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "polyscope/point_cloud.h"
#include "polyscope/polyscope.h"
#include "polyscope/view.h"
#include "polyscope/volume_grid.h"

#include "Params.h"
#include "Types.h"
#include "grid/MACGrid.h"

namespace {

using Vec3 = Eigen::Vector3d;
using Terrain = std::function<double(const Vec3&)>;

// Signed distance to an axis-aligned box, negative inside.
double boxDistance(const Vec3& x, const Vec3& lo, const Vec3& hi) {
    const Vec3 q = (x - 0.5 * (lo + hi)).cwiseAbs() - 0.5 * (hi - lo);
    return q.cwiseMax(0.0).norm() + std::min(q.maxCoeff(), 0.0);
}

// Everything the GUI can change.
struct Settings {
    // Obstacles (paper Fig. 3): a wall behind the waterfall on the left and a
    // rock in front of the basin. Boxes for now; the shared terrain replaces them.
    float wallWidth = 0.2f;
    float rockX = 2.6f, rockWidth = 0.6f, rockHeight = 1.2f;

    // Fake spray: droplets thrown up where the waterfall hits the basin.
    bool emit = true;
    float emitX = 0.6f, emitY = 0.1f;
    float emitRate = 2000.0f;                // droplets per second
    float minSpeed = 2.0f, maxSpeed = 5.0f;  // m/s
    float spreadDeg = 45.0f;                 // half-angle of the cone around +y

    bool running = false;
    int stepsPerFrame = 10;
    bool showVelocity = true;
};

class CloudDemo {
public:
    CloudDemo() {
        const double h = P_.gridH;
        const bool is2D = P_.nz == 1;

        polyscope::options::groundPlaneMode = polyscope::GroundPlaneMode::None;
        if (is2D) polyscope::view::setNavigateStyle(polyscope::NavigateStyle::Planar);

        for (int k = 0; k < P_.nz; ++k)
            for (int j = 0; j < P_.ny; ++j)
                for (int i = 0; i < P_.nx; ++i)
                    cellCenters_.emplace_back((i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h);

        // In 2D the slab is drawn just behind z = 0, so the points (at z = h/2)
        // stay visible in front of it instead of being hidden inside the cells.
        const float zLo = is2D ? static_cast<float>(-h) : 0.0f;
        const float zHi = is2D ? 0.0f : static_cast<float>(P_.nz * h);
        volume_ = polyscope::registerVolumeGrid(
            "cloud", glm::uvec3(P_.nx + 1, P_.ny + 1, P_.nz + 1),
            glm::vec3(0.0f, 0.0f, zLo),
            glm::vec3(static_cast<float>(P_.nx * h), static_cast<float>(P_.ny * h), zHi));

        centers_ = polyscope::registerPointCloud("cell centres", cellCenters_);
        centers_->setPointRadius(0.05 * h, false)->setPointColor({0.6f, 0.6f, 0.6f});

        reset();
        polyscope::view::resetCameraToHomeView();
    }

    // Called by Polyscope once per rendered frame.
    void frame() {
        const bool stepOnce = gui();
        if (S_.running || stepOnce) {
            const int n = S_.running ? S_.stepsPerFrame : 1;
            for (int s = 0; s < n; ++s) step();
            dirty_ = true;
        }
        if (dirty_) {
            draw();
            dirty_ = false;
        }
    }

private:
    void reset() {
        grid_ = std::make_unique<MACGrid>(P_);
        updateTerrain();
        spray_ = {};
        emitCarry_ = 0.0;
        time_ = 0.0;
        dirty_ = true;
    }

    // One simulation step, in the order the coupling will use.
    void step() {
        if (S_.emit) emitSpray();
        moveSpray();
        grid_->clearSources();
        grid_->splatSpray(spray_);
        grid_->step(P_);
        time_ += P_.dt;
    }

    void updateTerrain() {
        const double depth = P_.nz * P_.gridH + 1.0;  // boxes span the whole depth
        const double top = P_.ny * P_.gridH + 1.0;
        const Vec3 wallLo(-1.0, -1.0, -1.0), wallHi(S_.wallWidth, top, depth);
        const Vec3 rockLo(S_.rockX, -1.0, -1.0);
        const Vec3 rockHi(S_.rockX + S_.rockWidth, S_.rockHeight, depth);
        terrain_ = [=](const Vec3& x) {
            return std::min(boxDistance(x, wallLo, wallHi), boxDistance(x, rockLo, rockHi));
        };
        grid_->setSolids(terrain_);
        drawSolids();
    }

    // ---- Fake spray (the real spray module, Eqs. 17-19, replaces this) ----

    void emitSpray() {
        emitCarry_ += S_.emitRate * P_.dt;
        const int n = static_cast<int>(emitCarry_);
        emitCarry_ -= n;

        std::uniform_real_distribution<double> U(-1.0, 1.0);
        const double spread = S_.spreadDeg * std::numbers::pi / 180.0;
        const double zMid = 0.5 * P_.nz * P_.gridH;
        const bool is2D = P_.nz == 1;

        for (int i = 0; i < n; ++i) {
            const double a = spread * U(rng_);               // tilt in the x-y plane
            const double b = is2D ? 0.0 : spread * U(rng_);  // tilt towards z
            const Vec3 dir = Vec3(std::sin(a), std::cos(a), std::sin(b)).normalized();
            const double speed = S_.minSpeed + (S_.maxSpeed - S_.minSpeed) * 0.5 * (U(rng_) + 1.0);
            const double z = is2D ? zMid : zMid * (1.0 + 0.5 * U(rng_));

            spray_.x.emplace_back(S_.emitX, S_.emitY, z);
            spray_.v.push_back(speed * dir);
            spray_.age.push_back(0.0);
        }
    }

    // Ballistic motion only (no drag), removed after the spray lifetime, when
    // leaving the domain or when entering an obstacle.
    void moveSpray() {
        const Vec3 hi(P_.nx * P_.gridH, P_.ny * P_.gridH, P_.nz * P_.gridH);
        size_t kept = 0;
        for (size_t i = 0; i < spray_.size(); ++i) {
            const Vec3 v = spray_.v[i] + P_.gravity * P_.dt;
            const Vec3 x = spray_.x[i] + v * P_.dt;
            const double age = spray_.age[i] + P_.dt;

            const bool inDomain = (x.array() >= 0.0).all() && (x.array() <= hi.array()).all();
            if (age > P_.sprayLifetime || !inDomain || terrain_(x) < 0.0) continue;

            spray_.x[kept] = x;
            spray_.v[kept] = v;
            spray_.age[kept] = age;
            ++kept;
        }
        spray_.x.resize(kept);
        spray_.v.resize(kept);
        spray_.age.resize(kept);
    }

    // ---- Drawing ----

    // Polyscope remembers display settings (colour, radius, colormap, shown or
    // hidden) per name, even when a structure is registered again. Our defaults
    // are applied only the first time, so changes made in the GUI stick.
    bool firstTime(const std::string& name) { return styled_.insert(name).second; }

    void drawSolids() {
        std::vector<Vec3> solid;
        for (const Vec3& c : cellCenters_)
            if (terrain_(c) < 0.0) solid.push_back(c);

        if (solid.empty()) {
            polyscope::removePointCloud("solid cells");
        } else {
            auto* pc = polyscope::registerPointCloud("solid cells", solid);
            if (firstTime("solid cells"))
                pc->setPointRadius(0.5 * P_.gridH, false)->setPointColor({0.45f, 0.40f, 0.35f});
        }
        dirty_ = true;
    }

    void draw() {
        // Cloud density, once the grid provides one value per cell.
        const std::vector<double>& density = grid_->density();
        if (density.size() == cellCenters_.size()) {
            auto* q = volume_->addCellScalarQuantity("density", density);
            if (firstTime("density")) {
                q->setColorMap("blues");
                q->setEnabled(true);
            }
        }

        if (spray_.size() > 0) {
            auto* pc = polyscope::registerPointCloud("fake spray", spray_.x);
            if (firstTime("fake spray"))
                pc->setPointRadius(0.1 * P_.gridH, false)->setPointColor({0.15f, 0.95f, 0.9f});
        } else {
            polyscope::removePointCloud("fake spray");
        }

        if (S_.showVelocity) {
            std::vector<Vec3> u(cellCenters_.size());
            for (size_t c = 0; c < u.size(); ++c) u[c] = grid_->sampleVelocity(cellCenters_[c]);
            auto* q = centers_->addVectorQuantity("air velocity", u);
            if (firstTime("air velocity")) q->setEnabled(true);
        }
    }

    // Returns true when "Step" was pressed.
    bool gui() {
        ImGui::Checkbox("Run", &S_.running);
        ImGui::SameLine();
        const bool stepOnce = ImGui::Button("Step");
        ImGui::SameLine();
        if (ImGui::Button("Reset")) reset();
        ImGui::SliderInt("Steps per frame", &S_.stepsPerFrame, 1, 100);
        ImGui::Text("t = %.3f s   dt = %.4f s   droplets: %zu", time_, P_.dt, spray_.size());
        ImGui::Text("Grid %d x %d x %d, h = %.3f m", P_.nx, P_.ny, P_.nz, P_.gridH);
        if (ImGui::Checkbox("Show air velocity", &S_.showVelocity)) {
            centers_->setEnabled(S_.showVelocity);
            dirty_ = true;
        }

        const float width = static_cast<float>(P_.nx * P_.gridH);
        const float height = static_cast<float>(P_.ny * P_.gridH);

        if (ImGui::CollapsingHeader("Obstacles", ImGuiTreeNodeFlags_DefaultOpen)) {
            bool changed = false;
            changed |= ImGui::SliderFloat("Wall width", &S_.wallWidth, 0.0f, 0.5f * width);
            changed |= ImGui::SliderFloat("Rock x", &S_.rockX, 0.0f, width);
            changed |= ImGui::SliderFloat("Rock width", &S_.rockWidth, 0.0f, width);
            changed |= ImGui::SliderFloat("Rock height", &S_.rockHeight, 0.0f, height);
            if (changed) updateTerrain();
        }

        if (ImGui::CollapsingHeader("Fake spray", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Emit", &S_.emit);
            ImGui::SliderFloat("Emitter x", &S_.emitX, 0.0f, width);
            ImGui::SliderFloat("Emitter y", &S_.emitY, 0.0f, height);
            ImGui::SliderFloat("Rate (1/s)", &S_.emitRate, 0.0f, 20000.0f, "%.0f");
            ImGui::DragFloatRange2("Speed (m/s)", &S_.minSpeed, &S_.maxSpeed, 0.05f, 0.0f, 20.0f);
            ImGui::SliderFloat("Spread (deg)", &S_.spreadDeg, 0.0f, 90.0f);
        }
        return stepOnce;
    }

    Params P_;
    Settings S_;
    std::unique_ptr<MACGrid> grid_;
    Terrain terrain_;
    SprayParticles spray_;
    std::mt19937 rng_{42};
    double emitCarry_ = 0.0;
    double time_ = 0.0;

    std::vector<Vec3> cellCenters_;
    polyscope::VolumeGrid* volume_ = nullptr;
    polyscope::PointCloud* centers_ = nullptr;
    std::set<std::string> styled_;  // names whose default style is applied
    bool dirty_ = true;
};

}  // namespace

int main() {
    polyscope::options::programName = "cloud_demo";
    polyscope::init();

    CloudDemo demo;
    polyscope::state::userCallback = [&] { demo.frame(); };
    polyscope::show();
}
