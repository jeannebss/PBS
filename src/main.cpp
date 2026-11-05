#include "polyscope/polyscope.h"
#include "polyscope/point_cloud.h"
#include "Params.h"
#include "Types.h"

int main() {
    Params P;
    WaterParticles water;
    for (int i = 0; i < 100; ++i)
        water.x.push_back({0.01 * (i % 10), 0.01 * (i / 10), 0.0});

    polyscope::init();
    auto* pc = polyscope::registerPointCloud("water", water.x);

    polyscope::state::userCallback = [&]() {
        // TODO
    };
    polyscope::show();
}