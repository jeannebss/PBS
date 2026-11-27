#pragma once
#include <Eigen/Dense>

// Shared terrain: cliff, basin, rock (Adrien).
// Skeleton: no terrain yet, the methods below return neutral values.
class Scene {
public:
    // Geometric query used by the SPH collisions (and later the grid / spray):
    // returns true if x is inside the terrain; then `closest` = nearest surface
    // point and `normal` = outward unit normal at that point.
    bool insideSolid(const Eigen::Vector3d& /*x*/, Eigen::Vector3d& /*closest*/,
                     Eigen::Vector3d& /*normal*/) const {
        return false;
    }

    // Height of the terrain surface at abscissa x
    // (used by Injector::prefill to lay the initial water on the ground).
    double surfaceY(double /*x*/) const {
        return 0.0;
    }

    // x of the lip (edge of the cliff); the basin is on its right
    // (used to remove particles only in the basin).
    double cliffEdgeX() const {
        return 0.0;
    }
};
