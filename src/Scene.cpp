#include "Scene.h"

#include <cmath>

namespace {
constexpr double kCliffEdgeX = 1.0;
constexpr double kCliffTopY = 3.0;
constexpr double kBasinFloorY = 0.2;
constexpr double kRockCenterX = 2.2;
constexpr double kRockCenterY = 0.55;
constexpr double kRockRadiusX = 0.45;
constexpr double kRockRadiusY = 0.35;
constexpr double kSdfEpsilon = 1e-4;

double basinFloorSdf(const Eigen::Vector3d& x) {
    return x.y() - kBasinFloorY;
}

double cliffSdf(const Eigen::Vector3d& x) {
    const bool outsideRight = x.x() > kCliffEdgeX;
    const double dx = outsideRight ? x.x() - kCliffEdgeX : 0.0;

    double dy = 0.0;
    if (x.y() < kBasinFloorY) {
        dy = kBasinFloorY - x.y();
    } else if (x.y() > kCliffTopY) {
        dy = x.y() - kCliffTopY;
    }

    if (outsideRight || dy > 0.0) {
        return std::sqrt(dx * dx + dy * dy);
    }

    return -std::min({kCliffEdgeX - x.x(),
                      x.y() - kBasinFloorY,
                      kCliffTopY - x.y()});
}

double rockSdf(const Eigen::Vector3d& x) {
    const double dx = (x.x() - kRockCenterX) / kRockRadiusX;
    const double dy = (x.y() - kRockCenterY) / kRockRadiusY;
    const double ellipseRadius = std::sqrt(dx * dx + dy * dy);
    return (ellipseRadius - 1.0) *
           std::min(kRockRadiusX, kRockRadiusY);
}
} // namespace

double Scene::surfaceY(double x) const {
    return x < kCliffEdgeX ? kCliffTopY : kBasinFloorY;
}

double Scene::cliffEdgeX() const {
    return kCliffEdgeX;
}

bool Scene::insideSolid(const Eigen::Vector3d& x,
                        Eigen::Vector3d& closest,
                        Eigen::Vector3d& normal) const {
    auto sdf = [&](const Eigen::Vector3d& point) {
        return std::min({basinFloorSdf(point),
                         cliffSdf(point),
                         rockSdf(point)});
    };

    const double signedDistance = sdf(x);
    if (signedDistance >= 0.0) {
        return false;
    }

    Eigen::Vector3d gradient;
    gradient.x() =
        (sdf(Eigen::Vector3d(x.x() + kSdfEpsilon, x.y(), x.z())) -
         sdf(Eigen::Vector3d(x.x() - kSdfEpsilon, x.y(), x.z()))) /
        (2.0 * kSdfEpsilon);
    gradient.y() =
        (sdf(Eigen::Vector3d(x.x(), x.y() + kSdfEpsilon, x.z())) -
         sdf(Eigen::Vector3d(x.x(), x.y() - kSdfEpsilon, x.z()))) /
        (2.0 * kSdfEpsilon);
    gradient.z() =
        (sdf(Eigen::Vector3d(x.x(), x.y(), x.z() + kSdfEpsilon)) -
         sdf(Eigen::Vector3d(x.x(), x.y(), x.z() - kSdfEpsilon))) /
        (2.0 * kSdfEpsilon);

    if (gradient.norm() > 1e-12) {
        normal = gradient.normalized();
    } else {
        normal = Eigen::Vector3d::UnitY();
    }

    closest = x - signedDistance * normal;
    return true;
}