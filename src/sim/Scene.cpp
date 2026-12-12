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
    const Eigen::Vector2d center(0.5, 1.6);
    const Eigen::Vector2d halfSize(0.5, 1.4);
    Eigen::Vector2d point(x.x() - center.x(), x.y() - center.y());
    Eigen::Vector2d q = point.cwiseAbs() - halfSize;
    Eigen::Vector2d outside = q.cwiseMax(0.0);
    const double outsideDistance = outside.norm();
    const double insideDistance = std::min(std::max(q.x(), q.y()), 0.0);
    return outsideDistance + insideDistance;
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

double Scene::cliffTopY() const {
    return kCliffTopY;
}

double Scene::basinFloorY() const {
    return kBasinFloorY;
}

Eigen::Vector2d Scene::rockCenter() const {
    return {kRockCenterX, kRockCenterY};
}

Eigen::Vector2d Scene::rockRadii() const {
    return {kRockRadiusX, kRockRadiusY};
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

bool Scene::segmentIntersectsSolid(const Eigen::Vector3d& from,
                                   const Eigen::Vector3d& to,
                                   Eigen::Vector3d& closest,
                                   Eigen::Vector3d& normal) const {
    Eigen::Vector3d ignoredClosest;
    Eigen::Vector3d ignoredNormal;

    const bool fromInside = insideSolid(from, ignoredClosest, ignoredNormal);
    if (fromInside) {
        Eigen::Vector3d inside = from;
        Eigen::Vector3d outside = to;
        if (!insideSolid(to, ignoredClosest, ignoredNormal)) {
            for (int iteration = 0; iteration < 20; ++iteration) {
                const Eigen::Vector3d midpoint = 0.5 * (inside + outside);
                if (insideSolid(midpoint, ignoredClosest, ignoredNormal)) {
                    inside = midpoint;
                } else {
                    outside = midpoint;
                }
            }
            return insideSolid(inside, closest, normal);
        }
        return insideSolid(to, closest, normal);
    }

    Eigen::Vector3d outside = from;
    Eigen::Vector3d previous = from;
    bool previousInside = false;

    for (int sample = 1; sample <= 32; ++sample) {
        const double t = static_cast<double>(sample) / 32.0;
        Eigen::Vector3d point = from + t * (to - from);
        Eigen::Vector3d sampleClosest;
        Eigen::Vector3d sampleNormal;
        const bool pointInside =
            insideSolid(point, sampleClosest, sampleNormal);

        if (pointInside) {
            Eigen::Vector3d inside = point;
            for (int iteration = 0; iteration < 20; ++iteration) {
                const Eigen::Vector3d midpoint = 0.5 * (outside + inside);
                if (insideSolid(midpoint, ignoredClosest, ignoredNormal)) {
                    inside = midpoint;
                } else {
                    outside = midpoint;
                }
            }
            return insideSolid(inside, closest, normal);
        }

        previous = point;
        previousInside = pointInside;
        outside = point;
    }

    (void)previousInside;
    (void)previous;
    return false;
}