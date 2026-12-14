#include "sim/Scene.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr double kCliffEdgeX = 1.0;
constexpr double kBasinFloorY = 0.2;
constexpr double kRockCenterX = 2.2;
constexpr double kRockCenterY = 0.55;
constexpr double kRockRadiusX = 0.45;
constexpr double kRockRadiusY = 0.35;
constexpr double kEpsilon = 1e-4;

double basinFloorSdf(const Vec3& p) {
    return p.y() - kBasinFloorY;
}

double cliffSdf(const Vec3& p) {
    const double px = p.x() - 0.5;
    const double py = p.y() - 1.6;
    const double qx = std::abs(px) - 0.5;
    const double qy = std::abs(py) - 1.4;
    const double outsideX = std::max(qx, 0.0);
    const double outsideY = std::max(qy, 0.0);
    const double outside = std::sqrt(outsideX * outsideX + outsideY * outsideY);
    const double inside = std::min(std::max(qx, qy), 0.0);
    return outside + inside;
}

double rockSdf(const Vec3& p) {
    const double dx = (p.x() - kRockCenterX) / kRockRadiusX;
    const double dy = (p.y() - kRockCenterY) / kRockRadiusY;
    return (std::sqrt(dx * dx + dy * dy) - 1.0) *
           std::min(kRockRadiusX, kRockRadiusY);
}

double sdf(const Vec3& p) {
    return std::min({basinFloorSdf(p), cliffSdf(p), rockSdf(p)});
}
}

double Scene::surfaceY(double x) const {
    return x < kCliffEdgeX ? 3.0 : kBasinFloorY;
}

double Scene::cliffEdgeX() const {
    return kCliffEdgeX;
}

bool Scene::insideSolid(const Vec3& x, Vec3& closest, Vec3& normal) const {
    const double distance = sdf(x);
    if (distance >= 0.0)
        return false;

    Vec3 gradient{
        (sdf(Vec3{x.x() + kEpsilon, x.y(), x.z()}) -
         sdf(Vec3{x.x() - kEpsilon, x.y(), x.z()})) / (2.0 * kEpsilon),
        (sdf(Vec3{x.x(), x.y() + kEpsilon, x.z()}) -
         sdf(Vec3{x.x(), x.y() - kEpsilon, x.z()})) / (2.0 * kEpsilon),
        (sdf(Vec3{x.x(), x.y(), x.z() + kEpsilon}) -
         sdf(Vec3{x.x(), x.y(), x.z() - kEpsilon})) / (2.0 * kEpsilon),
    };
    normal = gradient.norm() > 1e-12
                 ? gradient.normalized()
                 : Vec3{0.0, 1.0, 0.0};
    closest = x - normal * distance;
    return true;
}

bool Scene::segmentIntersectsSolid(const Vec3& from, const Vec3& to,
                                   Vec3& closest, Vec3& normal) const {
    Vec3 ignoredClosest;
    Vec3 ignoredNormal;
    for (int sample = 1; sample <= 32; ++sample) {
        const double t = static_cast<double>(sample) / 32.0;
        const Vec3 point = from + (to - from) * t;
        if (!insideSolid(point, ignoredClosest, ignoredNormal))
            continue;

        Vec3 outside = point;
        Vec3 inside = point;
        for (int iteration = 0; iteration < 20; ++iteration) {
            const Vec3 midpoint = (outside + inside) * 0.5;
            if (insideSolid(midpoint, ignoredClosest, ignoredNormal))
                inside = midpoint;
            else
                outside = midpoint;
        }
        return insideSolid(inside, closest, normal);
    }
    return false;
}
