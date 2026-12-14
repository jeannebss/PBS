#include "sim/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr double kCliffEdgeX = 1.0;
constexpr double kCliffTopY = 3.0;
constexpr double kCliffCenterX = 0.5;
constexpr double kCliffHalfWidth = 0.5;
constexpr double kBasinFloorY = 0.2;
constexpr double kCliffCenterY = (kCliffTopY + kBasinFloorY) * 0.5;
constexpr double kCliffHalfHeight = (kCliffTopY - kBasinFloorY) * 0.5;
constexpr double kRockCenterX = 2.2;
constexpr double kRockCenterY = 0.55;
constexpr double kRockRadiusX = 0.45;
constexpr double kRockRadiusY = 0.35;
constexpr double kPi = 3.14159265358979323846;
constexpr double kEpsilon = 1e-4;
constexpr double kSceneMinX = 0.0;
constexpr double kSceneMaxX = 4.0;
constexpr double kSceneMinY = 0.0;
constexpr double kSceneMaxY = kCliffTopY;
constexpr double kSceneMinZ = 0.0;
constexpr double kSceneMaxZ = 1.6;
constexpr int kRockSegments = 32;

void appendTriangle(SceneMesh& mesh, const Vec3& a, const Vec3& b,
                    const Vec3& c, const Vec3& normal) {
    const auto first = static_cast<std::uint32_t>(mesh.positions.size());
    mesh.positions.insert(mesh.positions.end(), {a, b, c});
    mesh.normals.insert(mesh.normals.end(), {normal, normal, normal});
    mesh.indices.insert(mesh.indices.end(),
                        {first, first + 1, first + 2});
}

void appendQuad(SceneMesh& mesh, const std::array<Vec3, 4>& positions,
                const std::array<Vec3, 4>& normals) {
    const auto first = static_cast<std::uint32_t>(mesh.positions.size());
    mesh.positions.insert(mesh.positions.end(), positions.begin(),
                          positions.end());
    mesh.normals.insert(mesh.normals.end(), normals.begin(), normals.end());
    mesh.indices.insert(mesh.indices.end(),
                        {first, first + 1, first + 2,
                         first, first + 2, first + 3});
}

void appendQuad(SceneMesh& mesh, const std::array<Vec3, 4>& positions,
                const Vec3& normal) {
    appendQuad(mesh, positions, {normal, normal, normal, normal});
}

void appendRock(SceneMesh& mesh) {
    const double z0 = kSceneMinZ;
    const double z1 = kSceneMaxZ;
    const Vec3 lowerCapNormal{0.0, 0.0, -1.0};
    const Vec3 upperCapNormal{0.0, 0.0, 1.0};
    const Vec3 lowerCenter{kRockCenterX, kRockCenterY, z0};
    const Vec3 upperCenter{kRockCenterX, kRockCenterY, z1};

    for (int segment = 0; segment < kRockSegments; ++segment) {
        const double angle0 = 2.0 * kPi * segment / kRockSegments;
        const double angle1 = 2.0 * kPi * (segment + 1) / kRockSegments;
        const double cos0 = std::cos(angle0);
        const double sin0 = std::sin(angle0);
        const double cos1 = std::cos(angle1);
        const double sin1 = std::sin(angle1);

        const Vec3 lower0{kRockCenterX + kRockRadiusX * cos0,
                          kRockCenterY + kRockRadiusY * sin0, z0};
        const Vec3 lower1{kRockCenterX + kRockRadiusX * cos1,
                          kRockCenterY + kRockRadiusY * sin1, z0};
        const Vec3 upper0{lower0.x(), lower0.y(), z1};
        const Vec3 upper1{lower1.x(), lower1.y(), z1};
        const Vec3 normal0 =
            Vec3{cos0 / kRockRadiusX, sin0 / kRockRadiusY, 0.0}.normalized();
        const Vec3 normal1 =
            Vec3{cos1 / kRockRadiusX, sin1 / kRockRadiusY, 0.0}.normalized();

        appendQuad(mesh, {lower0, lower1, upper1, upper0},
                   {normal0, normal1, normal1, normal0});
        appendTriangle(mesh, lowerCenter, lower1, lower0, lowerCapNormal);
        appendTriangle(mesh, upperCenter, upper0, upper1, upperCapNormal);
    }
}

double basinFloorSdf(const Vec3& p) {
    return p.y() - kBasinFloorY;
}

double cliffSdf(const Vec3& p) {
    const double px = p.x() - kCliffCenterX;
    const double py = p.y() - kCliffCenterY;
    const double qx = std::abs(px) - kCliffHalfWidth;
    const double qy = std::abs(py) - kCliffHalfHeight;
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
    return x < kCliffEdgeX ? kCliffTopY : kBasinFloorY;
}

double Scene::cliffEdgeX() const {
    return kCliffEdgeX;
}

SceneBounds Scene::bounds() const {
    return {{kSceneMinX, kSceneMinY, kSceneMinZ},
            {kSceneMaxX, kSceneMaxY, kSceneMaxZ}};
}

SceneMesh Scene::renderMesh() const {
    SceneMesh mesh;

    appendQuad(mesh,
               {Vec3{kSceneMinX, kCliffTopY, kSceneMinZ},
                Vec3{kSceneMinX, kCliffTopY, kSceneMaxZ},
                Vec3{kCliffEdgeX, kCliffTopY, kSceneMaxZ},
                Vec3{kCliffEdgeX, kCliffTopY, kSceneMinZ}},
               Vec3{0.0, 1.0, 0.0});
    appendQuad(mesh,
               {Vec3{kCliffEdgeX, kBasinFloorY, kSceneMinZ},
                Vec3{kCliffEdgeX, kBasinFloorY, kSceneMaxZ},
                Vec3{kSceneMaxX, kBasinFloorY, kSceneMaxZ},
                Vec3{kSceneMaxX, kBasinFloorY, kSceneMinZ}},
               Vec3{0.0, 1.0, 0.0});
    appendQuad(mesh,
               {Vec3{kCliffEdgeX, kBasinFloorY, kSceneMinZ},
                Vec3{kCliffEdgeX, kCliffTopY, kSceneMinZ},
                Vec3{kCliffEdgeX, kCliffTopY, kSceneMaxZ},
                Vec3{kCliffEdgeX, kBasinFloorY, kSceneMaxZ}},
               Vec3{1.0, 0.0, 0.0});
    appendQuad(mesh,
               {Vec3{kSceneMinX, kSceneMinY, kSceneMinZ},
                Vec3{kSceneMaxX, kSceneMinY, kSceneMinZ},
                Vec3{kSceneMaxX, kSceneMinY, kSceneMaxZ},
                Vec3{kSceneMinX, kSceneMinY, kSceneMaxZ}},
               Vec3{0.0, -1.0, 0.0});
    appendQuad(mesh,
               {Vec3{kSceneMinX, kSceneMinY, kSceneMinZ},
                Vec3{kSceneMinX, kSceneMinY, kSceneMaxZ},
                Vec3{kSceneMinX, kCliffTopY, kSceneMaxZ},
                Vec3{kSceneMinX, kCliffTopY, kSceneMinZ}},
               Vec3{-1.0, 0.0, 0.0});
    appendQuad(mesh,
               {Vec3{kSceneMaxX, kSceneMinY, kSceneMinZ},
                Vec3{kSceneMaxX, kBasinFloorY, kSceneMinZ},
                Vec3{kSceneMaxX, kBasinFloorY, kSceneMaxZ},
                Vec3{kSceneMaxX, kSceneMinY, kSceneMaxZ}},
               Vec3{1.0, 0.0, 0.0});

    appendQuad(mesh,
               {Vec3{kSceneMinX, kSceneMinY, kSceneMinZ},
                Vec3{kSceneMinX, kBasinFloorY, kSceneMinZ},
                Vec3{kSceneMaxX, kBasinFloorY, kSceneMinZ},
                Vec3{kSceneMaxX, kSceneMinY, kSceneMinZ}},
               Vec3{0.0, 0.0, -1.0});
    appendQuad(mesh,
               {Vec3{kSceneMinX, kBasinFloorY, kSceneMinZ},
                Vec3{kSceneMinX, kCliffTopY, kSceneMinZ},
                Vec3{kCliffEdgeX, kCliffTopY, kSceneMinZ},
                Vec3{kCliffEdgeX, kBasinFloorY, kSceneMinZ}},
               Vec3{0.0, 0.0, -1.0});
    appendQuad(mesh,
               {Vec3{kSceneMinX, kSceneMinY, kSceneMaxZ},
                Vec3{kSceneMaxX, kSceneMinY, kSceneMaxZ},
                Vec3{kSceneMaxX, kBasinFloorY, kSceneMaxZ},
                Vec3{kSceneMinX, kBasinFloorY, kSceneMaxZ}},
               Vec3{0.0, 0.0, 1.0});
    appendQuad(mesh,
               {Vec3{kSceneMinX, kBasinFloorY, kSceneMaxZ},
                Vec3{kCliffEdgeX, kBasinFloorY, kSceneMaxZ},
                Vec3{kCliffEdgeX, kCliffTopY, kSceneMaxZ},
                Vec3{kSceneMinX, kCliffTopY, kSceneMaxZ}},
               Vec3{0.0, 0.0, 1.0});
    appendRock(mesh);
    return mesh;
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
