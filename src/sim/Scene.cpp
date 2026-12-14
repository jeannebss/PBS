#include "sim/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr double kCliffEdgeX = 1.0;
constexpr double kCliffTopY = 3.0;
constexpr double kBasinFloorY = 0.2;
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
constexpr std::array<std::array<double, 2>, 6> kTerrainProfile = {{
    {kSceneMinX, kSceneMinY},
    {kSceneMaxX, kSceneMinY},
    {kSceneMaxX, kBasinFloorY},
    {kCliffEdgeX, kBasinFloorY},
    {kCliffEdgeX, kCliffTopY},
    {kSceneMinX, kCliffTopY},
}};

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

double terrainProfileSdf(const Vec3& p) {
    const double px = p.x();
    const double py = p.y();
    double distanceSquared = std::numeric_limits<double>::infinity();
    bool inside = false;

    for (std::size_t i = 0, j = kTerrainProfile.size() - 1;
         i < kTerrainProfile.size(); j = i++) {
        const double ax = kTerrainProfile[j][0];
        const double ay = kTerrainProfile[j][1];
        const double bx = kTerrainProfile[i][0];
        const double by = kTerrainProfile[i][1];
        const double edgeX = bx - ax;
        const double edgeY = by - ay;
        const double lengthSquared = edgeX * edgeX + edgeY * edgeY;
        const double t = std::clamp(
            ((px - ax) * edgeX + (py - ay) * edgeY) / lengthSquared,
            0.0, 1.0);
        const double deltaX = px - (ax + edgeX * t);
        const double deltaY = py - (ay + edgeY * t);
        distanceSquared = std::min(
            distanceSquared, deltaX * deltaX + deltaY * deltaY);

        if ((ay > py) != (by > py) &&
            px < (bx - ax) * (py - ay) / (by - ay) + ax) {
            inside = !inside;
        }
    }

    const double distance = std::sqrt(distanceSquared);
    return inside ? -distance : distance;
}

double extrudedSdf(double profileDistance, double z) {
    const double depthDistance =
        std::max(kSceneMinZ - z, z - kSceneMaxZ);
    const double outsideProfile = std::max(profileDistance, 0.0);
    const double outsideDepth = std::max(depthDistance, 0.0);
    const double outside = std::hypot(outsideProfile, outsideDepth);
    const double inside =
        std::min(std::max(profileDistance, depthDistance), 0.0);
    return outside + inside;
}

double rockProfileSdf(const Vec3& p) {
    const double dx = (p.x() - kRockCenterX) / kRockRadiusX;
    const double dy = (p.y() - kRockCenterY) / kRockRadiusY;
    return (std::sqrt(dx * dx + dy * dy) - 1.0) *
           std::min(kRockRadiusX, kRockRadiusY);
}

double sdf(const Vec3& p) {
    return std::min(extrudedSdf(terrainProfileSdf(p), p.z()),
                    extrudedSdf(rockProfileSdf(p), p.z()));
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
    const double length = (to - from).norm();
    const double startDistance = sdf(from);
    if (startDistance < 0.0)
        return insideSolid(from, closest, normal);
    if (startDistance >= length)
        return false;

    Vec3 ignoredClosest;
    Vec3 ignoredNormal;
    const int samples =
        std::max(32, static_cast<int>(std::ceil(length / 0.05)));
    double previousT = 0.0;
    for (int sample = 1; sample <= samples; ++sample) {
        const double t = static_cast<double>(sample) / samples;
        const Vec3 point = from + (to - from) * t;
        if (!insideSolid(point, ignoredClosest, ignoredNormal)) {
            previousT = t;
            continue;
        }

        double outsideT = previousT;
        double insideT = t;
        for (int iteration = 0; iteration < 20; ++iteration) {
            const double midpointT = (outsideT + insideT) * 0.5;
            const Vec3 midpoint = from + (to - from) * midpointT;
            if (insideSolid(midpoint, ignoredClosest, ignoredNormal))
                insideT = midpointT;
            else
                outsideT = midpointT;
        }
        const Vec3 inside = from + (to - from) * insideT;
        return insideSolid(inside, closest, normal);
    }
    return false;
}
