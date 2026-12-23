#include "sim/Scene.h"
#include "sim/SceneGeometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using namespace SceneGeometry;
constexpr double kPi = 3.14159265358979323846;
constexpr double kSceneMinX = kMinX;
constexpr double kSceneMaxX = kMaxX;
constexpr double kSceneMinY = kMinY;
constexpr double kSceneMaxY = kMaxY;
constexpr double kSceneMinZ = kMinZ;
constexpr double kSceneMaxZ = kMaxZ;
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

}

double Scene::signedDistance(const Vec3& x) const {
    return SceneGeometry::signedDistance(x.x(), x.y(), x.z());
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
    return SceneGeometry::insideSolid(x.values, closest.values, normal.values);
}

bool Scene::segmentIntersectsSolid(const Vec3& from, const Vec3& to,
                                   Vec3& closest, Vec3& normal) const {
    return SceneGeometry::segmentIntersectsSolid(
        from.values, to.values, closest.values, normal.values);
}
