#pragma once

#include "sim/Types.h"

#include <cstdint>
#include <vector>

struct SceneBounds {
    Vec3 minimum;
    Vec3 maximum;
};

struct SceneMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<std::uint32_t> indices;
};

// Host-side facade over the shared scene geometry in sim/SceneGeometry.h,
// which the CUDA backend also compiles for its device-side collisions.
class Scene {
public:
    // Negative inside solid terrain or rock, positive in air.
    double signedDistance(const Vec3& x) const;
    bool insideSolid(const Vec3& x, Vec3& closest, Vec3& normal) const;
    bool segmentIntersectsSolid(const Vec3& from, const Vec3& to,
                                Vec3& closest, Vec3& normal) const;
    double surfaceY(double x) const;
    double cliffEdgeX() const;
    SceneBounds bounds() const;
    SceneMesh renderMesh() const;
};
