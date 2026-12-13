#pragma once

#include "sim/Types.h"

class Scene {
public:
    bool insideSolid(const Vec3& x, Vec3& closest, Vec3& normal) const;
    bool segmentIntersectsSolid(const Vec3& from, const Vec3& to,
                                Vec3& closest, Vec3& normal) const;
    double surfaceY(double x) const;
    double cliffEdgeX() const;
};
