#pragma once
#include <Eigen/Dense>

class Scene {
public:
    bool insideSolid(const Eigen::Vector3d& x, Eigen::Vector3d& closest,
                     Eigen::Vector3d& normal) const;
    bool segmentIntersectsSolid(const Eigen::Vector3d& from,
                                const Eigen::Vector3d& to,
                                Eigen::Vector3d& closest,
                                Eigen::Vector3d& normal) const;
    double surfaceY(double x) const;
    double cliffEdgeX() const;
    double cliffTopY() const;
    double basinFloorY() const;
    Eigen::Vector2d rockCenter() const;
    Eigen::Vector2d rockRadii() const;
};
