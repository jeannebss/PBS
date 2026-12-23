#include "sim/Scene.h"
#include "sim/SceneGeometry.h"
#include "sim/backends/eigen/sph/SPHSolver.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

bool finite(const Vec3& value) {
    return std::isfinite(value.x()) && std::isfinite(value.y()) &&
           std::isfinite(value.z());
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y() * b.z() - a.z() * b.y(),
            a.z() * b.x() - a.x() * b.z(),
            a.x() * b.y() - a.y() * b.x()};
}

void checkMesh(const SceneMesh& mesh, const SceneBounds& bounds) {
    require(!mesh.positions.empty(), "scene mesh has no positions");
    require(mesh.positions.size() == mesh.normals.size(),
            "scene position and normal counts differ");
    require(!mesh.indices.empty() && mesh.indices.size() % 3 == 0,
            "scene mesh indices are not triangles");

    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
        const Vec3& position = mesh.positions[i];
        const Vec3& normal = mesh.normals[i];
        require(finite(position) && finite(normal),
                "scene mesh contains a non-finite value");
        require(position.x() >= bounds.minimum.x() &&
                    position.x() <= bounds.maximum.x() &&
                    position.y() >= bounds.minimum.y() &&
                    position.y() <= bounds.maximum.y() &&
                    position.z() >= bounds.minimum.z() &&
                    position.z() <= bounds.maximum.z(),
                "scene mesh vertex is outside its bounds");
        require(std::abs(normal.norm() - 1.0) < 1e-10,
                "scene mesh normal is not unit length");
    }

    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const std::uint32_t ia = mesh.indices[i];
        const std::uint32_t ib = mesh.indices[i + 1];
        const std::uint32_t ic = mesh.indices[i + 2];
        require(ia < mesh.positions.size() && ib < mesh.positions.size() &&
                    ic < mesh.positions.size(),
                "scene mesh index is out of range");

        const Vec3 faceNormal =
            cross(mesh.positions[ib] - mesh.positions[ia],
                  mesh.positions[ic] - mesh.positions[ia]);
        const Vec3 averageNormal =
            mesh.normals[ia] + mesh.normals[ib] + mesh.normals[ic];
        require(faceNormal.norm() > 1e-12,
                "scene mesh contains a degenerate triangle");
        require(faceNormal.dot(averageNormal) > 0.0,
                "scene triangle winding disagrees with its normals");
    }
}

void checkCollisionQueries(const Scene& scene) {
    Vec3 closest;
    Vec3 normal;

    using namespace SceneGeometry;
    require(scene.surfaceY(0.5) == kCliffTopY &&
                scene.surfaceY(2.0) == kBasinFloorY,
            "scene surface heights do not match the terrain profile");
    require(scene.insideSolid({3.5, 0.1, 0.8}, closest, normal),
            "basin floor collision query missed the solid");
    require(std::abs(closest.y() - 0.2) < 1e-3 && normal.y() > 0.99,
            "basin floor collision projection is incorrect");
    require(!scene.insideSolid({3.5, 0.3, 0.8}, closest, normal),
            "basin air was classified as solid");
    require(scene.insideSolid({0.5, kCliffTopY - 0.1, 0.8}, closest, normal),
            "cliff collision query missed the solid");
    require(scene.insideSolid({2.2, 0.65, 0.8}, closest, normal),
            "rock collision query missed the obstacle");
    require(std::abs(closest.y() - 0.9) < 1e-3 && normal.y() > 0.99,
            "rock collision projection is incorrect");
    require(!scene.insideSolid({2.2, 1.0, 0.8}, closest, normal),
            "air above the rock was classified as solid");
    require(scene.segmentIntersectsSolid({3.5, 0.5, 0.8},
                                         {3.5, 0.1, 0.8}, closest, normal),
            "segment collision query missed the basin floor");
    require(std::abs(closest.y() - 0.2) < 1e-3,
            "segment collision did not project to the basin floor");

    require(scene.insideSolid({3.5, 0.1, 0.01}, closest, normal),
            "finite terrain depth lost its interior collision");
    require(std::abs(closest.z()) < 1e-3 && normal.z() < -0.99,
            "finite terrain depth collision projection is incorrect");
    require(!scene.insideSolid({3.5, 0.1, -0.01}, closest, normal) &&
                !scene.insideSolid({3.5, 0.1, 1.61}, closest, normal),
            "terrain collision extended beyond finite scene depth");
    require(!scene.insideSolid({4.01, 0.1, 0.8}, closest, normal) &&
                !scene.insideSolid({3.5, -0.01, 0.8}, closest, normal),
            "terrain collision extended beyond finite scene bounds");
    require(scene.segmentIntersectsSolid({3.5, 0.1, -0.1},
                                         {3.5, 0.1, 0.1}, closest, normal),
            "segment collision missed the finite depth boundary");
    require(std::abs(closest.z()) < 1e-3 && normal.z() < -0.99,
            "finite depth segment projection is incorrect");

    // The rock distance is not exact: a point projected out of the rock can
    // stay just inside it. A segment from there into the air must not hit.
    require(scene.insideSolid({2.55, 0.7, 0.8}, closest, normal),
            "rock collision query missed the obstacle side");
    const Vec3 underSurface = closest;
    require(scene.insideSolid(underSurface, closest, normal),
            "rock projection left the surface; this check needs a new start");
    require(!scene.segmentIntersectsSolid(underSurface,
                                          underSurface + 0.02 * normal,
                                          closest, normal),
            "segment leaving the rock was held at its start");

    // A particle resting on a surface and moving slightly into it slides.
    require(scene.segmentIntersectsSolid({3.0, 0.2, 0.8}, {3.1, 0.199, 0.8},
                                         closest, normal) &&
                std::abs(closest.x() - 3.1) < 1e-3 &&
                std::abs(closest.y() - 0.2) < 1e-3,
            "particle on the basin floor did not slide along it");
    require(scene.segmentIntersectsSolid({0.98, kCliffTopY, 0.8},
                                         {1.02, kCliffTopY - 0.001, 0.8},
                                         closest, normal) &&
                closest.x() > 1.0 && !scene.insideSolid(closest, closest, normal),
            "particle on the cliff top did not slide over the edge");
}

void checkSweptWaterCollision(const Scene& scene) {
    Params params;
    params.dt = 0.01;
    params.gravity = Vec3{};
    params.Cr = 0.0;

    WaterParticles water;
    water.addParticle({0.5, SceneGeometry::kCliffTopY + 0.1, 0.8},
                      {100.0, -60.0, 0.0});
    SPH solver(params, water, scene);
    solver.step();

    Vec3 closest;
    Vec3 normal;
    require(!scene.insideSolid(water.x[0], closest, normal),
            "water particle penetrated the cliff during a timestep");
    require(water.x[0].y() >= SceneGeometry::kCliffTopY - 1e-3,
            "water particle crossed the cliff instead of colliding");
    require(water.v[0].y() > 0.0,
            "water particle velocity was not reflected by the cliff");
}

}  // namespace

int main() {
    try {
        const Scene scene;
        const SceneBounds bounds = scene.bounds();
        using namespace SceneGeometry;
        require(bounds.minimum.x() == kMinX && bounds.minimum.y() == kMinY &&
                    bounds.minimum.z() == kMinZ &&
                    bounds.maximum.x() == kMaxX &&
                    bounds.maximum.y() == kMaxY &&
                    bounds.maximum.z() == kMaxZ,
                "default scene bounds are incorrect");

        const SceneMesh mesh = scene.renderMesh();
        checkMesh(mesh, bounds);
        checkCollisionQueries(scene);
        checkSweptWaterCollision(scene);
        std::cout << "scene_vertices=" << mesh.positions.size() << '\n'
                  << "scene_triangles=" << mesh.indices.size() / 3 << '\n'
                  << "scene_bounds=" << bounds.minimum.x() << ','
                  << bounds.minimum.y() << ',' << bounds.minimum.z() << ':'
                  << bounds.maximum.x() << ',' << bounds.maximum.y() << ','
                  << bounds.maximum.z() << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Scene check failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
