#include "sim/backends/cuda/CudaBackend.h"
#include "sim/backends/eigen/CpuBackend.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void validateView(const SimulationView& view) {
    require(view.waterCount > 0, "water simulation produced no particles");
    require(view.waterPositions.memorySpace == MemorySpace::Host,
            "CUDA view is not host-staged");
    require(view.waterVelocities.memorySpace == MemorySpace::Host,
            "CUDA velocity view is not host-staged");
    require(view.waterPositions.length == view.waterCount * 3,
            "water position view length does not match particle count");
    require(view.waterVelocities.length == view.waterCount * 3,
            "water velocity view length does not match particle count");
    require(view.sprayPositions.memorySpace == MemorySpace::Host,
            "CUDA spray view is not host-staged");
    require(view.sprayPositions.length == view.sprayCount * 3,
            "spray position view length does not match particle count");
    require(view.cloudDensity.memorySpace == MemorySpace::Host,
            "CUDA cloud density view is not host-staged");
    require(view.cloudDensity.length ==
                static_cast<std::size_t>(view.cloudNx) * view.cloudNy *
                    view.cloudNz,
            "cloud density view length does not match grid dimensions");
    require(view.cloudVelocity.memorySpace == MemorySpace::Host,
            "CUDA cloud velocity view is not host-staged");
    require(view.cloudVelocity.length == view.cloudDensity.length * 3,
            "cloud velocity view length does not match grid dimensions");

    for (std::size_t i = 0; i < view.waterPositions.length; ++i)
        require(std::isfinite(view.waterPositions.data[i]),
                "non-finite water position");

    for (std::size_t i = 0; i < view.sprayPositions.length; ++i)
        require(std::isfinite(view.sprayPositions.data[i]),
                "non-finite spray position");

    for (std::size_t i = 0; i < view.cloudDensity.length; ++i)
        require(std::isfinite(view.cloudDensity.data[i]),
                "non-finite cloud density");

    for (std::size_t i = 0; i < view.cloudVelocity.length; ++i)
        require(std::isfinite(view.cloudVelocity.data[i]),
                "non-finite cloud velocity");

    for (std::size_t i = 0; i < view.waterVelocities.length; i += 3) {
        const double vx = view.waterVelocities.data[i];
        const double vy = view.waterVelocities.data[i + 1];
        const double vz = view.waterVelocities.data[i + 2];
        const double speed = std::sqrt(vx * vx + vy * vy + vz * vz);
        require(std::isfinite(speed), "non-finite water velocity");
        require(speed < 1000.0, "water speed exceeded safety limit");
    }
}

void verifyDeviceRenderView(CudaBackend& backend,
                            const SimulationView& hostView) {
    const SimulationView deviceView =
        backend.view(MemorySpace::ComputeDevice);
    require(deviceView.waterPositions.memorySpace ==
                MemorySpace::ComputeDevice &&
                deviceView.waterVelocities.memorySpace ==
                    MemorySpace::ComputeDevice &&
                deviceView.sprayPositions.memorySpace ==
                    MemorySpace::ComputeDevice &&
                deviceView.cloudVelocity.memorySpace ==
                    MemorySpace::ComputeDevice &&
                deviceView.cloudDensity.memorySpace == MemorySpace::Host,
            "CUDA render view did not expose device-resident particle data");
    require(deviceView.waterPositions.length ==
                hostView.waterPositions.length &&
                deviceView.waterVelocities.length ==
                    hostView.waterVelocities.length &&
                deviceView.sprayPositions.length ==
                    hostView.sprayPositions.length &&
                deviceView.cloudVelocity.length ==
                    hostView.cloudVelocity.length,
            "CUDA device render view lengths differ from host view");

    const auto copyAndCompare = [](const FloatArrayView& device,
                                   const FloatArrayView& host,
                                   const char* field) {
        std::vector<float> staged(device.length);
        if (device.length != 0) {
            const cudaError_t status = cudaMemcpy(
                staged.data(), device.data, device.length * sizeof(float),
                cudaMemcpyDeviceToHost);
            if (status != cudaSuccess)
                throw std::runtime_error(
                    std::string("Could not stage CUDA ") + field +
                    " render view: " + cudaGetErrorString(status));
        }
        for (std::size_t i = 0; i < device.length; ++i)
            require(staged[i] == host.data[i],
                    "CUDA device render view differs from host staging");
    };
    copyAndCompare(deviceView.waterPositions, hostView.waterPositions,
                   "water positions");
    copyAndCompare(deviceView.waterVelocities, hostView.waterVelocities,
                   "water velocities");
    copyAndCompare(deviceView.sprayPositions, hostView.sprayPositions,
                   "spray positions");
    copyAndCompare(deviceView.cloudVelocity, hostView.cloudVelocity,
                   "cloud velocity");
}

void compareCloudFields(const SimulationView& reference,
                        const SimulationView& candidate,
                        const char* scenario) {
    require(reference.cloudDensity.length == candidate.cloudDensity.length,
            "CPU and CUDA cloud density view lengths differ");
    require(reference.cloudVelocity.length == candidate.cloudVelocity.length,
            "CPU and CUDA cloud velocity view lengths differ");
    double referenceDensityTotal = 0.0;
    double candidateDensityTotal = 0.0;
    double referenceMaxCellDensity = 0.0;
    double maximumCellDensityError = 0.0;
    for (std::size_t i = 0; i < reference.cloudDensity.length; ++i) {
        const double referenceDensity = reference.cloudDensity.data[i];
        const double candidateDensity = candidate.cloudDensity.data[i];
        referenceDensityTotal += referenceDensity;
        candidateDensityTotal += candidateDensity;
        referenceMaxCellDensity =
            std::max(referenceMaxCellDensity, std::abs(referenceDensity));
        maximumCellDensityError = std::max(
            maximumCellDensityError,
            std::abs(referenceDensity - candidateDensity));
    }
    double referenceMaxVelocity = 0.0;
    double maximumVelocityError = 0.0;
    for (std::size_t i = 0; i < reference.cloudVelocity.length; ++i) {
        const double referenceVelocity = reference.cloudVelocity.data[i];
        referenceMaxVelocity =
            std::max(referenceMaxVelocity, std::abs(referenceVelocity));
        maximumVelocityError = std::max(
            maximumVelocityError,
            std::abs(referenceVelocity - candidate.cloudVelocity.data[i]));
    }
    const double densityError =
        std::abs(referenceDensityTotal - candidateDensityTotal);
    const double densityTolerance =
        std::max(1.0, std::abs(referenceDensityTotal)) * 0.05;
    const double cellDensityTolerance =
        std::max(1.0, referenceMaxCellDensity) * 0.05;
    const double cloudVelocityTolerance =
        std::max(1.0e-3, referenceMaxVelocity) * 0.1;
    require(densityError <= densityTolerance,
            "CPU/CUDA cloud density total exceeded 5% tolerance");
    require(maximumCellDensityError <= cellDensityTolerance,
            "CPU/CUDA per-cell cloud density exceeded 5% tolerance");
    require(maximumVelocityError <= cloudVelocityTolerance,
            "CPU/CUDA cloud velocity exceeded 10% tolerance");
    std::cout << "scenario=" << scenario << '\n'
              << "cpu_density_total=" << referenceDensityTotal << '\n'
              << "cuda_density_total=" << candidateDensityTotal << '\n'
              << "density_error=" << densityError << '\n'
              << "density_tolerance=" << densityTolerance << '\n'
              << "max_cell_density_error=" << maximumCellDensityError << '\n'
              << "cell_density_tolerance=" << cellDensityTolerance << '\n'
              << "max_cloud_velocity_error=" << maximumVelocityError << '\n'
              << "cloud_velocity_tolerance=" << cloudVelocityTolerance << '\n';
}

// Compares the CUDA device scene query with the shared CPU scene on a dense
// point sweep and on deterministic pseudo-random swept segments, covering the
// terrain, the rock and the finite scene bounds.
void compareSceneCollisions(const Scene& scene) {
    constexpr double kDistanceTolerance = 1.0e-4;
    constexpr double kClearance = 1.0e-3;
    constexpr double kClosestTolerance = 2.0e-3;
    constexpr double kNormalAlignment = 0.99;
    const Vec3 lower{-0.2, -0.2, -0.2};
    const Vec3 upper{4.2, 3.3, 1.8};

    std::vector<SceneCollisionQuery> queries;
    // Point sweep, offset so samples do not sit exactly on scene planes.
    constexpr double kSweepStep = 0.04;
    for (double z = lower.z() + 0.0123; z <= upper.z(); z += kSweepStep)
        for (double y = lower.y() + 0.0071; y <= upper.y(); y += kSweepStep)
            for (double x = lower.x() + 0.0097; x <= upper.x(); x += kSweepStep)
                queries.push_back({Vec3{x, y, z}, Vec3{x, y, z}});
    const std::size_t pointCount = queries.size();

    // Swept segments up to 0.5 long, from a fixed-seed generator.
    std::uint64_t state = 0x9e3779b97f4a7c15ull;
    const auto uniform = [&state](double minimum, double maximum) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const double unit =
            static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
        return minimum + (maximum - minimum) * unit;
    };
    constexpr std::size_t kSegmentCount = 200000;
    for (std::size_t i = 0; i < kSegmentCount; ++i) {
        const Vec3 from{uniform(lower.x(), upper.x()),
                        uniform(lower.y(), upper.y()),
                        uniform(lower.z(), upper.z())};
        const Vec3 offset{uniform(-0.5, 0.5), uniform(-0.5, 0.5),
                          uniform(-0.5, 0.5)};
        queries.push_back({from, from + offset});
    }

    const std::vector<SceneCollisionResult> device =
        queryDeviceSceneCollisions(queries);
    require(device.size() == queries.size(),
            "CUDA scene query returned the wrong number of results");

    const auto minimumClearance = [&scene](const SceneCollisionQuery& query) {
        constexpr int kSamples = 256;
        double clearance = std::numeric_limits<double>::infinity();
        for (int sample = 0; sample <= kSamples; ++sample) {
            const double t = static_cast<double>(sample) / kSamples;
            clearance = std::min(
                clearance,
                std::abs(scene.signedDistance(
                    query.from + (query.to - query.from) * t)));
        }
        return clearance;
    };

    double maximumDistanceError = 0.0;
    double maximumClosestError = 0.0;
    double minimumNormalAlignment = 1.0;
    std::size_t hits = 0;
    std::size_t grazingSkipped = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const SceneCollisionQuery& query = queries[i];
        const SceneCollisionResult& gpu = device[i];
        const double cpuDistance = scene.signedDistance(query.to);
        maximumDistanceError = std::max(
            maximumDistanceError, std::abs(cpuDistance - gpu.signedDistance));

        Vec3 closest;
        Vec3 normal;
        const bool cpuHit =
            scene.segmentIntersectsSolid(query.from, query.to, closest,
                                         normal) ||
            scene.insideSolid(query.to, closest, normal);
        // Grazing contacts within float resolution of a surface may resolve
        // either way; everything with clear separation must agree exactly.
        const bool grazing = i < pointCount
                                 ? std::abs(cpuDistance) < kClearance
                                 : minimumClearance(query) < kClearance;
        if (cpuHit != gpu.hit) {
            require(grazing,
                    "CPU/CUDA scene collision disagree away from a surface");
            ++grazingSkipped;
            continue;
        }
        if (!cpuHit || grazing)
            continue;
        ++hits;
        maximumClosestError =
            std::max(maximumClosestError, (closest - gpu.closest).norm());
        minimumNormalAlignment =
            std::min(minimumNormalAlignment, normal.dot(gpu.normal));
    }
    require(maximumDistanceError <= kDistanceTolerance,
            "CPU/CUDA scene signed distance exceeded tolerance");
    require(hits > 0, "scene collision comparison produced no contacts");
    std::cout << "scenario=scene-collision\n"
              << "points=" << pointCount << '\n'
              << "segments=" << kSegmentCount << '\n'
              << "contacts=" << hits << '\n'
              << "grazing_disagreements=" << grazingSkipped << '\n'
              << "max_signed_distance_error=" << maximumDistanceError << '\n'
              << "max_closest_error=" << maximumClosestError << '\n'
              << "min_normal_alignment=" << minimumNormalAlignment << '\n';
    require(maximumClosestError <= kClosestTolerance,
            "CPU/CUDA scene collision projection exceeded tolerance");
    require(minimumNormalAlignment >= kNormalAlignment,
            "CPU/CUDA scene collision normals disagree");
}

} // namespace

int main() {
    try {
        const Scene scene;
        compareSceneCollisions(scene);
        constexpr double positionTolerance = 5.0e-3;
        constexpr double velocityTolerance = 5.0e-2;
        auto compare = [&](const Params& params, int steps, const char* name) {
            CpuBackend cpu;
            CudaBackend cuda;
            require(cpu.available(), "CPU backend unavailable");
            require(cuda.available(),
                    "CUDA backend unavailable; run on a CUDA-capable host");
            cpu.reset(params, scene);
            cuda.reset(params, scene);

            for (int step = 0; step < steps; ++step) {
                cpu.step(params, scene);
                cuda.step(params, scene);
            }

            const SimulationView cpuView = cpu.view();
            const SimulationView cudaView = cuda.view();
            validateView(cudaView);
            verifyDeviceRenderView(cuda, cudaView);
            require(cpuView.waterCount == cudaView.waterCount,
                    "CPU and CUDA water particle counts differ");

            double maximumPositionError = 0.0;
            double maximumVelocityError = 0.0;
            for (std::size_t i = 0; i < cpuView.waterPositions.length; ++i) {
                maximumPositionError = std::max(
                    maximumPositionError,
                    std::abs(static_cast<double>(cpuView.waterPositions.data[i]) -
                             cudaView.waterPositions.data[i]));
            }
            for (std::size_t i = 0; i < cpuView.waterVelocities.length; ++i) {
                maximumVelocityError = std::max(
                    maximumVelocityError,
                    std::abs(static_cast<double>(cpuView.waterVelocities.data[i]) -
                             cudaView.waterVelocities.data[i]));
            }

            require(maximumPositionError <= positionTolerance,
                    "CPU/CUDA water position comparison exceeded tolerance");
            require(maximumVelocityError <= velocityTolerance,
                    "CPU/CUDA water velocity comparison exceeded tolerance");

            std::cout << "scenario=" << name << '\n'
                      << "steps=" << steps << '\n'
                      << "water_count=" << cudaView.waterCount << '\n'
                      << "max_position_error=" << maximumPositionError << '\n'
                      << "max_velocity_error=" << maximumVelocityError << '\n';
            return cudaView.waterCount;
        };

        Params small;
        small.dt = 0.001;
        small.spacing = 0.1;
        small.flowParticleNumber = 2;
        small.flowWidthNumber = 2;
        small.flowPrefillLength = 0.3;
        small.maxParticles = 128;
        small.maxSpray = 0;
        small.nx = 4;
        small.ny = 4;
        small.nz = 2;
        small.gridH = 1.0;
        compare(small, 10, "small-water");

        Params fastInlet = small;
        fastInlet.flowVelocity = Vec3{100.0, 0.0, 0.0};
        compare(fastInlet, 3, "adaptive-timestep");

        Params capacity = small;
        capacity.flowPrefillLength = 1.5;
        capacity.flowColumnGap = 0.05;
        capacity.maxParticles = 48;
        const std::size_t capacityCount = compare(capacity, 1, "capacity-compaction");
        require(capacityCount == capacity.maxParticles,
                "water capacity compaction did not reach configured capacity");

        auto compareSpray = [&](const Params& params, const char* name) {
            CpuBackend cpu;
            CudaBackend cuda;
            cpu.reset(params, scene);
            cuda.reset(params, scene);
            cpu.step(params, scene);
            cuda.step(params, scene);
            const SimulationView cpuView = cpu.view();
            const SimulationView cudaView = cuda.view();
            validateView(cudaView);
            require(cudaView.sprayCount > 0,
                    "isolated water produced no CUDA spray particles");
            require(cpuView.sprayCount == cudaView.sprayCount,
                    "CPU and CUDA spray particle counts differ");
            require(cpuView.sprayPositions.length ==
                        cudaView.sprayPositions.length,
                    "CPU and CUDA spray view lengths differ");
            require(cpuView.cloudDensity.length == cudaView.cloudDensity.length,
                    "CPU and CUDA cloud grid dimensions differ");
            require(cpuView.cloudVelocity.length == cudaView.cloudVelocity.length,
                    "CPU and CUDA cloud velocity view lengths differ");

            double maximumSprayPositionError = 0.0;
            for (std::size_t i = 0; i < cpuView.sprayPositions.length; ++i) {
                maximumSprayPositionError = std::max(
                    maximumSprayPositionError,
                    std::abs(static_cast<double>(
                                 cpuView.sprayPositions.data[i]) -
                             cudaView.sprayPositions.data[i]));
            }
            require(maximumSprayPositionError <= positionTolerance,
                    "CPU/CUDA spray position comparison exceeded tolerance");

            compareCloudFields(cpuView, cudaView, name);
            std::cout << "spray_count=" << cudaView.sprayCount << '\n'
                      << "max_spray_position_error="
                      << maximumSprayPositionError << '\n';
            return cudaView.sprayCount;
        };

        Params spray = small;
        spray.flowPrefillLength = 1.5;
        spray.maxParticles = 128;
        spray.alphaIso = 10.0;
        spray.maxSpray = 2048;
        spray.gridH = 0.1;
        spray.nx = 40;
        spray.ny = 40;
        spray.nz = 16;
        compareSpray(spray, "spray-splat");

        CpuBackend cpuSprayCoupling;
        CudaBackend cudaSprayCoupling;
        cpuSprayCoupling.reset(spray, scene);
        cudaSprayCoupling.reset(spray, scene);
        constexpr int sprayCouplingSteps = 50;
        for (int step = 0; step < sprayCouplingSteps; ++step) {
            cpuSprayCoupling.step(spray, scene);
            cudaSprayCoupling.step(spray, scene);
        }
        const SimulationView cpuCouplingView = cpuSprayCoupling.view();
        const SimulationView cudaCouplingView = cudaSprayCoupling.view();
        validateView(cudaCouplingView);
        require(cpuCouplingView.sprayCount == cudaCouplingView.sprayCount,
                "CPU and CUDA spray counts differ during source feedback");
        compareCloudFields(cpuCouplingView, cudaCouplingView,
                           "spray-cloud-evolution-50");
        double sourceFeedbackPositionError = 0.0;
        for (std::size_t i = 0; i < cpuCouplingView.sprayPositions.length; ++i) {
            sourceFeedbackPositionError = std::max(
                sourceFeedbackPositionError,
                std::abs(static_cast<double>(
                             cpuCouplingView.sprayPositions.data[i]) -
                         cudaCouplingView.sprayPositions.data[i]));
        }
        require(sourceFeedbackPositionError <= positionTolerance,
                "CPU/CUDA multi-step spray source feedback exceeded tolerance");
        std::cout << "scenario=spray-source-feedback\n"
                  << "steps=" << sprayCouplingSteps << '\n'
                  << "spray_count=" << cudaCouplingView.sprayCount << '\n'
                  << "max_spray_position_error="
                  << sourceFeedbackPositionError << '\n';

        Params cappedSpray = spray;
        cappedSpray.maxSpray = 3;
        const std::size_t cappedCount = compareSpray(cappedSpray, "spray-cap");
        require(cappedCount == cappedSpray.maxSpray,
                "CUDA spray capacity was not enforced");

        Params collidingSpray = spray;
        collidingSpray.gravity = Vec3{0.0, -100000.0, 0.0};
        CpuBackend cpuCollision;
        CudaBackend cudaCollision;
        cpuCollision.reset(collidingSpray, scene);
        cudaCollision.reset(collidingSpray, scene);
        cpuCollision.step(collidingSpray, scene);
        cudaCollision.step(collidingSpray, scene);
        const SimulationView cpuCollisionView = cpuCollision.view();
        const SimulationView cudaCollisionView = cudaCollision.view();
        validateView(cudaCollisionView);
        require(cpuCollisionView.sprayCount == cudaCollisionView.sprayCount,
                "CPU and CUDA spray counts differ after scene collision");
        require(cudaCollisionView.sprayCount > 0,
                "spray collision scenario produced no particles");
        std::size_t floorCollisionCount = 0;
        for (std::size_t i = 0; i < cudaCollisionView.sprayCount; ++i) {
            const std::size_t yOffset = i * 3 + 1;
            if (cudaCollisionView.sprayPositions.data[i * 3] >
                scene.cliffEdgeX()) {
                require(cudaCollisionView.sprayPositions.data[yOffset] >= 0.199,
                        "CUDA spray particle penetrated the basin floor");
                if (cudaCollisionView.sprayPositions.data[yOffset] <= 0.201)
                    ++floorCollisionCount;
            }
        }
        require(floorCollisionCount > 0,
                "CUDA spray collision scenario did not reach the basin floor");

        Params expiringSpray = spray;
        expiringSpray.sprayLifetime = 0.01;
        CpuBackend cpuExpiry;
        CudaBackend cudaExpiry;
        cpuExpiry.reset(expiringSpray, scene);
        cudaExpiry.reset(expiringSpray, scene);
        const auto stepExpiry = [&](const Params& params) {
            cpuExpiry.step(params, scene);
            cudaExpiry.step(params, scene);
        };
        stepExpiry(expiringSpray);
        const std::size_t initialSprayCount = cudaExpiry.view().sprayCount;
        // Every particle is isolated (alphaIso = 10) and each droplet spawns
        // spray once, so a second step adds none.
        stepExpiry(expiringSpray);
        require(cpuExpiry.view().sprayCount == initialSprayCount &&
                    cudaExpiry.view().sprayCount == initialSprayCount,
                "isolated water spawned spray more than once");
        // With alphaIso = 0 every particle rejoins the water. Isolated again,
        // they spawn a second cohort while the first, four steps old, expires.
        Params rejoined = expiringSpray;
        rejoined.alphaIso = 0.0;
        stepExpiry(rejoined);
        expiringSpray.sprayLifetime = 0.0035;
        stepExpiry(expiringSpray);
        const SimulationView cpuExpiryView = cpuExpiry.view();
        const SimulationView cudaExpiryView = cudaExpiry.view();
        validateView(cudaExpiryView);
        require(initialSprayCount > 0,
                "spray expiry scenario did not create an initial cohort");
        require(cpuExpiryView.sprayCount == cudaExpiryView.sprayCount &&
                    cudaExpiryView.sprayCount == initialSprayCount,
                "expired spray compaction did not preserve the current cohort");
        require(cpuExpiryView.sprayPositions.length ==
                    cudaExpiryView.sprayPositions.length,
                "CPU and CUDA spray lengths differ after expiry compaction");
        double expiredCohortPositionError = 0.0;
        for (std::size_t i = 0; i < cpuExpiryView.sprayPositions.length; ++i) {
            expiredCohortPositionError = std::max(
                expiredCohortPositionError,
                std::abs(static_cast<double>(
                             cpuExpiryView.sprayPositions.data[i]) -
                         cudaExpiryView.sprayPositions.data[i]));
        }
        require(expiredCohortPositionError <= positionTolerance,
                "CPU/CUDA spray source-velocity coupling exceeded tolerance");
        std::cout << "scenario=spray-expiry\n"
                  << "spray_count=" << cudaExpiryView.sprayCount << '\n'
                  << "max_spray_position_error="
                  << expiredCohortPositionError << '\n';

        Params invalidSpray = spray;
        invalidSpray.sprayLifetime = -1.0;
        CudaBackend invalidBackend;
        bool rejectedInvalidLifetime = false;
        try {
            invalidBackend.reset(invalidSpray, scene);
        } catch (const std::invalid_argument&) {
            rejectedInvalidLifetime = true;
        }
        require(rejectedInvalidLifetime,
                "CUDA backend accepted a negative spray lifetime");
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "CUDA water check failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
