#include "sim/backends/cuda/CudaBackend.h"
#include "sim/Scene.h"
#include "sim/SceneGeometry.h"

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kBlockSize = 128;
constexpr float kPi = 3.14159265358979323846f;
constexpr double kPiDouble = 3.14159265358979323846;

struct Particle {
    float x, y, z;
    float vx, vy, vz;
    float ax, ay, az;
    float density, pressure;
    int type;
    int sprayed;  // see markSprayCandidates
};

struct SprayParticle {
    float x, y, z;
    float vx, vy, vz;
    float age;
};

struct CloudCell {
    int sprayCount;
    double sprayVelocityX, sprayVelocityY, sprayVelocityZ;
};

struct DeviceParams {
    float dt, smoothingLength, mass;
    float rho0, gasK, viscosity;
    float rhoSurface, rhoIsolated;
    float drag, airDensity, wallDamping, cflFactor;
    float sprayLifetime, cliffEdgeX;
    float gravityX, gravityY, gravityZ;
    float boxMinX, boxMinY, boxMinZ;
    float boxMaxX, boxMaxY, boxMaxZ;
    float spacing, flowX, flowY, flowZ;
    float flowVelocityX, flowVelocityY, flowVelocityZ;
    float inletLength, flowColumnGap, prefillLength;
    int dim, flowParticleNumber, flowWidthNumber, maxParticles;
    int cellsX, cellsY, cellsZ;
    int cloudNx, cloudNy, cloudNz, maxSpray;
    double cloudDt, cloudGridSpacing, cloudRhoAir, cloudBeta;
    double cloudBuoyancy, cloudDamping, cloudLifetime;
};

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

void checkLaunch(const char* operation) {
    checkCuda(cudaGetLastError(), operation);
}

__device__ float3 add3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float3 mul3(float3 a, float scalar) {
    return make_float3(a.x * scalar, a.y * scalar, a.z * scalar);
}

__device__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float length3(float3 a) {
    return sqrtf(dot3(a, a));
}

__device__ float3 positionOf(const Particle& p) {
    return make_float3(p.x, p.y, p.z);
}

__device__ float3 velocityOf(const Particle& p) {
    return make_float3(p.vx, p.vy, p.vz);
}

// Scene collision: thin float3 wrappers over the shared scene geometry in
// sim/SceneGeometry.h, the same functions the CPU scene uses.
__device__ float sceneSdf(float3 p, const DeviceParams&) {
    return SceneGeometry::signedDistance(p.x, p.y, p.z);
}

__device__ bool insideSolid(float3 p, const DeviceParams&,
                            float3& closest, float3& normal) {
    const float point[3] = {p.x, p.y, p.z};
    float closestValues[3];
    float normalValues[3];
    if (!SceneGeometry::insideSolid(point, closestValues, normalValues))
        return false;
    closest = make_float3(closestValues[0], closestValues[1], closestValues[2]);
    normal = make_float3(normalValues[0], normalValues[1], normalValues[2]);
    return true;
}

__device__ bool segmentIntersectsSolid(float3 from, float3 to,
                                       const DeviceParams&,
                                       float3& closest, float3& normal) {
    const float start[3] = {from.x, from.y, from.z};
    const float end[3] = {to.x, to.y, to.z};
    float closestValues[3];
    float normalValues[3];
    if (!SceneGeometry::segmentIntersectsSolid(start, end, closestValues,
                                               normalValues))
        return false;
    closest = make_float3(closestValues[0], closestValues[1], closestValues[2]);
    normal = make_float3(normalValues[0], normalValues[1], normalValues[2]);
    return true;
}

__device__ int linearCell(int x, int y, int z, const DeviceParams& params) {
    return x + params.cellsX * (y + params.cellsY * z);
}

__device__ int cellIndex(float3 position, const DeviceParams& params) {
    const float inverseCellSize = 1.0f / params.smoothingLength;
    int x = static_cast<int>(floorf((position.x - params.boxMinX) * inverseCellSize));
    int y = static_cast<int>(floorf((position.y - params.boxMinY) * inverseCellSize));
    int z = static_cast<int>(floorf((position.z - params.boxMinZ) * inverseCellSize));
    x = max(0, min(x, params.cellsX - 1));
    y = max(0, min(y, params.cellsY - 1));
    z = params.dim == 2 ? 0 : max(0, min(z, params.cellsZ - 1));
    return linearCell(x, y, z, params);
}

__global__ void clearCellHeads(int* heads, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        heads[i] = -1;
}

__global__ void buildSpatialHash(const Particle* particles, int count,
                                 int* heads, int* next,
                                 DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int cell = cellIndex(positionOf(particles[i]), params);
    next[i] = atomicExch(&heads[cell], i);
}

__device__ float densityKernel(float3 rij, float h, int dim) {
    const float r2 = dot3(rij, rij);
    if (r2 >= h * h)
        return 0.0f;
    const float pi = kPi;
    const float coefficient = dim == 2
        ? 4.0f / (pi * powf(h, 8.0f))
        : 315.0f / (64.0f * pi * powf(h, 9.0f));
    const float q = h * h - r2;
    return coefficient * q * q * q;
}

__global__ void computeDensityPressure(Particle* particles, int count,
                                       const int* heads, const int* next,
                                       DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const float3 position = positionOf(particles[i]);
    int baseX = static_cast<int>(floorf((position.x - params.boxMinX) /
                                        params.smoothingLength));
    int baseY = static_cast<int>(floorf((position.y - params.boxMinY) /
                                        params.smoothingLength));
    int baseZ = static_cast<int>(floorf((position.z - params.boxMinZ) /
                                        params.smoothingLength));
    baseX = max(0, min(baseX, params.cellsX - 1));
    baseY = max(0, min(baseY, params.cellsY - 1));
    baseZ = params.dim == 2 ? 0 : max(0, min(baseZ, params.cellsZ - 1));

    float density = 0.0f;
    const int dzLimit = params.dim == 2 ? 0 : 1;
    for (int dz = -dzLimit; dz <= dzLimit; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int cx = baseX + dx;
                const int cy = baseY + dy;
                const int cz = baseZ + dz;
                if (cx < 0 || cx >= params.cellsX ||
                    cy < 0 || cy >= params.cellsY ||
                    cz < 0 || cz >= params.cellsZ)
                    continue;
                int j = heads[linearCell(cx, cy, cz, params)];
                while (j >= 0) {
                    density += params.mass *
                        densityKernel(sub3(position, positionOf(particles[j])),
                                      params.smoothingLength, params.dim);
                    j = next[j];
                }
            }

    particles[i].density = density;
    particles[i].pressure = density >= params.rho0
        ? params.gasK * (density - params.rho0)
        : 0.0f;
    particles[i].type = density < params.rhoIsolated ? 2
        : density < params.rhoSurface ? 1 : 0;
}

__device__ float pressureGradientKernel(float3 rij, float h, int dim) {
    const float distance = length3(rij);
    if (distance < 1.0e-9f || distance >= h)
        return 0.0f;
    const float coefficient = dim == 2
        ? -30.0f / (kPi * powf(h, 5.0f))
        : -45.0f / (kPi * powf(h, 6.0f));
    const float q = h - distance;
    return coefficient * q * q / distance;
}

__device__ float viscosityKernel(float3 rij, float h, int dim) {
    const float distance = length3(rij);
    if (distance >= h)
        return 0.0f;
    const float coefficient = dim == 2
        ? 40.0f / (kPi * powf(h, 5.0f))
        : 45.0f / (kPi * powf(h, 6.0f));
    return coefficient * (h - distance);
}

__global__ void computeAcceleration(Particle* particles, int count,
                                    const int* heads, const int* next,
                                    DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const Particle particle = particles[i];
    const float3 position = positionOf(particle);
    const float3 velocity = velocityOf(particle);
    int baseX = static_cast<int>(floorf((position.x - params.boxMinX) /
                                        params.smoothingLength));
    int baseY = static_cast<int>(floorf((position.y - params.boxMinY) /
                                        params.smoothingLength));
    int baseZ = static_cast<int>(floorf((position.z - params.boxMinZ) /
                                        params.smoothingLength));
    baseX = max(0, min(baseX, params.cellsX - 1));
    baseY = max(0, min(baseY, params.cellsY - 1));
    baseZ = params.dim == 2 ? 0 : max(0, min(baseZ, params.cellsZ - 1));

    float3 pressureGradient = make_float3(0.0f, 0.0f, 0.0f);
    float3 velocityLaplacian = make_float3(0.0f, 0.0f, 0.0f);
    const int dzLimit = params.dim == 2 ? 0 : 1;
    for (int dz = -dzLimit; dz <= dzLimit; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int cx = baseX + dx;
                const int cy = baseY + dy;
                const int cz = baseZ + dz;
                if (cx < 0 || cx >= params.cellsX ||
                    cy < 0 || cy >= params.cellsY ||
                    cz < 0 || cz >= params.cellsZ)
                    continue;
                int j = heads[linearCell(cx, cy, cz, params)];
                while (j >= 0) {
                    const Particle neighbor = particles[j];
                    const float3 rij = sub3(position, positionOf(neighbor));
                    const float gradientWeight = pressureGradientKernel(
                        rij, params.smoothingLength, params.dim);
                    const float pressureFactor = params.mass *
                        (particle.pressure + neighbor.pressure) /
                        (2.0f * fmaxf(neighbor.density, 1.0e-12f));
                    pressureGradient = add3(
                        pressureGradient,
                        mul3(rij, pressureFactor * gradientWeight));

                    const float viscosityWeight = viscosityKernel(
                        rij, params.smoothingLength, params.dim);
                    const float viscosityFactor = params.mass /
                        fmaxf(neighbor.density, 1.0e-12f) *
                        viscosityWeight;
                    velocityLaplacian = add3(
                        velocityLaplacian,
                        mul3(sub3(velocityOf(neighbor), velocity),
                             viscosityFactor));
                    j = next[j];
                }
            }

    const float diameter = params.spacing;
    const float volume = kPi * diameter * diameter * diameter / 6.0f;
    const float radius = diameter * 0.5f;
    const float dragFactor = -0.5f * kPi * radius * radius *
        params.airDensity * params.drag * length3(velocity) /
        (params.rho0 * volume);
    const float3 airForce = mul3(velocity, dragFactor);
    float3 force = make_float3(params.gravityX, params.gravityY,
                               params.gravityZ);
    force = add3(force, mul3(airForce, 1.0f));

    const float inverseDensity = 1.0f /
        fmaxf(particle.density, 1.0e-12f);
    const float3 acceleration = add3(
        add3(mul3(pressureGradient, -inverseDensity),
             mul3(velocityLaplacian, params.viscosity)),
        force);
    particles[i].ax = acceleration.x;
    particles[i].ay = acceleration.y;
    particles[i].az = acceleration.z;
}

__global__ void injectParticles(Particle* particles, int start, int count,
                                int capacity,
                                DeviceParams params) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count || start + index >= capacity)
        return;
    const int layers = params.dim == 2 ? 1 : params.flowWidthNumber;
    const int perColumn = layers * params.flowParticleNumber;
    const int inColumn = perColumn > 0 ? index % perColumn : 0;
    const int layer = inColumn / params.flowParticleNumber;
    const int row = inColumn % params.flowParticleNumber;
    Particle p{};
    p.x = params.flowX;
    p.y = params.flowY + row * params.spacing;
    p.z = params.flowZ + layer * params.spacing;
    p.vx = params.flowVelocityX;
    p.vy = params.flowVelocityY;
    p.vz = params.flowVelocityZ;
    particles[start + index] = p;
}

__global__ void holdInlet(Particle* particles, int count, DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float yMin = params.flowY - 0.5f * params.spacing;
    const float yMax = params.flowY +
        (params.flowParticleNumber - 0.5f) * params.spacing;
    Particle& p = particles[i];
    if (p.x < params.flowX + params.inletLength &&
        p.y > yMin && p.y < yMax) {
        p.vx = params.flowVelocityX;
        p.vy = params.flowVelocityY;
        p.vz = params.flowVelocityZ;
    }
}

__global__ void integrateAndCollide(Particle* particles, int count,
                                    DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Particle& p = particles[i];
    const float3 previousPosition = positionOf(p);
    p.vx += p.ax * params.dt;
    p.vy += p.ay * params.dt;
    p.vz += p.az * params.dt;
    p.x += p.vx * params.dt;
    p.y += p.vy * params.dt;
    p.z += p.vz * params.dt;

    float* position[3] = {&p.x, &p.y, &p.z};
    float* velocity[3] = {&p.vx, &p.vy, &p.vz};
    const float minimum[3] = {params.boxMinX, params.boxMinY, params.boxMinZ};
    const float maximum[3] = {params.boxMaxX, params.boxMaxY, params.boxMaxZ};
    for (int axis = 0; axis < params.dim; ++axis) {
        if (*position[axis] < minimum[axis]) {
            *position[axis] = minimum[axis];
            if (*velocity[axis] < 0.0f)
                *velocity[axis] *= -params.wallDamping;
        } else if (*position[axis] > maximum[axis]) {
            *position[axis] = maximum[axis];
            if (*velocity[axis] > 0.0f)
                *velocity[axis] *= -params.wallDamping;
        }
    }

    float3 closest, normal;
    const float3 positionNow = positionOf(p);
    if (segmentIntersectsSolid(previousPosition, positionNow, params,
                               closest, normal) ||
        insideSolid(positionNow, params, closest, normal)) {
        p.x = closest.x;
        p.y = closest.y;
        p.z = closest.z;
        const float3 velocityNow = velocityOf(p);
        const float normalVelocity = dot3(velocityNow, normal);
        if (normalVelocity < 0.0f) {
            const float3 corrected = sub3(
                velocityNow,
                mul3(normal, (1.0f + params.wallDamping) * normalVelocity));
            p.vx = corrected.x;
            p.vy = corrected.y;
            p.vz = corrected.z;
        }
    }
}

// Basin capacity: sort keys are the height of basin particles (x past the
// cliff edge) and +infinity elsewhere, so a stable ascending sort lists the
// lowest basin particles first, ties in index order.
__global__ void makeBasinSortKeys(const Particle* particles, int count,
                                  float cliffEdgeX, float* keys,
                                  int* indices) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    keys[i] = particles[i].x > cliffEdgeX ? particles[i].y
                                          : __int_as_float(0x7f800000);
    indices[i] = i;
}

__global__ void markLowestBasinParticles(const float* sortedKeys,
                                         const int* sortedIndices,
                                         int excess, unsigned char* keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < excess && sortedKeys[i] < __int_as_float(0x7f800000))
        keep[sortedIndices[i]] = 0;
}

// Each droplet spawns one spray particle: an isolated particle past the cliff
// edge becomes a candidate once and stays marked until it rejoins the water.
__global__ void markSprayCandidates(Particle* particles, int count,
                                   unsigned char* flags,
                                   DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Particle& particle = particles[i];
    const bool isolated = particle.type == 2;
    const bool pastEdge = particle.x > params.cliffEdgeX;
    flags[i] = isolated && pastEdge && !particle.sprayed;
    particle.sprayed = isolated && (particle.sprayed || pastEdge);
}

__global__ void appendSprayParticles(const Particle* candidates,
                                     int count, SprayParticle* spray,
                                     int start) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const Particle& water = candidates[i];
    spray[start + i] = {water.x, water.y, water.z,
                        water.vx, water.vy, water.vz, 0.0f};
}

__device__ int cloudCellIndex(int x, int y, int z,
                              const DeviceParams& params) {
    return x + params.cloudNx * (y + params.cloudNy * z);
}

__device__ int cloudCellType(int x, int y, int z,
                             const unsigned char* solids,
                             const DeviceParams& params) {
    if (x >= 0 && x < params.cloudNx &&
        y >= 0 && y < params.cloudNy &&
        z >= 0 && z < params.cloudNz) {
        return solids[cloudCellIndex(x, y, z, params)] ? 1 : 0;
    }
    if (y < 0 ||
        (params.cloudNz == 1 && (z < 0 || z >= params.cloudNz)))
        return 1;
    return 2;
}

__device__ int cloudFaceIndex(int i, int j, int k, int axis,
                              const DeviceParams& params) {
    const int nx = params.cloudNx + (axis == 0);
    const int ny = params.cloudNy + (axis == 1);
    return i + nx * (j + ny * k);
}

__device__ void cloudFaceDimensions(int axis, const DeviceParams& params,
                                    int& nx, int& ny, int& nz) {
    nx = params.cloudNx + (axis == 0);
    ny = params.cloudNy + (axis == 1);
    nz = params.cloudNz + (axis == 2);
}

__device__ double cloudFieldAt(const double* field, int x, int y, int z,
                               int nx, int ny) {
    return field[x + nx * (y + ny * z)];
}

__device__ double sampleField(const double* field, int nx, int ny, int nz,
                              double offsetX, double offsetY, double offsetZ,
                              double3 position,
                              const DeviceParams& params) {
    double gx = position.x / params.cloudGridSpacing - offsetX;
    double gy = position.y / params.cloudGridSpacing - offsetY;
    double gz = position.z / params.cloudGridSpacing - offsetZ;
    gx = fmax(0.0, fmin(gx, static_cast<double>(nx - 1)));
    gy = fmax(0.0, fmin(gy, static_cast<double>(ny - 1)));
    gz = fmax(0.0, fmin(gz, static_cast<double>(nz - 1)));
    const int x0 = static_cast<int>(floor(gx));
    const int y0 = static_cast<int>(floor(gy));
    const int z0 = static_cast<int>(floor(gz));
    const int x1 = min(x0 + 1, nx - 1);
    const int y1 = min(y0 + 1, ny - 1);
    const int z1 = min(z0 + 1, nz - 1);
    const double tx = gx - x0;
    const double ty = gy - y0;
    const double tz = gz - z0;
    const double low =
        (cloudFieldAt(field, x0, y0, z0, nx, ny) * (1.0 - tx) +
         cloudFieldAt(field, x1, y0, z0, nx, ny) * tx) *
            (1.0 - ty) +
        (cloudFieldAt(field, x0, y1, z0, nx, ny) * (1.0 - tx) +
         cloudFieldAt(field, x1, y1, z0, nx, ny) * tx) * ty;
    const double high =
        (cloudFieldAt(field, x0, y0, z1, nx, ny) * (1.0 - tx) +
         cloudFieldAt(field, x1, y0, z1, nx, ny) * tx) *
            (1.0 - ty) +
        (cloudFieldAt(field, x0, y1, z1, nx, ny) * (1.0 - tx) +
         cloudFieldAt(field, x1, y1, z1, nx, ny) * tx) * ty;
    return low * (1.0 - tz) + high * tz;
}

__device__ double3 sampleMacVelocity(const double* velocityX,
                                     const double* velocityY,
                                     const double* velocityZ,
                                     double3 position,
                                     const DeviceParams& params) {
    return make_double3(
        sampleField(velocityX, params.cloudNx + 1, params.cloudNy,
                    params.cloudNz, 0.0, 0.5, 0.5, position, params),
        sampleField(velocityY, params.cloudNx, params.cloudNy + 1,
                    params.cloudNz, 0.5, 0.0, 0.5, position, params),
        sampleField(velocityZ, params.cloudNx, params.cloudNy,
                    params.cloudNz + 1, 0.5, 0.5, 0.0, position, params));
}

__global__ void markCloudSolids(unsigned char* solids, int count,
                                DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int x = i % params.cloudNx;
    const int y = (i / params.cloudNx) % params.cloudNy;
    const int z = i / (params.cloudNx * params.cloudNy);
    const float3 center = make_float3(
        static_cast<float>((x + 0.5) * params.cloudGridSpacing),
        static_cast<float>((y + 0.5) * params.cloudGridSpacing),
        static_cast<float>((z + 0.5) * params.cloudGridSpacing));
    float3 closest, normal;
    solids[i] = insideSolid(center, params, closest, normal);
}

__global__ void computeCloudPressureDiagonal(const unsigned char* solids,
                                             double* diagonal, int count,
                                             DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (solids[i]) {
        diagonal[i] = 0.0;
        return;
    }
    const int x = i % params.cloudNx;
    const int y = (i / params.cloudNx) % params.cloudNy;
    const int z = i / (params.cloudNx * params.cloudNy);
    int neighbors = 0;
    neighbors += cloudCellType(x - 1, y, z, solids, params) != 1;
    neighbors += cloudCellType(x + 1, y, z, solids, params) != 1;
    neighbors += cloudCellType(x, y - 1, z, solids, params) != 1;
    neighbors += cloudCellType(x, y + 1, z, solids, params) != 1;
    neighbors += cloudCellType(x, y, z - 1, solids, params) != 1;
    neighbors += cloudCellType(x, y, z + 1, solids, params) != 1;
    diagonal[i] = max(neighbors, 1);
}

__global__ void applyCloudSources(const CloudCell* sources,
                                  const unsigned char* solids,
                                  double* density, int count,
                                  DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || solids[i])
        return;
    density[i] = fmax(density[i],
                      fmin(1.0, params.cloudBeta * sources[i].sprayCount));
}

__global__ void applySprayFaceSources(double* velocity,
                                      const CloudCell* sources,
                                      const unsigned char* solids,
                                      int axis, int count,
                                      DeviceParams params) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    int nx, ny, nz;
    cloudFaceDimensions(axis, params, nx, ny, nz);
    const int i = index % nx;
    const int j = (index / nx) % ny;
    const int k = index / (nx * ny);
    const int lowX = i - (axis == 0);
    const int lowY = j - (axis == 1);
    const int lowZ = k - (axis == 2);
    int neighbors = 0;
    double velocitySum = 0.0;
    if (cloudCellType(lowX, lowY, lowZ, solids, params) == 0) {
        const CloudCell& cell = sources[cloudCellIndex(lowX, lowY, lowZ, params)];
        neighbors += cell.sprayCount;
        velocitySum += axis == 0 ? cell.sprayVelocityX :
                       axis == 1 ? cell.sprayVelocityY : cell.sprayVelocityZ;
    }
    if (cloudCellType(i, j, k, solids, params) == 0) {
        const CloudCell& cell = sources[cloudCellIndex(i, j, k, params)];
        neighbors += cell.sprayCount;
        velocitySum += axis == 0 ? cell.sprayVelocityX :
                       axis == 1 ? cell.sprayVelocityY : cell.sprayVelocityZ;
    }
    if (neighbors > 0)
        velocity[index] = velocitySum / neighbors;
}

__global__ void dampCloudVelocity(double* velocity, int count,
                                  double factor) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        velocity[index] *= factor;
}

__global__ void addCloudBuoyancy(double* velocityY,
                                 const unsigned char* solids,
                                 const double* density, int count,
                                 DeviceParams params) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const int nx = params.cloudNx;
    const int ny = params.cloudNy + 1;
    const int i = index % nx;
    const int j = (index / nx) % ny;
    const int k = index / (nx * ny);
    const int lowType = cloudCellType(i, j - 1, k, solids, params);
    const int highType = cloudCellType(i, j, k, solids, params);
    const double lowDensity = lowType == 0
        ? density[cloudCellIndex(i, j - 1, k, params)] : 0.0;
    const double highDensity = highType == 0
        ? density[cloudCellIndex(i, j, k, params)] : 0.0;
    velocityY[index] += params.cloudDt * params.cloudBuoyancy *
                        0.5 * (lowDensity + highDensity);
}

__global__ void enforceCloudBoundaries(double* velocity,
                                       const unsigned char* solids,
                                       int axis, int count,
                                       DeviceParams params) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    int nx, ny, nz;
    cloudFaceDimensions(axis, params, nx, ny, nz);
    const int i = index % nx;
    const int j = (index / nx) % ny;
    const int k = index / (nx * ny);
    const int lowX = i - (axis == 0);
    const int lowY = j - (axis == 1);
    const int lowZ = k - (axis == 2);
    if (cloudCellType(lowX, lowY, lowZ, solids, params) == 1 ||
        cloudCellType(i, j, k, solids, params) == 1)
        velocity[index] = 0.0;
}

__global__ void advectCloudVelocity(const double* velocityX,
                                    const double* velocityY,
                                    const double* velocityZ,
                                    double* velocityNew,
                                    const unsigned char* solids,
                                    int axis, int count,
                                    DeviceParams params) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    int nx, ny, nz;
    cloudFaceDimensions(axis, params, nx, ny, nz);
    const int i = index % nx;
    const int j = (index / nx) % ny;
    const int k = index / (nx * ny);
    const double offsetX = axis == 0 ? 0.0 : 0.5;
    const double offsetY = axis == 1 ? 0.0 : 0.5;
    const double offsetZ = axis == 2 ? 0.0 : 0.5;
    const double h = params.cloudGridSpacing;
    const double3 position = make_double3(
        (i + offsetX) * h, (j + offsetY) * h, (k + offsetZ) * h);
    const double3 airVelocity = sampleMacVelocity(
        velocityX, velocityY, velocityZ, position, params);
    const double3 from = make_double3(
        position.x - params.cloudDt * airVelocity.x,
        position.y - params.cloudDt * airVelocity.y,
        position.z - params.cloudDt * airVelocity.z);
    const double* source = axis == 0 ? velocityX :
                           axis == 1 ? velocityY : velocityZ;
    velocityNew[index] = sampleField(source, nx, ny, nz, offsetX, offsetY,
                                     offsetZ, from, params);
}

__global__ void computeCloudDivergence(const double* velocityX,
                                       const double* velocityY,
                                       const double* velocityZ,
                                       const unsigned char* solids,
                                       double* divergence, int count,
                                       DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (solids[i]) {
        divergence[i] = 0.0;
        return;
    }
    const int x = i % params.cloudNx;
    const int y = (i / params.cloudNx) % params.cloudNy;
    const int z = i / (params.cloudNx * params.cloudNy);
    const int xFace = x + (params.cloudNx + 1) * (y + params.cloudNy * z);
    const int yFace = x + params.cloudNx * (y + (params.cloudNy + 1) * z);
    const int zFace = x + params.cloudNx * (y + params.cloudNy * z);
    divergence[i] = (
        velocityX[xFace + 1] - velocityX[xFace] +
        velocityY[yFace + params.cloudNx] - velocityY[yFace] +
        velocityZ[zFace + params.cloudNx * params.cloudNy] -
        velocityZ[zFace]) / params.cloudGridSpacing;
}

__global__ void buildCloudPressureRhs(const double* divergence,
                                      const unsigned char* solids,
                                      double* pressure, double* rhs,
                                      int count, DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (solids[i]) {
        pressure[i] = 0.0;
        rhs[i] = 0.0;
        return;
    }
    rhs[i] = -(params.cloudRhoAir * params.cloudGridSpacing *
               params.cloudGridSpacing / params.cloudDt) * divergence[i];
}

__device__ double cloudPressureMatrixRow(const double* pressure,
                                         const double* diagonal,
                                         const unsigned char* solids, int i,
                                         const DeviceParams& params) {
    if (solids[i])
        return 0.0;
    const int x = i % params.cloudNx;
    const int y = (i / params.cloudNx) % params.cloudNy;
    const int z = i / (params.cloudNx * params.cloudNy);
    double value = diagonal[i] * pressure[i];
    if (cloudCellType(x - 1, y, z, solids, params) == 0)
        value -= pressure[cloudCellIndex(x - 1, y, z, params)];
    if (cloudCellType(x + 1, y, z, solids, params) == 0)
        value -= pressure[cloudCellIndex(x + 1, y, z, params)];
    if (cloudCellType(x, y - 1, z, solids, params) == 0)
        value -= pressure[cloudCellIndex(x, y - 1, z, params)];
    if (cloudCellType(x, y + 1, z, solids, params) == 0)
        value -= pressure[cloudCellIndex(x, y + 1, z, params)];
    if (cloudCellType(x, y, z - 1, solids, params) == 0)
        value -= pressure[cloudCellIndex(x, y, z - 1, params)];
    if (cloudCellType(x, y, z + 1, solids, params) == 0)
        value -= pressure[cloudCellIndex(x, y, z + 1, params)];
    return value;
}

__global__ void applyCloudPressureMatrix(const double* pressure,
                                         const double* diagonal,
                                         const unsigned char* solids,
                                         double* result, int count,
                                         DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        result[i] = cloudPressureMatrixRow(pressure, diagonal, solids, i, params);
}

// --- Conjugate-gradient pressure solve with device-resident scalars ---
//
// Dot products are reduced in two deterministic passes: each kernel that
// produces the vectors also writes one partial sum per block (fixed tree order),
// and finalizeCloudDots adds the per-block partials in a fixed order. Scalars
// (dot products, solver status) stay in device memory; the host only reads them
// at periodic convergence checks.

constexpr int kCloudRhsDotSlot = 0;
constexpr int kCloudResidualDotSlot = 1;
constexpr int kCloudPreconditionedDotSlotA = 2;
constexpr int kCloudPreconditionedDotSlotB = 3;
constexpr int kCloudDenominatorSlot = 4;
constexpr int kCloudStatusSlot = 5; // 0 = ok, 1 = non-positive direction
constexpr int kCloudScalarCount = 6;
constexpr int kCloudFinalizeThreads = 256;

// Sums `value` over the block (blockDim.x == kBlockSize) in a fixed order.
// Every thread of the block must call it. The result is valid in thread 0.
__device__ double blockSum(double value) {
    __shared__ double values[kBlockSize];
    values[threadIdx.x] = value;
    __syncthreads();
    for (int stride = kBlockSize / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride)
            values[threadIdx.x] += values[threadIdx.x + stride];
        __syncthreads();
    }
    const double total = values[0];
    __syncthreads();
    return total;
}

// partials is laid out as [dot][block]. Writes dot d to scalars[slots[d]].
__global__ void finalizeCloudDots(const double* partials, int blockCount,
                                  int dotCount, double* scalars,
                                  int slot0, int slot1, int slot2) {
    __shared__ double values[kCloudFinalizeThreads];
    const int slots[3] = {slot0, slot1, slot2};
    for (int dot = 0; dot < dotCount; ++dot) {
        double sum = 0.0;
        for (int block = threadIdx.x; block < blockCount;
             block += kCloudFinalizeThreads)
            sum += partials[dot * blockCount + block];
        values[threadIdx.x] = sum;
        __syncthreads();
        for (int stride = kCloudFinalizeThreads / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride)
                values[threadIdx.x] += values[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            scalars[slots[dot]] = values[0];
        __syncthreads();
    }
}

// r = rhs - A x, z = M^-1 r, p = z; partial sums of rhs.rhs, r.r and r.z.
__global__ void initializeCloudSolve(const double* rhs,
                                     const double* matrixProduct,
                                     const double* diagonal,
                                     const unsigned char* solids,
                                     double* residual, double* preconditioned,
                                     double* direction, double* partials,
                                     double* scalars, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double rhsValue = 0.0;
    double residualValue = 0.0;
    double preconditionedValue = 0.0;
    if (i < count) {
        const bool solid = solids[i] != 0;
        rhsValue = rhs[i];
        residualValue = solid ? 0.0 : rhs[i] - matrixProduct[i];
        preconditionedValue = solid ? 0.0 : residualValue / diagonal[i];
        residual[i] = residualValue;
        preconditioned[i] = preconditionedValue;
        direction[i] = preconditionedValue;
    }
    const double rhsDot = blockSum(rhsValue * rhsValue);
    const double residualDot = blockSum(residualValue * residualValue);
    const double preconditionedDot =
        blockSum(residualValue * preconditionedValue);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = rhsDot;
        partials[gridDim.x + blockIdx.x] = residualDot;
        partials[2 * gridDim.x + blockIdx.x] = preconditionedDot;
        if (blockIdx.x == 0)
            scalars[kCloudStatusSlot] = 0.0;
    }
}

// Ap = A p, with partial sums of p.Ap.
__global__ void applyCloudMatrixToDirection(const double* direction,
                                            const double* diagonal,
                                            const unsigned char* solids,
                                            double* matrixProduct,
                                            double* partials, int count,
                                            DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double product = 0.0;
    if (i < count) {
        const double value =
            cloudPressureMatrixRow(direction, diagonal, solids, i, params);
        matrixProduct[i] = value;
        product = direction[i] * value;
    }
    const double sum = blockSum(product);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

// alpha = (r.z) / (p.Ap); x += alpha p; r -= alpha Ap; z = M^-1 r;
// partial sums of r.r and r.z for the convergence test and the next beta.
__global__ void updateCloudSolve(double* pressure, double* residual,
                                 double* preconditioned,
                                 const double* direction,
                                 const double* matrixProduct,
                                 const double* diagonal,
                                 const unsigned char* solids,
                                 double* scalars, int preconditionedSlot,
                                 double* partials, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double preconditionedDot = scalars[preconditionedSlot];
    const double denominator = scalars[kCloudDenominatorSlot];
    const bool valid = denominator > 0.0 && isfinite(preconditionedDot);
    const double alpha = valid ? preconditionedDot / denominator : 0.0;
    double residualValue = 0.0;
    double preconditionedValue = 0.0;
    if (i < count) {
        pressure[i] += alpha * direction[i];
        residualValue = residual[i] - alpha * matrixProduct[i];
        preconditionedValue = solids[i] ? 0.0 : residualValue / diagonal[i];
        residual[i] = residualValue;
        preconditioned[i] = preconditionedValue;
    }
    const double residualDot = blockSum(residualValue * residualValue);
    const double nextPreconditionedDot =
        blockSum(residualValue * preconditionedValue);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = residualDot;
        partials[gridDim.x + blockIdx.x] = nextPreconditionedDot;
        if (blockIdx.x == 0 && !valid)
            scalars[kCloudStatusSlot] = 1.0;
    }
}

// p = z + beta p with beta = (r.z)_new / (r.z)_old.
__global__ void updateCloudDirection(double* direction,
                                     const double* preconditioned,
                                     const double* scalars, int nextSlot,
                                     int previousSlot, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const double previous = scalars[previousSlot];
    const double beta = previous != 0.0 ? scalars[nextSlot] / previous : 0.0;
    direction[i] = preconditioned[i] + beta * direction[i];
}

__global__ void subtractCloudPressureGradient(double* velocity,
                                              const double* pressure,
                                              const unsigned char* solids,
                                              int axis, int count,
                                              DeviceParams params) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    int nx, ny, nz;
    cloudFaceDimensions(axis, params, nx, ny, nz);
    const int i = index % nx;
    const int j = (index / nx) % ny;
    const int k = index / (nx * ny);
    const int lowX = i - (axis == 0);
    const int lowY = j - (axis == 1);
    const int lowZ = k - (axis == 2);
    const int lowType = cloudCellType(lowX, lowY, lowZ, solids, params);
    const int highType = cloudCellType(i, j, k, solids, params);
    const double lowPressure = lowType == 0
        ? pressure[cloudCellIndex(lowX, lowY, lowZ, params)] : 0.0;
    const double highPressure = highType == 0
        ? pressure[cloudCellIndex(i, j, k, params)] : 0.0;
    velocity[index] -= (params.cloudDt /
                        (params.cloudRhoAir * params.cloudGridSpacing)) *
                       (highPressure - lowPressure);
}

__global__ void advectCloudDensity(const double* density,
                                   double* densityNew,
                                   const double* velocityX,
                                   const double* velocityY,
                                   const double* velocityZ,
                                   const unsigned char* solids,
                                   int count, DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (solids[i]) {
        densityNew[i] = 0.0;
        return;
    }
    const int x = i % params.cloudNx;
    const int y = (i / params.cloudNx) % params.cloudNy;
    const int z = i / (params.cloudNx * params.cloudNy);
    const double h = params.cloudGridSpacing;
    const double3 position = make_double3(
        (x + 0.5) * h, (y + 0.5) * h, (z + 0.5) * h);
    const double3 velocity = sampleMacVelocity(
        velocityX, velocityY, velocityZ, position, params);
    const double3 from = make_double3(
        position.x - params.cloudDt * velocity.x,
        position.y - params.cloudDt * velocity.y,
        position.z - params.cloudDt * velocity.z);
    if (from.x < 0.0 || from.y < 0.0 || from.z < 0.0 ||
        from.x > params.cloudNx * h ||
        from.y > params.cloudNy * h ||
        from.z > params.cloudNz * h) {
        densityNew[i] = 0.0;
        return;
    }
    densityNew[i] = sampleField(
        density, params.cloudNx, params.cloudNy, params.cloudNz,
        0.5, 0.5, 0.5, from, params) *
        exp(-params.cloudDt / params.cloudLifetime);
}

__global__ void cellCenteredCloudVelocity(const double* velocityX,
                                          const double* velocityY,
                                          const double* velocityZ,
                                          float* output, int count,
                                          DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int x = i % params.cloudNx;
    const int y = (i / params.cloudNx) % params.cloudNy;
    const int z = i / (params.cloudNx * params.cloudNy);
    const int xFace = x + (params.cloudNx + 1) * (y + params.cloudNy * z);
    const int yFace = x + params.cloudNx * (y + (params.cloudNy + 1) * z);
    const int zFace = x + params.cloudNx * (y + params.cloudNy * z);
    output[3 * i] =
        static_cast<float>(0.5 * (velocityX[xFace] + velocityX[xFace + 1]));
    output[3 * i + 1] =
        static_cast<float>(0.5 * (velocityY[yFace] +
                                  velocityY[yFace + params.cloudNx]));
    output[3 * i + 2] =
        static_cast<float>(0.5 * (velocityZ[zFace] +
                                  velocityZ[zFace + params.cloudNx *
                                                      params.cloudNy]));
}

__global__ void packWaterView(const Particle* particles, int count,
                              float* positions, float* velocities) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const Particle& particle = particles[i];
    const int offset = 3 * i;
    positions[offset] = particle.x;
    positions[offset + 1] = particle.y;
    positions[offset + 2] = particle.z;
    velocities[offset] = particle.vx;
    velocities[offset + 1] = particle.vy;
    velocities[offset + 2] = particle.vz;
}

__global__ void packSprayView(const SprayParticle* particles, int count,
                              float* positions) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const SprayParticle& particle = particles[i];
    const int offset = 3 * i;
    positions[offset] = particle.x;
    positions[offset + 1] = particle.y;
    positions[offset + 2] = particle.z;
}

__global__ void integrateSpray(SprayParticle* spray, int count,
                               const double* velocityX,
                               const double* velocityY,
                               const double* velocityZ,
                               DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    SprayParticle& particle = spray[i];
    particle.age += static_cast<float>(params.cloudDt);
    const double3 from = make_double3(particle.x, particle.y, particle.z);
    double3 velocity = make_double3(particle.vx, particle.vy, particle.vz);
    const double3 airVelocity = sampleMacVelocity(
        velocityX, velocityY, velocityZ, from, params);
    const double3 relativeVelocity = make_double3(
        velocity.x - airVelocity.x,
        velocity.y - airVelocity.y,
        velocity.z - airVelocity.z);
    const double diameter = params.spacing;
    const double radius = 0.5 * diameter;
    const double volume = kPiDouble * diameter * diameter * diameter / 6.0;
    const double area = kPiDouble * radius * radius;
    const double relativeSpeed = sqrt(
        relativeVelocity.x * relativeVelocity.x +
        relativeVelocity.y * relativeVelocity.y +
        relativeVelocity.z * relativeVelocity.z);
    const double dragFactor =
        -0.5 * area * params.airDensity * params.drag * relativeSpeed /
        (params.rho0 * volume);
    velocity.x += (
        params.gravityX * (1.0 - params.airDensity / params.rho0) +
        relativeVelocity.x * dragFactor) * params.cloudDt;
    velocity.y += (
        params.gravityY * (1.0 - params.airDensity / params.rho0) +
        relativeVelocity.y * dragFactor) * params.cloudDt;
    velocity.z += (
        params.gravityZ * (1.0 - params.airDensity / params.rho0) +
        relativeVelocity.z * dragFactor) * params.cloudDt;
    const double3 proposed = make_double3(
        from.x + velocity.x * params.cloudDt,
        from.y + velocity.y * params.cloudDt,
        from.z + velocity.z * params.cloudDt);
    float3 closest, normal;
    const float3 fromFloat = make_float3(
        static_cast<float>(from.x), static_cast<float>(from.y),
        static_cast<float>(from.z));
    const float3 proposedFloat = make_float3(
        static_cast<float>(proposed.x), static_cast<float>(proposed.y),
        static_cast<float>(proposed.z));
    float3 velocityFloat = make_float3(
        static_cast<float>(velocity.x), static_cast<float>(velocity.y),
        static_cast<float>(velocity.z));
    if (segmentIntersectsSolid(fromFloat, proposedFloat, params, closest, normal) ||
        insideSolid(proposedFloat, params, closest, normal)) {
        const float normalVelocity = dot3(velocityFloat, normal);
        if (normalVelocity < 0.0f)
            velocityFloat = sub3(
                velocityFloat,
                mul3(normal, (1.0f + params.wallDamping) * normalVelocity));
        particle.x = closest.x;
        particle.y = closest.y;
        particle.z = closest.z;
    } else {
        particle.x = proposedFloat.x;
        particle.y = proposedFloat.y;
        particle.z = proposedFloat.z;
    }
    particle.vx = velocityFloat.x;
    particle.vy = velocityFloat.y;
    particle.vz = velocityFloat.z;
}

struct DeviceSceneQuery {
    float3 from, to;
};

struct DeviceSceneResult {
    float signedDistance;
    int hit;
    float3 closest, normal;
};

// Same composite query as integrateAndCollide and integrateSpray.
__global__ void querySceneCollisions(const DeviceSceneQuery* queries,
                                     DeviceSceneResult* results, int count,
                                     DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const DeviceSceneQuery query = queries[i];
    DeviceSceneResult result{};
    result.signedDistance = sceneSdf(query.to, params);
    result.hit = segmentIntersectsSolid(query.from, query.to, params,
                                        result.closest, result.normal) ||
                 insideSolid(query.to, params, result.closest, result.normal);
    results[i] = result;
}

__global__ void markSprayToKeep(const SprayParticle* spray, int count,
                                unsigned char* flags,
                                DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const SprayParticle& particle = spray[i];
    bool keep = particle.age < params.sprayLifetime;
    const float position[3] = {particle.x, particle.y, particle.z};
    const float minimum[3] = {params.boxMinX, params.boxMinY, params.boxMinZ};
    const float maximum[3] = {params.boxMaxX, params.boxMaxY, params.boxMaxZ};
    for (int axis = 0; axis < params.dim; ++axis)
        keep = keep && position[axis] >= minimum[axis] &&
               position[axis] <= maximum[axis];
    flags[i] = keep;
}

__global__ void splatSpray(const SprayParticle* spray, int count,
                           CloudCell* cells, DeviceParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const SprayParticle& particle = spray[i];
    const double gx = particle.x / params.cloudGridSpacing;
    const double gy = particle.y / params.cloudGridSpacing;
    const double gz = particle.z / params.cloudGridSpacing;
    if (!(gx >= 0.0f && gx < params.cloudNx &&
          gy >= 0.0f && gy < params.cloudNy &&
          gz >= 0.0f && gz < params.cloudNz))
        return;
    const int cell = cloudCellIndex(static_cast<int>(gx), static_cast<int>(gy),
                                    static_cast<int>(gz), params);
    atomicAdd(&cells[cell].sprayCount, 1);
    atomicAdd(&cells[cell].sprayVelocityX, particle.vx);
    atomicAdd(&cells[cell].sprayVelocityY, particle.vy);
    atomicAdd(&cells[cell].sprayVelocityZ, particle.vz);
}

__global__ void maximumSpeed(Particle* particles, int count,
                             unsigned int* maxBits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float speed = sqrtf(particles[i].vx * particles[i].vx +
                              particles[i].vy * particles[i].vy +
                              particles[i].vz * particles[i].vz);
    atomicMax(maxBits, __float_as_uint(speed));
}

DeviceParams makeDeviceParams(const Params& p, int cellsX, int cellsY,
                              int cellsZ, double dt, double cliffEdgeX) {
    DeviceParams d{};
    d.dt = static_cast<float>(dt);
    d.smoothingLength = static_cast<float>(p.re());
    d.mass = static_cast<float>(p.mass());
    d.rho0 = static_cast<float>(p.rho0);
    d.gasK = static_cast<float>(p.gasK);
    d.viscosity = static_cast<float>(p.nu);
    d.rhoSurface = static_cast<float>(p.rhoSur());
    d.rhoIsolated = static_cast<float>(p.rhoIso());
    d.drag = static_cast<float>(p.Cr);
    d.airDensity = static_cast<float>(p.rhoAir);
    d.wallDamping = static_cast<float>(p.wallDamping);
    d.cflFactor = static_cast<float>(p.cflFactor);
    d.sprayLifetime = static_cast<float>(p.sprayLifetime);
    d.cliffEdgeX = static_cast<float>(cliffEdgeX);
    d.gravityX = static_cast<float>(p.gravity.x());
    d.gravityY = static_cast<float>(p.gravity.y());
    d.gravityZ = static_cast<float>(p.gravity.z());
    d.boxMinX = static_cast<float>(p.boxMin.x());
    d.boxMinY = static_cast<float>(p.boxMin.y());
    d.boxMinZ = static_cast<float>(p.boxMin.z());
    d.boxMaxX = static_cast<float>(p.boxMax.x());
    d.boxMaxY = static_cast<float>(p.boxMax.y());
    d.boxMaxZ = static_cast<float>(p.boxMax.z());
    d.spacing = static_cast<float>(p.spacing);
    d.flowX = static_cast<float>(p.flowPos.x());
    d.flowY = static_cast<float>(p.flowPos.y());
    d.flowZ = static_cast<float>(p.flowPos.z());
    d.flowVelocityX = static_cast<float>(p.flowVelocity.x());
    d.flowVelocityY = static_cast<float>(p.flowVelocity.y());
    d.flowVelocityZ = static_cast<float>(p.flowVelocity.z());
    d.inletLength = static_cast<float>(p.flowInletLength);
    d.flowColumnGap = static_cast<float>(p.flowColumnGap);
    d.prefillLength = static_cast<float>(p.flowPrefillLength);
    d.dim = p.dim;
    d.flowParticleNumber = p.flowParticleNumber;
    d.flowWidthNumber = p.flowWidthNumber;
    d.maxParticles = static_cast<int>(p.maxParticles);
    d.cellsX = cellsX;
    d.cellsY = cellsY;
    d.cellsZ = cellsZ;
    d.cloudNx = p.nx;
    d.cloudNy = p.ny;
    d.cloudNz = p.nz;
    d.maxSpray = static_cast<int>(p.maxSpray);
    d.cloudDt = dt;
    d.cloudGridSpacing = p.gridH;
    d.cloudRhoAir = p.rhoAir;
    d.cloudBeta = p.beta;
    d.cloudBuoyancy = p.cloudBuoyancy;
    d.cloudDamping = p.cloudDamping;
    d.cloudLifetime = p.cloudLifetime;
    return d;
}

int ceilCells(double extent, double cellSize) {
    return std::max(1, static_cast<int>(std::ceil(extent / cellSize)));
}

bool finiteVector(const Vec3& value) {
    return std::isfinite(value.x()) && std::isfinite(value.y()) &&
           std::isfinite(value.z());
}

} // namespace

struct CudaBackend::Impl {
    bool hasDevice = false;
    std::string deviceError;
    int device = 0;
    Params params;
    Scene scene;
    Particle* particles = nullptr;
    Particle* compacted = nullptr;
    float* waterPositionView = nullptr;
    float* waterVelocityView = nullptr;
    SprayParticle* sprays = nullptr;
    SprayParticle* compactedSprays = nullptr;
    float* sprayPositionView = nullptr;
    CloudCell* cloudCells = nullptr;
    unsigned char* cloudSolids = nullptr;
    double* cloudVelocityX = nullptr;
    double* cloudVelocityY = nullptr;
    double* cloudVelocityZ = nullptr;
    double* cloudVelocityXNew = nullptr;
    double* cloudVelocityYNew = nullptr;
    double* cloudVelocityZNew = nullptr;
    double* cloudDensity = nullptr;
    double* cloudDensityNew = nullptr;
    double* cloudPressure = nullptr;
    double* cloudDivergence = nullptr;
    double* cloudPressureDiagonal = nullptr;
    double* cloudPressureRhs = nullptr;
    double* cloudResidual = nullptr;
    double* cloudDirection = nullptr;
    double* cloudMatrixProduct = nullptr;
    double* cloudPreconditioned = nullptr;
    double* cloudPartials = nullptr;
    double* cloudScalars = nullptr;
    float* cloudVelocityView = nullptr;
    int* cellHeads = nullptr;
    int* nextParticle = nullptr;
    unsigned char* keepFlags = nullptr;
    float* basinKeys = nullptr;
    float* basinKeysSorted = nullptr;
    int* basinIndices = nullptr;
    int* basinIndicesSorted = nullptr;
    void* basinSortStorage = nullptr;
    std::size_t basinSortStorageBytes = 0;
    unsigned char* sprayKeepFlags = nullptr;
    unsigned int* maximumSpeedBits = nullptr;
    int* selectedCount = nullptr;
    void* selectStorage = nullptr;
    std::size_t selectStorageBytes = 0;
    void* spraySelectStorage = nullptr;
    std::size_t spraySelectStorageBytes = 0;
    std::size_t capacity = 0;
    int count = 0;
    int sprayCapacity = 0;
    int sprayCount = 0;
    int cloudCellCount = 0;
    int cloudFaceXCount = 0;
    int cloudFaceYCount = 0;
    int cloudFaceZCount = 0;
    int cellsX = 0;
    int cellsY = 0;
    int cellsZ = 0;
    float maximumSpeedValue = 0.0f;
    double injectionInterval = 0.0;
    double injectionClock = 0.0;
    mutable std::vector<float> stagedPositions;
    mutable std::vector<float> stagedVelocities;
    mutable std::vector<float> stagedSprayPositions;
    mutable std::vector<float> stagedCloudDensity;
    mutable std::vector<float> stagedCloudVelocity;

    Impl() {
        int countDevices = 0;
        const cudaError_t status = cudaGetDeviceCount(&countDevices);
        if (status != cudaSuccess) {
            deviceError = cudaGetErrorString(status);
            cudaGetLastError();
            return;
        }
        if (countDevices == 0) {
            deviceError = "No CUDA device is available";
            return;
        }

        const cudaError_t currentDeviceStatus = cudaGetDevice(&device);
        if (currentDeviceStatus != cudaSuccess) {
            deviceError = cudaGetErrorString(currentDeviceStatus);
            cudaGetLastError();
            return;
        }
        cudaDeviceProp properties{};
        const cudaError_t propertyStatus = cudaGetDeviceProperties(&properties, device);
        if (propertyStatus != cudaSuccess) {
            deviceError = cudaGetErrorString(propertyStatus);
            cudaGetLastError();
            return;
        }
        if (properties.major < 6) {
            deviceError = "CUDA device compute capability 6.0 or newer is required";
            return;
        }
        const cudaError_t setStatus = cudaSetDevice(device);
        if (setStatus != cudaSuccess) {
            deviceError = cudaGetErrorString(setStatus);
            cudaGetLastError();
            return;
        }
        hasDevice = true;
    }

    ~Impl() {
        releaseState();
    }

    void releaseState() {
        if (spraySelectStorage) cudaFree(spraySelectStorage);
        if (selectStorage) cudaFree(selectStorage);
        if (selectedCount) cudaFree(selectedCount);
        if (maximumSpeedBits) cudaFree(maximumSpeedBits);
        if (sprayKeepFlags) cudaFree(sprayKeepFlags);
        if (basinSortStorage) cudaFree(basinSortStorage);
        if (basinIndicesSorted) cudaFree(basinIndicesSorted);
        if (basinIndices) cudaFree(basinIndices);
        if (basinKeysSorted) cudaFree(basinKeysSorted);
        if (basinKeys) cudaFree(basinKeys);
        if (keepFlags) cudaFree(keepFlags);
        if (nextParticle) cudaFree(nextParticle);
        if (cellHeads) cudaFree(cellHeads);
        if (cloudCells) cudaFree(cloudCells);
        if (cloudVelocityView) cudaFree(cloudVelocityView);
        if (cloudScalars) cudaFree(cloudScalars);
        if (cloudPartials) cudaFree(cloudPartials);
        if (cloudPreconditioned) cudaFree(cloudPreconditioned);
        if (cloudMatrixProduct) cudaFree(cloudMatrixProduct);
        if (cloudDirection) cudaFree(cloudDirection);
        if (cloudResidual) cudaFree(cloudResidual);
        if (cloudPressureRhs) cudaFree(cloudPressureRhs);
        if (cloudPressureDiagonal) cudaFree(cloudPressureDiagonal);
        if (cloudDivergence) cudaFree(cloudDivergence);
        if (cloudPressure) cudaFree(cloudPressure);
        if (cloudDensityNew) cudaFree(cloudDensityNew);
        if (cloudDensity) cudaFree(cloudDensity);
        if (cloudVelocityZNew) cudaFree(cloudVelocityZNew);
        if (cloudVelocityYNew) cudaFree(cloudVelocityYNew);
        if (cloudVelocityXNew) cudaFree(cloudVelocityXNew);
        if (cloudVelocityZ) cudaFree(cloudVelocityZ);
        if (cloudVelocityY) cudaFree(cloudVelocityY);
        if (cloudVelocityX) cudaFree(cloudVelocityX);
        if (cloudSolids) cudaFree(cloudSolids);
        if (compactedSprays) cudaFree(compactedSprays);
        if (sprays) cudaFree(sprays);
        if (compacted) cudaFree(compacted);
        if (particles) cudaFree(particles);
        if (sprayPositionView) cudaFree(sprayPositionView);
        if (waterVelocityView) cudaFree(waterVelocityView);
        if (waterPositionView) cudaFree(waterPositionView);
        spraySelectStorage = nullptr;
        selectStorage = nullptr;
        selectedCount = nullptr;
        maximumSpeedBits = nullptr;
        sprayKeepFlags = nullptr;
        keepFlags = nullptr;
        basinKeys = nullptr;
        basinKeysSorted = nullptr;
        basinIndices = nullptr;
        basinIndicesSorted = nullptr;
        basinSortStorage = nullptr;
        basinSortStorageBytes = 0;
        nextParticle = nullptr;
        cellHeads = nullptr;
        cloudCells = nullptr;
        cloudSolids = nullptr;
        cloudVelocityX = nullptr;
        cloudVelocityY = nullptr;
        cloudVelocityZ = nullptr;
        cloudVelocityXNew = nullptr;
        cloudVelocityYNew = nullptr;
        cloudVelocityZNew = nullptr;
        cloudDensity = nullptr;
        cloudDensityNew = nullptr;
        cloudPressure = nullptr;
        cloudDivergence = nullptr;
        cloudPressureDiagonal = nullptr;
        cloudPressureRhs = nullptr;
        cloudResidual = nullptr;
        cloudDirection = nullptr;
        cloudMatrixProduct = nullptr;
        cloudPreconditioned = nullptr;
        cloudPartials = nullptr;
        cloudScalars = nullptr;
        cloudVelocityView = nullptr;
        compactedSprays = nullptr;
        sprays = nullptr;
        compacted = nullptr;
        particles = nullptr;
        waterPositionView = nullptr;
        waterVelocityView = nullptr;
        capacity = 0;
        count = 0;
        sprayCapacity = 0;
        sprayCount = 0;
        sprayPositionView = nullptr;
        cloudCellCount = 0;
        selectStorageBytes = 0;
        spraySelectStorageBytes = 0;
        cloudFaceXCount = 0;
        cloudFaceYCount = 0;
        cloudFaceZCount = 0;
    }

    void allocateState(const Params& p, std::size_t initialCount,
                       double interval) {
        if (p.maxParticles == 0 ||
            p.maxParticles > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            p.spacing <= 0.0 || !std::isfinite(p.spacing) ||
            p.rho0 <= 0.0 || !std::isfinite(p.rho0) ||
            p.sprayLifetime < 0.0 || !std::isfinite(p.sprayLifetime) ||
            p.cloudLifetime <= 0.0 || !std::isfinite(p.cloudLifetime) ||
            p.maxSpray > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            p.nx <= 0 || p.ny <= 0 || p.nz <= 0 ||
            p.gridH <= 0.0 || !std::isfinite(p.gridH) ||
            p.beta < 0.0 || !std::isfinite(p.beta) ||
            !std::isfinite(p.Cr) || p.Cr < 0.0 ||
            !std::isfinite(p.rhoAir) || p.rhoAir <= 0.0 ||
            !std::isfinite(p.cloudBuoyancy) ||
            !std::isfinite(p.cloudDamping) || p.cloudDamping < 0.0 ||
            !std::isfinite(p.wallDamping) || p.wallDamping < 0.0 ||
            !std::isfinite(p.cflFactor) || p.cflFactor <= 0.0 ||
            !std::isfinite(p.alphaIso) || !std::isfinite(p.alphaSur) ||
            !std::isfinite(p.gasK) || p.gasK < 0.0 ||
            !std::isfinite(p.nu) || p.nu < 0.0 ||
            !std::isfinite(p.flowInletLength) ||
            !std::isfinite(p.flowColumnGap) ||
            !std::isfinite(p.flowPrefillLength) ||
            !finiteVector(p.boxMin) || !finiteVector(p.boxMax) ||
            !finiteVector(p.flowPos) || !finiteVector(p.flowVelocity) ||
            !finiteVector(p.gravity) ||
            p.dim < 2 || p.dim > 3 ||
            p.flowParticleNumber <= 0 || p.flowWidthNumber <= 0 ||
            p.dt <= 0.0 || !std::isfinite(p.dt) ||
            p.boxMax.x() <= p.boxMin.x() ||
            p.boxMax.y() <= p.boxMin.y() ||
            (p.dim == 3 && p.boxMax.z() <= p.boxMin.z())) {
            throw std::invalid_argument("Invalid CUDA water simulation parameters");
        }
        const std::size_t layers = p.dim == 2 ? 1 :
                                   static_cast<std::size_t>(p.flowWidthNumber);
        const std::size_t particlesPerColumn =
            layers * static_cast<std::size_t>(p.flowParticleNumber);
        const double reserveColumnsValue = std::ceil(p.dt / interval) + 1.0;
        if (!std::isfinite(reserveColumnsValue) ||
            reserveColumnsValue > static_cast<double>(
                std::numeric_limits<int>::max() /
                std::max<std::size_t>(particlesPerColumn, 1))) {
            throw std::invalid_argument("CUDA inlet timestep exceeds particle capacity limits");
        }
        const std::size_t injectionReserve =
            static_cast<std::size_t>(reserveColumnsValue) * particlesPerColumn;
        const std::size_t baseCapacity =
            std::max(p.maxParticles, initialCount);
        if (baseCapacity + injectionReserve >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("CUDA water capacity exceeds supported particle count");
        }
        capacity = baseCapacity + injectionReserve;
        const double cellSize = p.re();
        cellsX = ceilCells(p.boxMax.x() - p.boxMin.x(), cellSize);
        cellsY = ceilCells(p.boxMax.y() - p.boxMin.y(), cellSize);
        cellsZ = p.dim == 2
            ? 1
            : ceilCells(p.boxMax.z() - p.boxMin.z(), cellSize);
        const std::size_t numberOfCells =
            static_cast<std::size_t>(cellsX) * cellsY * cellsZ;
        if (numberOfCells > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("CUDA SPH grid exceeds supported cell count");
        const std::size_t cloudCellLimit =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (static_cast<std::size_t>(p.nx) >
                cloudCellLimit / static_cast<std::size_t>(p.ny) ||
            static_cast<std::size_t>(p.nx) * p.ny >
                cloudCellLimit / static_cast<std::size_t>(p.nz))
            throw std::invalid_argument("CUDA cloud grid exceeds supported cell count");
        const std::size_t cloudCellCountValue =
            static_cast<std::size_t>(p.nx) * p.ny * p.nz;
        if (cloudCellCountValue >
            static_cast<std::size_t>(std::numeric_limits<int>::max() / 3)) {
            throw std::invalid_argument(
                "CUDA cloud grid exceeds supported view size");
        }
        cloudCellCount = static_cast<int>(cloudCellCountValue);
        const std::size_t cloudFaceXCountValue =
            (static_cast<std::size_t>(p.nx) + 1) * p.ny * p.nz;
        const std::size_t cloudFaceYCountValue =
            static_cast<std::size_t>(p.nx) * (p.ny + 1) * p.nz;
        const std::size_t cloudFaceZCountValue =
            static_cast<std::size_t>(p.nx) * p.ny * (p.nz + 1);
        const std::size_t maxInt =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (cloudFaceXCountValue > maxInt || cloudFaceYCountValue > maxInt ||
            cloudFaceZCountValue > maxInt) {
            throw std::invalid_argument(
                "CUDA cloud face grid exceeds supported size");
        }
        cloudFaceXCount = static_cast<int>(cloudFaceXCountValue);
        cloudFaceYCount = static_cast<int>(cloudFaceYCountValue);
        cloudFaceZCount = static_cast<int>(cloudFaceZCountValue);
        sprayCapacity = std::max(1, static_cast<int>(p.maxSpray));

        checkCuda(cudaMalloc(&particles, capacity * sizeof(Particle)),
                  "allocate CUDA water particles");
        checkCuda(cudaMalloc(&compacted, capacity * sizeof(Particle)),
                  "allocate CUDA compaction buffer");
        checkCuda(cudaMalloc(&waterPositionView,
                             capacity * 3 * sizeof(float)),
                  "allocate CUDA water position view");
        checkCuda(cudaMalloc(&waterVelocityView,
                             capacity * 3 * sizeof(float)),
                  "allocate CUDA water velocity view");
        checkCuda(cudaMalloc(&cellHeads, numberOfCells * sizeof(int)),
                  "allocate CUDA SPH cell heads");
        checkCuda(cudaMalloc(&nextParticle, capacity * sizeof(int)),
                  "allocate CUDA SPH links");
        checkCuda(cudaMalloc(&keepFlags, capacity * sizeof(unsigned char)),
                  "allocate CUDA particle flags");
        checkCuda(cudaMalloc(&basinKeys, capacity * sizeof(float)),
                  "allocate CUDA basin sort keys");
        checkCuda(cudaMalloc(&basinKeysSorted, capacity * sizeof(float)),
                  "allocate CUDA sorted basin keys");
        checkCuda(cudaMalloc(&basinIndices, capacity * sizeof(int)),
                  "allocate CUDA basin sort indices");
        checkCuda(cudaMalloc(&basinIndicesSorted, capacity * sizeof(int)),
                  "allocate CUDA sorted basin indices");
        checkCuda(cub::DeviceRadixSort::SortPairs(
                      nullptr, basinSortStorageBytes, basinKeys,
                      basinKeysSorted, basinIndices, basinIndicesSorted,
                      static_cast<int>(capacity)),
                  "size CUDA basin sort storage");
        checkCuda(cudaMalloc(&basinSortStorage, basinSortStorageBytes),
                  "allocate CUDA basin sort storage");
        checkCuda(cudaMalloc(&sprays,
                             static_cast<std::size_t>(sprayCapacity) *
                                 sizeof(SprayParticle)),
                  "allocate CUDA spray particles");
        checkCuda(cudaMalloc(&sprayPositionView,
                             static_cast<std::size_t>(sprayCapacity) * 3 *
                                 sizeof(float)),
                  "allocate CUDA spray position view");
        checkCuda(cudaMalloc(&compactedSprays,
                             static_cast<std::size_t>(sprayCapacity) *
                                 sizeof(SprayParticle)),
                  "allocate CUDA spray compaction buffer");
        checkCuda(cudaMalloc(&sprayKeepFlags,
                             static_cast<std::size_t>(sprayCapacity) *
                                 sizeof(unsigned char)),
                  "allocate CUDA spray flags");
        checkCuda(cudaMalloc(&cloudCells,
                             cloudCellCountValue * sizeof(CloudCell)),
                  "allocate CUDA spray cloud sources");
        checkCuda(cudaMemset(cloudCells, 0,
                             cloudCellCountValue * sizeof(CloudCell)),
                  "initialize CUDA spray cloud sources");
        checkCuda(cudaMalloc(&cloudSolids,
                             cloudCellCountValue * sizeof(unsigned char)),
                  "allocate CUDA cloud solid cells");
        checkCuda(cudaMalloc(&cloudVelocityX,
                             cloudFaceXCountValue * sizeof(double)),
                  "allocate CUDA x-face cloud velocity");
        checkCuda(cudaMalloc(&cloudVelocityY,
                             cloudFaceYCountValue * sizeof(double)),
                  "allocate CUDA y-face cloud velocity");
        checkCuda(cudaMalloc(&cloudVelocityZ,
                             cloudFaceZCountValue * sizeof(double)),
                  "allocate CUDA z-face cloud velocity");
        checkCuda(cudaMalloc(&cloudVelocityXNew,
                             cloudFaceXCountValue * sizeof(double)),
                  "allocate CUDA x-face advection buffer");
        checkCuda(cudaMalloc(&cloudVelocityYNew,
                             cloudFaceYCountValue * sizeof(double)),
                  "allocate CUDA y-face advection buffer");
        checkCuda(cudaMalloc(&cloudVelocityZNew,
                             cloudFaceZCountValue * sizeof(double)),
                  "allocate CUDA z-face advection buffer");
        checkCuda(cudaMalloc(&cloudDensity,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud density");
        checkCuda(cudaMalloc(&cloudDensityNew,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud density advection buffer");
        checkCuda(cudaMalloc(&cloudPressure,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure");
        checkCuda(cudaMalloc(&cloudDivergence,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud divergence");
        checkCuda(cudaMalloc(&cloudPressureDiagonal,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure diagonal");
        checkCuda(cudaMalloc(&cloudPressureRhs,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure right hand side");
        checkCuda(cudaMalloc(&cloudResidual,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure residual");
        checkCuda(cudaMalloc(&cloudDirection,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure direction");
        checkCuda(cudaMalloc(&cloudMatrixProduct,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure matrix product");
        checkCuda(cudaMalloc(&cloudPreconditioned,
                             cloudCellCountValue * sizeof(double)),
                  "allocate CUDA cloud pressure preconditioned residual");
        const std::size_t cloudBlockCount =
            (cloudCellCountValue + kBlockSize - 1) / kBlockSize;
        checkCuda(cudaMalloc(&cloudPartials,
                             3 * cloudBlockCount * sizeof(double)),
                  "allocate CUDA cloud pressure partial sums");
        checkCuda(cudaMalloc(&cloudScalars,
                             kCloudScalarCount * sizeof(double)),
                  "allocate CUDA cloud pressure solver scalars");
        checkCuda(cudaMalloc(&cloudVelocityView,
                             cloudCellCountValue * 3 * sizeof(float)),
                  "allocate CUDA cell-centered cloud velocity view");
        checkCuda(cudaMemset(cloudVelocityX, 0,
                             cloudFaceXCountValue * sizeof(double)),
                  "initialize CUDA x-face cloud velocity");
        checkCuda(cudaMemset(cloudVelocityY, 0,
                             cloudFaceYCountValue * sizeof(double)),
                  "initialize CUDA y-face cloud velocity");
        checkCuda(cudaMemset(cloudVelocityZ, 0,
                             cloudFaceZCountValue * sizeof(double)),
                  "initialize CUDA z-face cloud velocity");
        checkCuda(cudaMemset(cloudDensity, 0,
                             cloudCellCountValue * sizeof(double)),
                  "initialize CUDA cloud density");
        checkCuda(cudaMemset(cloudPressure, 0,
                             cloudCellCountValue * sizeof(double)),
                  "initialize CUDA cloud pressure");
        const int cloudBlocks =
            (cloudCellCount + kBlockSize - 1) / kBlockSize;
        DeviceParams cloudParams = makeDeviceParams(
            p, cellsX, cellsY, cellsZ, p.dt, 1.0);
        markCloudSolids<<<cloudBlocks, kBlockSize>>>(
            cloudSolids, cloudCellCount, cloudParams);
        checkLaunch("classify CUDA cloud solid cells");
        computeCloudPressureDiagonal<<<cloudBlocks, kBlockSize>>>(
            cloudSolids, cloudPressureDiagonal, cloudCellCount, cloudParams);
        checkLaunch("build CUDA cloud pressure diagonal");
        checkCuda(cudaMalloc(&maximumSpeedBits, sizeof(unsigned int)),
                  "allocate CUDA speed reduction");
        checkCuda(cudaMalloc(&selectedCount, sizeof(int)),
                  "allocate CUDA selected-particle count");
        checkCuda(cub::DeviceSelect::Flagged(
                      nullptr, selectStorageBytes, particles, keepFlags,
                      compacted, selectedCount, static_cast<int>(capacity)),
                  "size CUDA compaction storage");
        checkCuda(cudaMalloc(&selectStorage, selectStorageBytes),
                  "allocate CUDA compaction storage");
        checkCuda(cub::DeviceSelect::Flagged(
                      nullptr, spraySelectStorageBytes, sprays, sprayKeepFlags,
                      compactedSprays, selectedCount, sprayCapacity),
                  "size CUDA spray compaction storage");
        checkCuda(cudaMalloc(&spraySelectStorage, spraySelectStorageBytes),
                  "allocate CUDA spray compaction storage");
    }

    // Preconditioned CG on device-resident scalars. The host reads the
    // scalars only every kConvergenceCheckInterval iterations, so the solve
    // can run up to kConvergenceCheckInterval - 1 iterations past the point
    // where the residual first meets the tolerance.
    void solveCloudPressure(const DeviceParams& deviceParams) {
        constexpr int maximumIterations = 200;
        constexpr int kConvergenceCheckInterval = 8;
        constexpr double relativeTolerance = 1.0e-5;
        const int blocks = (cloudCellCount + kBlockSize - 1) / kBlockSize;
        computeCloudDivergence<<<blocks, kBlockSize>>>(
            cloudVelocityX, cloudVelocityY, cloudVelocityZ, cloudSolids,
            cloudDivergence, cloudCellCount, deviceParams);
        checkLaunch("compute CUDA cloud divergence");
        buildCloudPressureRhs<<<blocks, kBlockSize>>>(
            cloudDivergence, cloudSolids, cloudPressure, cloudPressureRhs,
            cloudCellCount, deviceParams);
        checkLaunch("build CUDA cloud pressure right hand side");
        applyCloudPressureMatrix<<<blocks, kBlockSize>>>(
            cloudPressure, cloudPressureDiagonal, cloudSolids,
            cloudMatrixProduct, cloudCellCount, deviceParams);
        checkLaunch("apply CUDA cloud pressure matrix to warm start");
        initializeCloudSolve<<<blocks, kBlockSize>>>(
            cloudPressureRhs, cloudMatrixProduct, cloudPressureDiagonal,
            cloudSolids, cloudResidual, cloudPreconditioned, cloudDirection,
            cloudPartials, cloudScalars, cloudCellCount);
        checkLaunch("initialize CUDA cloud pressure solve");
        int previousSlot = kCloudPreconditionedDotSlotA;
        int nextSlot = kCloudPreconditionedDotSlotB;
        finalizeCloudDots<<<1, kCloudFinalizeThreads>>>(
            cloudPartials, blocks, 3, cloudScalars, kCloudRhsDotSlot,
            kCloudResidualDotSlot, previousSlot);
        checkLaunch("reduce CUDA cloud pressure initial dot products");

        double scalars[kCloudScalarCount] = {};
        const auto readScalars = [&]() {
            checkCuda(cudaMemcpy(scalars, cloudScalars, sizeof(scalars),
                                 cudaMemcpyDeviceToHost),
                      "read CUDA cloud pressure solver state");
            if (!std::isfinite(scalars[kCloudRhsDotSlot]) ||
                !std::isfinite(scalars[kCloudResidualDotSlot]))
                throw std::runtime_error(
                    "CUDA cloud pressure reduction is non-finite");
        };
        readScalars();
        const double rhsNorm = std::sqrt(scalars[kCloudRhsDotSlot]);
        const double targetResidual =
            relativeTolerance * std::max(rhsNorm, 1.0e-30);
        if (std::sqrt(scalars[kCloudResidualDotSlot]) <= targetResidual)
            return;

        int iteration = 0;
        while (true) {
            for (int check = 0; check < kConvergenceCheckInterval &&
                                iteration < maximumIterations;
                 ++check, ++iteration) {
                applyCloudMatrixToDirection<<<blocks, kBlockSize>>>(
                    cloudDirection, cloudPressureDiagonal, cloudSolids,
                    cloudMatrixProduct, cloudPartials, cloudCellCount,
                    deviceParams);
                checkLaunch("apply CUDA cloud pressure matrix");
                finalizeCloudDots<<<1, kCloudFinalizeThreads>>>(
                    cloudPartials, blocks, 1, cloudScalars,
                    kCloudDenominatorSlot, 0, 0);
                checkLaunch("reduce CUDA cloud pressure denominator");
                updateCloudSolve<<<blocks, kBlockSize>>>(
                    cloudPressure, cloudResidual, cloudPreconditioned,
                    cloudDirection, cloudMatrixProduct, cloudPressureDiagonal,
                    cloudSolids, cloudScalars, previousSlot, cloudPartials,
                    cloudCellCount);
                checkLaunch("update CUDA cloud pressure solution");
                finalizeCloudDots<<<1, kCloudFinalizeThreads>>>(
                    cloudPartials, blocks, 2, cloudScalars,
                    kCloudResidualDotSlot, nextSlot, 0);
                checkLaunch("reduce CUDA cloud pressure residual");
                updateCloudDirection<<<blocks, kBlockSize>>>(
                    cloudDirection, cloudPreconditioned, cloudScalars,
                    nextSlot, previousSlot, cloudCellCount);
                checkLaunch("update CUDA cloud pressure direction");
                std::swap(previousSlot, nextSlot);
            }

            readScalars();
            if (scalars[kCloudStatusSlot] != 0.0)
                throw std::runtime_error(
                    "CUDA cloud pressure CG encountered a non-positive direction");
            if (std::sqrt(scalars[kCloudResidualDotSlot]) <= targetResidual)
                return;
            if (iteration >= maximumIterations)
                throw std::runtime_error(
                    "CUDA cloud pressure CG did not converge within 200 iterations");
        }
    }

    void advanceCloud(const DeviceParams& deviceParams) {
        const int threads = kBlockSize;
        const int cellBlocks = (cloudCellCount + threads - 1) / threads;
        applyCloudSources<<<cellBlocks, threads>>>(
            cloudCells, cloudSolids, cloudDensity, cloudCellCount,
            deviceParams);
        checkLaunch("apply CUDA spray cloud sources");

        const int faceCounts[3] = {
            cloudFaceXCount, cloudFaceYCount, cloudFaceZCount};
        double* velocities[3] = {
            cloudVelocityX, cloudVelocityY, cloudVelocityZ};
        double* velocityBuffers[3] = {
            cloudVelocityXNew, cloudVelocityYNew, cloudVelocityZNew};
        for (int axis = 0; axis < 3; ++axis) {
            const int faceBlocks =
                (faceCounts[axis] + threads - 1) / threads;
            applySprayFaceSources<<<faceBlocks, threads>>>(
                velocities[axis], cloudCells, cloudSolids, axis,
                faceCounts[axis], deviceParams);
            checkLaunch("apply CUDA spray face velocities");
        }

        // Same order as MACGrid::addForces: damp every face, then buoyancy.
        const double damping =
            exp(-deviceParams.cloudDt * deviceParams.cloudDamping);
        for (int axis = 0; axis < 3; ++axis) {
            const int faceBlocks =
                (faceCounts[axis] + threads - 1) / threads;
            dampCloudVelocity<<<faceBlocks, threads>>>(
                velocities[axis], faceCounts[axis], damping);
            checkLaunch("damp CUDA cloud velocity");
        }
        addCloudBuoyancy<<<
            (cloudFaceYCount + threads - 1) / threads, threads>>>(
            cloudVelocityY, cloudSolids, cloudDensity, cloudFaceYCount,
            deviceParams);
        checkLaunch("apply CUDA cloud buoyancy");
        for (int axis = 0; axis < 3; ++axis) {
            const int faceBlocks =
                (faceCounts[axis] + threads - 1) / threads;
            enforceCloudBoundaries<<<faceBlocks, threads>>>(
                velocities[axis], cloudSolids, axis, faceCounts[axis],
                deviceParams);
            checkLaunch("enforce CUDA cloud boundaries before advection");
        }

        for (int axis = 0; axis < 3; ++axis) {
            const int faceBlocks =
                (faceCounts[axis] + threads - 1) / threads;
            advectCloudVelocity<<<faceBlocks, threads>>>(
                cloudVelocityX, cloudVelocityY, cloudVelocityZ,
                velocityBuffers[axis], cloudSolids, axis, faceCounts[axis],
                deviceParams);
            checkLaunch("advect CUDA cloud velocity");
        }
        std::swap(cloudVelocityX, cloudVelocityXNew);
        std::swap(cloudVelocityY, cloudVelocityYNew);
        std::swap(cloudVelocityZ, cloudVelocityZNew);
        velocities[0] = cloudVelocityX;
        velocities[1] = cloudVelocityY;
        velocities[2] = cloudVelocityZ;
        for (int axis = 0; axis < 3; ++axis) {
            const int faceBlocks =
                (faceCounts[axis] + threads - 1) / threads;
            enforceCloudBoundaries<<<faceBlocks, threads>>>(
                velocities[axis], cloudSolids, axis, faceCounts[axis],
                deviceParams);
            checkLaunch("enforce CUDA cloud boundaries after advection");
        }

        solveCloudPressure(deviceParams);
        for (int axis = 0; axis < 3; ++axis) {
            const int faceBlocks =
                (faceCounts[axis] + threads - 1) / threads;
            subtractCloudPressureGradient<<<faceBlocks, threads>>>(
                velocities[axis], cloudPressure, cloudSolids, axis,
                faceCounts[axis], deviceParams);
            checkLaunch("project CUDA cloud velocity");
            enforceCloudBoundaries<<<faceBlocks, threads>>>(
                velocities[axis], cloudSolids, axis, faceCounts[axis],
                deviceParams);
            checkLaunch("enforce CUDA cloud boundaries after projection");
        }

        advectCloudDensity<<<cellBlocks, threads>>>(
            cloudDensity, cloudDensityNew, cloudVelocityX, cloudVelocityY,
            cloudVelocityZ, cloudSolids, cloudCellCount, deviceParams);
        checkLaunch("advect CUDA cloud density");
        std::swap(cloudDensity, cloudDensityNew);
    }
};

CudaBackend::CudaBackend() : impl(std::make_unique<Impl>()) {}
CudaBackend::~CudaBackend() = default;

bool CudaBackend::available() const {
    return impl && impl->hasDevice;
}

std::string CudaBackend::unavailableReason() const {
    return available() ? std::string{} : impl->deviceError;
}

void CudaBackend::reset(const Params& params, const Scene& scene) {
    if (!available()) {
        throw std::runtime_error("CUDA backend unavailable: " + impl->deviceError);
    }

    impl->releaseState();
    impl->params = params;
    impl->scene = scene;

    const int layers = params.dim == 2 ? 1 : params.flowWidthNumber;
    const double xStart = params.flowPos.x() +
                         params.flowColumnGap * params.spacing;
    const double xEnd = params.flowPos.x() + params.flowPrefillLength;
    std::vector<Particle> initial;
    for (double x = xStart; x <= xEnd; x += params.spacing) {
        const double surfaceY = scene.surfaceY(x) + 0.5 * params.spacing;
        for (int layer = 0; layer < layers; ++layer)
            for (int row = 0; row < params.flowParticleNumber; ++row) {
                Particle particle{};
                particle.x = static_cast<float>(x);
                particle.y = static_cast<float>(surfaceY + row * params.spacing);
                particle.z = static_cast<float>(params.flowPos.z() +
                                               layer * params.spacing);
                particle.vx = static_cast<float>(params.flowVelocity.x());
                particle.vy = static_cast<float>(params.flowVelocity.y());
                particle.vz = static_cast<float>(params.flowVelocity.z());
                initial.push_back(particle);
            }
    }

    impl->injectionInterval = params.flowColumnGap * params.spacing /
                              norm(params.flowVelocity);
    if (!std::isfinite(impl->injectionInterval) ||
        impl->injectionInterval <= 0.0) {
        throw std::invalid_argument("Invalid CUDA inlet flow configuration");
    }

    impl->allocateState(params, initial.size(), impl->injectionInterval);
    impl->count = static_cast<int>(initial.size());
    if (impl->count > 0)
        checkCuda(cudaMemcpy(impl->particles, initial.data(),
                             initial.size() * sizeof(Particle),
                             cudaMemcpyHostToDevice),
                  "initialize CUDA water particles");
    impl->injectionClock = impl->injectionInterval;
    impl->maximumSpeedValue = initial.empty()
        ? 0.0f
        : static_cast<float>(norm(params.flowVelocity));
    impl->stagedPositions.clear();
    impl->stagedVelocities.clear();
    impl->stagedSprayPositions.clear();
    impl->stagedCloudDensity.clear();
    impl->stagedCloudVelocity.clear();
}

void CudaBackend::step(const Params& params, const Scene& scene) {
    if (!available())
        throw std::runtime_error("CUDA backend unavailable: " + impl->deviceError);
    if (impl->particles == nullptr)
        reset(params, scene);
    if (params.maxSpray > static_cast<std::size_t>(impl->sprayCapacity) ||
        params.nx != impl->params.nx || params.ny != impl->params.ny ||
        params.nz != impl->params.nz || params.gridH != impl->params.gridH) {
        throw std::invalid_argument(
            "CUDA spray/cloud capacity or grid changed; reset the backend");
    }
    if (params.sprayLifetime < 0.0 ||
        !std::isfinite(params.sprayLifetime) ||
        params.dt <= 0.0 || !std::isfinite(params.dt) ||
        params.cflFactor <= 0.0 || !std::isfinite(params.cflFactor) ||
        params.beta < 0.0 || !std::isfinite(params.beta) ||
        params.rho0 <= 0.0 || !std::isfinite(params.rho0) ||
        params.Cr < 0.0 || !std::isfinite(params.Cr) ||
        params.rhoAir <= 0.0 || !std::isfinite(params.rhoAir) ||
        params.cloudLifetime <= 0.0 ||
        !std::isfinite(params.cloudLifetime) ||
        !std::isfinite(params.cloudBuoyancy) ||
        !std::isfinite(params.cloudDamping) || params.cloudDamping < 0.0) {
        throw std::invalid_argument("Invalid CUDA spray simulation parameters");
    }
    impl->params = params;
    impl->scene = scene;

    double dt = params.dt;
    if (impl->maximumSpeedValue > 0.0f) {
        dt = std::min(dt, params.cflFactor * params.re() /
                          impl->maximumSpeedValue);
    }
    DeviceParams deviceParams = makeDeviceParams(
        params, impl->cellsX, impl->cellsY, impl->cellsZ, dt,
        scene.cliffEdgeX());

    impl->injectionClock += dt;
    int columns = 0;
    while (impl->injectionClock >= impl->injectionInterval) {
        ++columns;
        impl->injectionClock -= impl->injectionInterval;
    }
    const int layers = params.dim == 2 ? 1 : params.flowWidthNumber;
    const int injected = std::min(
        columns * layers * params.flowParticleNumber,
        std::max(0, static_cast<int>(impl->capacity) - impl->count));
    if (injected > 0) {
        const int threads = kBlockSize;
        injectParticles<<<(injected + threads - 1) / threads, threads>>>(
            impl->particles, impl->count, injected,
            static_cast<int>(impl->capacity), deviceParams);
        checkLaunch("inject CUDA inlet particles");
        impl->count += injected;
    }

    if (impl->count > 0) {
        const int threads = kBlockSize;
        const int blocks = (impl->count + threads - 1) / threads;
        holdInlet<<<blocks, threads>>>(impl->particles, impl->count, deviceParams);
        checkLaunch("maintain CUDA inlet velocity");

        const std::size_t numberOfCells =
            static_cast<std::size_t>(impl->cellsX) *
            impl->cellsY * impl->cellsZ;
        clearCellHeads<<<(numberOfCells + threads - 1) / threads, threads>>>(
            impl->cellHeads, static_cast<int>(numberOfCells));
        checkLaunch("clear CUDA SPH hash");
        buildSpatialHash<<<blocks, threads>>>(
            impl->particles, impl->count, impl->cellHeads,
            impl->nextParticle, deviceParams);
        checkLaunch("build CUDA SPH hash");
        computeDensityPressure<<<blocks, threads>>>(
            impl->particles, impl->count, impl->cellHeads,
            impl->nextParticle, deviceParams);
        checkLaunch("compute CUDA SPH density and pressure");
        computeAcceleration<<<blocks, threads>>>(
            impl->particles, impl->count, impl->cellHeads,
            impl->nextParticle, deviceParams);
        checkLaunch("compute CUDA SPH acceleration");
        integrateAndCollide<<<blocks, threads>>>(
            impl->particles, impl->count, deviceParams);
        checkLaunch("integrate CUDA water particles");

        checkCuda(cudaMemset(impl->maximumSpeedBits, 0,
                             sizeof(unsigned int)),
                  "clear CUDA maximum speed");
        maximumSpeed<<<blocks, threads>>>(
            impl->particles, impl->count, impl->maximumSpeedBits);
        checkLaunch("reduce CUDA maximum speed");
        unsigned int speedBits = 0;
        checkCuda(cudaMemcpy(&speedBits, impl->maximumSpeedBits,
                             sizeof(speedBits), cudaMemcpyDeviceToHost),
                  "read CUDA maximum speed");
        impl->maximumSpeedValue = std::bit_cast<float>(speedBits);
    }

    if (impl->count > static_cast<int>(params.maxParticles)) {
        // Remove the lowest basin particles above capacity, on the device.
        const int threads = kBlockSize;
        const int blocks = (impl->count + threads - 1) / threads;
        const int excess = impl->count - static_cast<int>(params.maxParticles);
        makeBasinSortKeys<<<blocks, threads>>>(
            impl->particles, impl->count,
            static_cast<float>(scene.cliffEdgeX()), impl->basinKeys,
            impl->basinIndices);
        checkLaunch("prepare CUDA basin capacity keys");
        checkCuda(cub::DeviceRadixSort::SortPairs(
                      impl->basinSortStorage, impl->basinSortStorageBytes,
                      impl->basinKeys, impl->basinKeysSorted,
                      impl->basinIndices, impl->basinIndicesSorted,
                      impl->count),
                  "sort CUDA basin particles by height");
        checkCuda(cudaMemset(impl->keepFlags, 1,
                             static_cast<std::size_t>(impl->count)),
                  "reset CUDA compaction flags");
        markLowestBasinParticles<<<(excess + threads - 1) / threads, threads>>>(
            impl->basinKeysSorted, impl->basinIndicesSorted, excess,
            impl->keepFlags);
        checkLaunch("mark CUDA basin particles over capacity");
        checkCuda(cub::DeviceSelect::Flagged(
                      impl->selectStorage, impl->selectStorageBytes,
                      impl->particles, impl->keepFlags, impl->compacted,
                      impl->selectedCount, impl->count),
                  "compact CUDA water particles");
        checkCuda(cudaMemcpy(&impl->count, impl->selectedCount, sizeof(int),
                             cudaMemcpyDeviceToHost),
                  "read compacted CUDA particle count");
        std::swap(impl->particles, impl->compacted);
    }

    // Runs even with the spray full so that droplets are marked as on the CPU.
    if (impl->count > 0) {
        const int threads = kBlockSize;
        const int blocks = (impl->count + threads - 1) / threads;
        markSprayCandidates<<<blocks, threads>>>(
            impl->particles, impl->count, impl->keepFlags, deviceParams);
        checkLaunch("classify CUDA spray candidates");
        checkCuda(cub::DeviceSelect::Flagged(
                      impl->selectStorage, impl->selectStorageBytes,
                      impl->particles, impl->keepFlags, impl->compacted,
                      impl->selectedCount, impl->count),
                  "select CUDA spray candidates");
        int candidateCount = 0;
        checkCuda(cudaMemcpy(&candidateCount, impl->selectedCount,
                             sizeof(candidateCount), cudaMemcpyDeviceToHost),
                  "read CUDA spray candidate count");
        const int availableSpray = deviceParams.maxSpray - impl->sprayCount;
        const int spawned = std::min(candidateCount, availableSpray);
        if (spawned > 0) {
            const int candidateBlocks = (spawned + threads - 1) / threads;
            appendSprayParticles<<<candidateBlocks, threads>>>(
                impl->compacted, spawned, impl->sprays, impl->sprayCount);
            checkLaunch("create CUDA spray particles");
            impl->sprayCount += spawned;
        }
    }

    if (impl->sprayCount > 0) {
        const int threads = kBlockSize;
        const int blocks = (impl->sprayCount + threads - 1) / threads;
        integrateSpray<<<blocks, threads>>>(
            impl->sprays, impl->sprayCount, impl->cloudVelocityX,
            impl->cloudVelocityY, impl->cloudVelocityZ, deviceParams);
        checkLaunch("integrate CUDA spray particles");
        markSprayToKeep<<<blocks, threads>>>(
            impl->sprays, impl->sprayCount, impl->sprayKeepFlags,
            deviceParams);
        checkLaunch("classify expired CUDA spray particles");
        checkCuda(cub::DeviceSelect::Flagged(
                      impl->spraySelectStorage, impl->spraySelectStorageBytes,
                      impl->sprays, impl->sprayKeepFlags,
                      impl->compactedSprays, impl->selectedCount,
                      impl->sprayCount),
                  "compact CUDA spray particles");
        checkCuda(cudaMemcpy(&impl->sprayCount, impl->selectedCount,
                             sizeof(impl->sprayCount), cudaMemcpyDeviceToHost),
                  "read active CUDA spray count");
        std::swap(impl->sprays, impl->compactedSprays);
    }

    checkCuda(cudaMemset(impl->cloudCells, 0,
                         static_cast<std::size_t>(impl->cloudCellCount) *
                             sizeof(CloudCell)),
              "clear CUDA spray cloud sources");
    if (impl->sprayCount > 0) {
        const int threads = kBlockSize;
        const int blocks = (impl->sprayCount + threads - 1) / threads;
        splatSpray<<<blocks, threads>>>(
            impl->sprays, impl->sprayCount, impl->cloudCells, deviceParams);
        checkLaunch("splat CUDA spray into cloud sources");
    }
    impl->advanceCloud(deviceParams);
}

SimulationView CudaBackend::view(MemorySpace preferredMemorySpace) const {
    if (!available() || impl->particles == nullptr)
        return {};
    SimulationView result;
    if (preferredMemorySpace == MemorySpace::ComputeDevice) {
        if (impl->count > 0) {
            const int blocks =
                (impl->count + kBlockSize - 1) / kBlockSize;
            packWaterView<<<blocks, kBlockSize>>>(
                impl->particles, impl->count, impl->waterPositionView,
                impl->waterVelocityView);
            checkLaunch("pack CUDA water render view");
        }
        if (impl->sprayCount > 0) {
            const int blocks =
                (impl->sprayCount + kBlockSize - 1) / kBlockSize;
            packSprayView<<<blocks, kBlockSize>>>(
                impl->sprays, impl->sprayCount, impl->sprayPositionView);
            checkLaunch("pack CUDA spray render view");
        }
        result.waterPositions = {
            impl->waterPositionView,
            static_cast<std::size_t>(impl->count) * 3,
            MemorySpace::ComputeDevice};
        result.waterVelocities = {
            impl->waterVelocityView,
            static_cast<std::size_t>(impl->count) * 3,
            MemorySpace::ComputeDevice};
        result.sprayPositions = {
            impl->sprayPositionView,
            static_cast<std::size_t>(impl->sprayCount) * 3,
            MemorySpace::ComputeDevice};
    } else {
        std::vector<Particle> hostParticles(
            static_cast<std::size_t>(impl->count));
        if (impl->count > 0) {
            checkCuda(cudaMemcpy(hostParticles.data(), impl->particles,
                                 hostParticles.size() * sizeof(Particle),
                                 cudaMemcpyDeviceToHost),
                      "stage CUDA water view to host");
        }
        impl->stagedPositions.resize(
            static_cast<std::size_t>(impl->count) * 3);
        impl->stagedVelocities.resize(
            static_cast<std::size_t>(impl->count) * 3);
        for (int i = 0; i < impl->count; ++i) {
            const Particle& p = hostParticles[static_cast<std::size_t>(i)];
            const std::size_t offset = static_cast<std::size_t>(i) * 3;
            impl->stagedPositions[offset] = p.x;
            impl->stagedPositions[offset + 1] = p.y;
            impl->stagedPositions[offset + 2] = p.z;
            impl->stagedVelocities[offset] = p.vx;
            impl->stagedVelocities[offset + 1] = p.vy;
            impl->stagedVelocities[offset + 2] = p.vz;
        }
        std::vector<SprayParticle> hostSpray(
            static_cast<std::size_t>(impl->sprayCount));
        if (impl->sprayCount > 0) {
            checkCuda(cudaMemcpy(hostSpray.data(), impl->sprays,
                                 hostSpray.size() * sizeof(SprayParticle),
                                 cudaMemcpyDeviceToHost),
                      "stage CUDA spray view to host");
        }
        impl->stagedSprayPositions.resize(
            static_cast<std::size_t>(impl->sprayCount) * 3);
        for (int i = 0; i < impl->sprayCount; ++i) {
            const SprayParticle& p = hostSpray[static_cast<std::size_t>(i)];
            const std::size_t offset = static_cast<std::size_t>(i) * 3;
            impl->stagedSprayPositions[offset] = p.x;
            impl->stagedSprayPositions[offset + 1] = p.y;
            impl->stagedSprayPositions[offset + 2] = p.z;
        }
        result.waterPositions = {
            impl->stagedPositions.data(), impl->stagedPositions.size(),
            MemorySpace::Host};
        result.waterVelocities = {
            impl->stagedVelocities.data(), impl->stagedVelocities.size(),
            MemorySpace::Host};
        result.sprayPositions = {
            impl->stagedSprayPositions.data(),
            impl->stagedSprayPositions.size(), MemorySpace::Host};
    }

    const int cloudBlocks =
        (impl->cloudCellCount + kBlockSize - 1) / kBlockSize;
    cellCenteredCloudVelocity<<<cloudBlocks, kBlockSize>>>(
        impl->cloudVelocityX, impl->cloudVelocityY, impl->cloudVelocityZ,
        impl->cloudVelocityView, impl->cloudCellCount,
        makeDeviceParams(impl->params, impl->cellsX, impl->cellsY,
                         impl->cellsZ, impl->params.dt,
                         impl->scene.cliffEdgeX()));
    checkLaunch("prepare CUDA cloud velocity view");
    std::vector<double> hostCloudDensity(
        static_cast<std::size_t>(impl->cloudCellCount));
    checkCuda(cudaMemcpy(hostCloudDensity.data(), impl->cloudDensity,
                         hostCloudDensity.size() * sizeof(double),
                         cudaMemcpyDeviceToHost),
              "stage CUDA cloud density view to host");
    impl->stagedCloudDensity.resize(hostCloudDensity.size());
    for (std::size_t i = 0; i < hostCloudDensity.size(); ++i)
        impl->stagedCloudDensity[i] =
            static_cast<float>(hostCloudDensity[i]);

    result.cloudDensity = {impl->stagedCloudDensity.data(),
                           impl->stagedCloudDensity.size(), MemorySpace::Host};
    if (preferredMemorySpace == MemorySpace::ComputeDevice) {
        result.cloudVelocity = {
            impl->cloudVelocityView, hostCloudDensity.size() * 3,
            MemorySpace::ComputeDevice};
    } else {
        impl->stagedCloudVelocity.resize(hostCloudDensity.size() * 3);
        checkCuda(cudaMemcpy(impl->stagedCloudVelocity.data(),
                             impl->cloudVelocityView,
                             impl->stagedCloudVelocity.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  "stage CUDA cloud velocity view to host");
        result.cloudVelocity = {
            impl->stagedCloudVelocity.data(),
            impl->stagedCloudVelocity.size(), MemorySpace::Host};
    }
    result.waterCount = static_cast<std::size_t>(impl->count);
    result.sprayCount = static_cast<std::size_t>(impl->sprayCount);
    result.cloudNx = impl->params.nx;
    result.cloudNy = impl->params.ny;
    result.cloudNz = impl->params.nz;
    result.cloudSpacing = impl->params.gridH;
    return result;
}

std::vector<SceneCollisionResult> queryDeviceSceneCollisions(
    const std::vector<SceneCollisionQuery>& queries) {
    std::vector<SceneCollisionResult> results(queries.size());
    if (queries.empty())
        return results;
    const int count = static_cast<int>(queries.size());
    std::vector<DeviceSceneQuery> hostQueries(queries.size());
    const auto toFloat3 = [](const Vec3& value) {
        return make_float3(static_cast<float>(value.x()),
                           static_cast<float>(value.y()),
                           static_cast<float>(value.z()));
    };
    for (std::size_t i = 0; i < queries.size(); ++i)
        hostQueries[i] = {toFloat3(queries[i].from), toFloat3(queries[i].to)};

    DeviceSceneQuery* deviceQueries = nullptr;
    DeviceSceneResult* deviceResults = nullptr;
    std::vector<DeviceSceneResult> hostResults(queries.size());
    try {
        checkCuda(cudaMalloc(&deviceQueries,
                             hostQueries.size() * sizeof(DeviceSceneQuery)),
                  "Allocate scene queries");
        checkCuda(cudaMalloc(&deviceResults,
                             hostResults.size() * sizeof(DeviceSceneResult)),
                  "Allocate scene query results");
        checkCuda(cudaMemcpy(deviceQueries, hostQueries.data(),
                             hostQueries.size() * sizeof(DeviceSceneQuery),
                             cudaMemcpyHostToDevice),
                  "Upload scene queries");
        querySceneCollisions<<<(count + kBlockSize - 1) / kBlockSize,
                               kBlockSize>>>(deviceQueries, deviceResults,
                                             count, DeviceParams{});
        checkLaunch("Query scene collisions");
        checkCuda(cudaMemcpy(hostResults.data(), deviceResults,
                             hostResults.size() * sizeof(DeviceSceneResult),
                             cudaMemcpyDeviceToHost),
                  "Download scene query results");
    } catch (...) {
        cudaFree(deviceQueries);
        cudaFree(deviceResults);
        throw;
    }
    checkCuda(cudaFree(deviceQueries), "Free scene queries");
    checkCuda(cudaFree(deviceResults), "Free scene query results");

    for (std::size_t i = 0; i < results.size(); ++i) {
        const DeviceSceneResult& device = hostResults[i];
        results[i].signedDistance = device.signedDistance;
        results[i].hit = device.hit != 0;
        results[i].closest = Vec3{device.closest.x, device.closest.y,
                                  device.closest.z};
        results[i].normal = Vec3{device.normal.x, device.normal.y,
                                 device.normal.z};
    }
    return results;
}
