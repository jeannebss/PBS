#pragma once

// The single definition of the default scene's collision geometry: its
// dimensions, signed-distance function and collision queries. Both backends
// compile these same functions: the CPU scene (sim/Scene.cpp) instantiates
// them with double, the CUDA backend with float in device code. Plain scalar
// constants and arrays only, so the code is valid C++ and CUDA.

#include "sim/HostDevice.h"

#include <math.h>

namespace SceneGeometry {

inline constexpr double kCliffEdgeX = 1.0;
inline constexpr double kCliffTopY = 4.5; // also sets the inlet height (Params::flowPos)
inline constexpr double kBasinFloorY = 0.2;
inline constexpr double kRockCenterX = 2.2;
inline constexpr double kRockCenterY = 0.55;
inline constexpr double kRockRadiusX = 0.45;
inline constexpr double kRockRadiusY = 0.35;
inline constexpr double kMinX = 0.0;
inline constexpr double kMaxX = 4.0;
inline constexpr double kMinY = 0.0;
inline constexpr double kMaxY = kCliffTopY + 10.f;
inline constexpr double kMinZ = 0.0;
inline constexpr double kMaxZ = 1.6;

// Finite-difference step for normals and maximum spacing of swept samples.
inline constexpr double kGradientEpsilon = 1e-4;
inline constexpr double kSegmentSampleSpacing = 0.05;

namespace detail {
WATERFALL_HD inline float sqrtOf(float value) { return sqrtf(value); }
WATERFALL_HD inline double sqrtOf(double value) { return sqrt(value); }
WATERFALL_HD inline float hypotOf(float a, float b) { return hypotf(a, b); }
WATERFALL_HD inline double hypotOf(double a, double b) { return hypot(a, b); }
WATERFALL_HD inline float ceilOf(float value) { return ceilf(value); }
WATERFALL_HD inline double ceilOf(double value) { return ceil(value); }
// Same selection rules as std::min / std::max.
template <typename T>
WATERFALL_HD inline T minOf(T a, T b) { return b < a ? b : a; }
template <typename T>
WATERFALL_HD inline T maxOf(T a, T b) { return a < b ? b : a; }
} // namespace detail

// Signed distance to the closed terrain side profile in the x/y plane:
// basin floor, cliff face and cliff top, as one polygon.
template <typename T>
WATERFALL_HD inline T terrainProfileDistance(T px, T py) {
    constexpr int kVertexCount = 6;
    const T profileX[kVertexCount] = {
        T(kMinX), T(kMaxX), T(kMaxX), T(kCliffEdgeX), T(kCliffEdgeX), T(kMinX)};
    const T profileY[kVertexCount] = {
        T(kMinY), T(kMinY), T(kBasinFloorY), T(kBasinFloorY), T(kCliffTopY),
        T(kCliffTopY)};

    T distanceSquared = T(0);
    bool inside = false;
    for (int i = 0, j = kVertexCount - 1; i < kVertexCount; j = i++) {
        const T ax = profileX[j];
        const T ay = profileY[j];
        const T bx = profileX[i];
        const T by = profileY[i];
        const T edgeX = bx - ax;
        const T edgeY = by - ay;
        const T lengthSquared = edgeX * edgeX + edgeY * edgeY;
        const T t = detail::minOf(
            detail::maxOf(((px - ax) * edgeX + (py - ay) * edgeY) /
                              lengthSquared,
                          T(0)),
            T(1));
        const T deltaX = px - (ax + edgeX * t);
        const T deltaY = py - (ay + edgeY * t);
        const T edgeDistanceSquared = deltaX * deltaX + deltaY * deltaY;
        distanceSquared = i == 0 ? edgeDistanceSquared
                                 : detail::minOf(distanceSquared,
                                                 edgeDistanceSquared);

        if ((ay > py) != (by > py) &&
            px < (bx - ax) * (py - ay) / (by - ay) + ax)
            inside = !inside;
    }

    const T distance = detail::sqrtOf(distanceSquared);
    return inside ? -distance : distance;
}

// Signed distance to the elliptical rock profile in the x/y plane.
template <typename T>
WATERFALL_HD inline T rockProfileDistance(T px, T py) {
    const T dx = (px - T(kRockCenterX)) / T(kRockRadiusX);
    const T dy = (py - T(kRockCenterY)) / T(kRockRadiusY);
    return (detail::sqrtOf(dx * dx + dy * dy) - T(1)) *
           detail::minOf(T(kRockRadiusX), T(kRockRadiusY));
}

// Extrudes a profile distance across the finite scene depth [kMinZ, kMaxZ].
template <typename T>
WATERFALL_HD inline T extrudedDistance(T profileDistance, T z) {
    const T depthDistance = detail::maxOf(T(kMinZ) - z, z - T(kMaxZ));
    const T outsideProfile = detail::maxOf(profileDistance, T(0));
    const T outsideDepth = detail::maxOf(depthDistance, T(0));
    const T outside = detail::hypotOf(outsideProfile, outsideDepth);
    const T inside =
        detail::minOf(detail::maxOf(profileDistance, depthDistance), T(0));
    return outside + inside;
}

// Scene signed distance: negative inside terrain or rock, positive in air.
template <typename T>
WATERFALL_HD inline T signedDistance(T x, T y, T z) {
    return detail::minOf(extrudedDistance(terrainProfileDistance(x, y), z),
                         extrudedDistance(rockProfileDistance(x, y), z));
}

// If `point` is inside a solid, writes the projected surface point and the
// outward unit normal and returns true. Leaves the outputs untouched otherwise.
template <typename T>
WATERFALL_HD inline bool insideSolid(const T point[3], T closest[3],
                                     T normal[3]) {
    const T x = point[0];
    const T y = point[1];
    const T z = point[2];
    const T distance = signedDistance(x, y, z);
    if (distance >= T(0))
        return false;

    const T epsilon = T(kGradientEpsilon);
    const T gradient[3] = {
        (signedDistance(x + epsilon, y, z) - signedDistance(x - epsilon, y, z)) /
            (T(2) * epsilon),
        (signedDistance(x, y + epsilon, z) - signedDistance(x, y - epsilon, z)) /
            (T(2) * epsilon),
        (signedDistance(x, y, z + epsilon) - signedDistance(x, y, z - epsilon)) /
            (T(2) * epsilon),
    };
    const T gradientLength =
        detail::sqrtOf(gradient[0] * gradient[0] + gradient[1] * gradient[1] +
                       gradient[2] * gradient[2]);
    if (gradientLength > T(1e-12)) {
        const T inverseLength = T(1) / gradientLength;
        for (int axis = 0; axis < 3; ++axis)
            normal[axis] = gradient[axis] * inverseLength;
    } else {
        normal[0] = T(0);
        normal[1] = T(1);
        normal[2] = T(0);
    }
    for (int axis = 0; axis < 3; ++axis)
        closest[axis] = point[axis] - normal[axis] * distance;
    return true;
}

// Swept collision of the segment from -> to, reported like insideSolid:
// samples the segment at most kSegmentSampleSpacing apart, refines the first
// solid crossing by bisection and keeps the rest of the motion along the
// surface there. A segment that starts inside a solid reports its end, since
// the rock distance is not exact and a projected particle can stay just inside
// the rock. Both rules let a particle on a surface slide along it: stopping it
// at the crossing, which is its start, would hold it while its velocity grows.
template <typename T>
WATERFALL_HD inline bool segmentIntersectsSolid(const T from[3], const T to[3],
                                                T closest[3], T normal[3]) {
    const T delta[3] = {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
    const T length = detail::sqrtOf(delta[0] * delta[0] + delta[1] * delta[1] +
                                    delta[2] * delta[2]);
    const T startDistance = signedDistance(from[0], from[1], from[2]);
    if (startDistance < T(0))
        return insideSolid(to, closest, normal);
    if (startDistance >= length)
        return false;

    T ignoredClosest[3];
    T ignoredNormal[3];
    const int samples = detail::maxOf(
        32, static_cast<int>(
                detail::ceilOf(length / T(kSegmentSampleSpacing))));
    T previousT = T(0);
    for (int sample = 1; sample <= samples; ++sample) {
        const T t = static_cast<T>(sample) / samples;
        const T point[3] = {from[0] + delta[0] * t, from[1] + delta[1] * t,
                            from[2] + delta[2] * t};
        if (!insideSolid(point, ignoredClosest, ignoredNormal)) {
            previousT = t;
            continue;
        }

        T outsideT = previousT;
        T insideT = t;
        for (int iteration = 0; iteration < 20; ++iteration) {
            const T midpointT = (outsideT + insideT) * T(0.5);
            const T midpoint[3] = {from[0] + delta[0] * midpointT,
                                   from[1] + delta[1] * midpointT,
                                   from[2] + delta[2] * midpointT};
            if (insideSolid(midpoint, ignoredClosest, ignoredNormal))
                insideT = midpointT;
            else
                outsideT = midpointT;
        }
        const T inside[3] = {from[0] + delta[0] * insideT,
                             from[1] + delta[1] * insideT,
                             from[2] + delta[2] * insideT};
        insideSolid(inside, closest, normal);

        // Slide: remove the normal part of the motion left after the
        // crossing. A slid point inside a solid, in a concave corner, is
        // reported as its projection instead.
        const T rest[3] = {to[0] - closest[0], to[1] - closest[1],
                           to[2] - closest[2]};
        const T restNormal = rest[0] * normal[0] + rest[1] * normal[1] +
                             rest[2] * normal[2];
        const T slid[3] = {closest[0] + rest[0] - restNormal * normal[0],
                           closest[1] + rest[1] - restNormal * normal[1],
                           closest[2] + rest[2] - restNormal * normal[2]};
        if (!insideSolid(slid, closest, normal)) {
            for (int axis = 0; axis < 3; ++axis)
                closest[axis] = slid[axis];
        }
        return true;
    }
    return false;
}

} // namespace SceneGeometry
