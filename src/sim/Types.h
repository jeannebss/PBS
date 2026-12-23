#pragma once

#include <cstddef>

struct Vec3 {
    double values[3] = {0.0, 0.0, 0.0};

    Vec3() = default;
    Vec3(double xValue, double yValue, double zValue)
        : values{xValue, yValue, zValue} {}

    double& x();
    double& y();
    double& z();
    const double& x() const;
    const double& y() const;
    const double& z() const;
    double norm() const;
    double dot(const Vec3& other) const;
    Vec3 normalized() const;

    double& operator[](int index);
    const double& operator[](int index) const;
};

Vec3 operator+(const Vec3& a, const Vec3& b);
Vec3 operator-(const Vec3& a);
Vec3 operator-(const Vec3& a, const Vec3& b);
Vec3 operator*(const Vec3& a, double scalar);
Vec3 operator*(double scalar, const Vec3& a);
Vec3 operator/(const Vec3& a, double scalar);
Vec3 operator/(const Vec3& a, const Vec3& b);
Vec3& operator+=(Vec3& a, const Vec3& b);
Vec3& operator-=(Vec3& a, const Vec3& b);
Vec3& operator*=(Vec3& a, double scalar);
double dot(const Vec3& a, const Vec3& b);
double norm(const Vec3& v);

enum class MemorySpace {
    Host,
    ComputeDevice,
};

struct FloatArrayView {
    // Borrowed until the next step/reset; host must not dereference ComputeDevice.
    const float* data = nullptr;
    std::size_t length = 0;
    MemorySpace memorySpace = MemorySpace::Host;
};

struct SimulationView {
    FloatArrayView waterPositions;
    FloatArrayView waterVelocities;
    FloatArrayView sprayPositions;
    FloatArrayView cloudDensity;
    FloatArrayView cloudVelocity;

    std::size_t waterCount = 0;
    std::size_t sprayCount = 0;
    int cloudNx = 0;
    int cloudNy = 0;
    int cloudNz = 0;
    double cloudSpacing = 0.0;
};
