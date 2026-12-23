#include "sim/Types.h"

#include <cmath>
#include <stdexcept>

double& Vec3::x() { return values[0]; }
double& Vec3::y() { return values[1]; }
double& Vec3::z() { return values[2]; }
const double& Vec3::x() const { return values[0]; }
const double& Vec3::y() const { return values[1]; }
const double& Vec3::z() const { return values[2]; }
double Vec3::norm() const { return std::sqrt(::dot(*this, *this)); }
double Vec3::dot(const Vec3& other) const { return ::dot(*this, other); }
Vec3 Vec3::normalized() const {
    const double length = norm();
    return length > 0.0 ? *this * (1.0 / length) : Vec3{};
}

double& Vec3::operator[](int index) {
    if (index == 0) return values[0];
    if (index == 1) return values[1];
    if (index == 2) return values[2];
    throw std::out_of_range("Vec3 index");
}

const double& Vec3::operator[](int index) const {
    if (index == 0) return values[0];
    if (index == 1) return values[1];
    if (index == 2) return values[2];
    throw std::out_of_range("Vec3 index");
}

Vec3 operator+(const Vec3& a, const Vec3& b) {
    return {a.x() + b.x(), a.y() + b.y(), a.z() + b.z()};
}

Vec3 operator-(const Vec3& a) {
    return {-a.x(), -a.y(), -a.z()};
}

Vec3 operator-(const Vec3& a, const Vec3& b) {
    return {a.x() - b.x(), a.y() - b.y(), a.z() - b.z()};
}

Vec3 operator*(const Vec3& a, double scalar) {
    return {a.x() * scalar, a.y() * scalar, a.z() * scalar};
}

Vec3 operator*(double scalar, const Vec3& a) {
    return a * scalar;
}

Vec3 operator/(const Vec3& a, double scalar) {
    return {a.x() / scalar, a.y() / scalar, a.z() / scalar};
}

Vec3 operator/(const Vec3& a, const Vec3& b) {
    return {a.x() / b.x(), a.y() / b.y(), a.z() / b.z()};
}

Vec3& operator+=(Vec3& a, const Vec3& b) {
    a = a + b;
    return a;
}

Vec3& operator-=(Vec3& a, const Vec3& b) {
    a = a - b;
    return a;
}

Vec3& operator*=(Vec3& a, double scalar) {
    a = a * scalar;
    return a;
}

double dot(const Vec3& a, const Vec3& b) {
    return a.x() * b.x() + a.y() * b.y() + a.z() * b.z();
}

double norm(const Vec3& v) {
    return std::sqrt(dot(v, v));
}
