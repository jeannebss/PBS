#pragma once
#include <Eigen/Dense>
#include <vector>
#include <cmath>


double Wd(Eigen::Vector3d r, double h) {
	return (r.norm() < h) ? 315 / (64 * M_PI * std::pow(h, 9)) * std::pow(h * h - r.squaredNorm(), 3) : 0;
} 

Eigen::Vector3d DW(Eigen::Vector3d r, double h) {
	if (r.norm() == 1e-9)
		return Eigen::Vector3d::Zero();
	return (r.norm() < h) ? -45 / (M_PI * std::pow(h, 6)) * std::pow(h - r.norm(), 2) * r / r.norm() : Eigen::Vector3d::Zero();
} 

double D2Wv(Eigen::Vector3d r, double h) {
	return (r.norm() < h) ? 45 / (M_PI * std::pow(h, 6)) * (h - r.norm()) : 0;
}