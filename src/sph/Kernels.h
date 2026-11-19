#pragma once
#define _USE_MATH_DEFINES
#include <cmath>
#include <Eigen/Dense>

struct Kernel {
	double h;
	double cWd, cDWp, cDWv;

	Kernel(double h, int dim) : h(h) {
		if (dim == 2) {
			cWd  = 4 / (M_PI * std::pow(h, 8));
			cDWp = -30 / (M_PI * std::pow(h, 5));
			cDWv = 40 / (M_PI * std::pow(h, 5));
		} else {
			cWd  = 315 / (64 * M_PI * std::pow(h, 9));
			cDWp = -45 / (M_PI * std::pow(h, 6));
			cDWv = 45 / (M_PI * std::pow(h, 6));
		}
	}

	//density
	double Wd(const Eigen::Vector3d& r) const {
		return (r.norm() < h) ? cWd * std::pow(h * h - r.squaredNorm(), 3) : 0;
	}

	//pressure force
	Eigen::Vector3d DWp(const Eigen::Vector3d& r) const {
		if (r.norm() < 1e-9)
			return Eigen::Vector3d::Zero();
		return (r.norm() < h) ? cDWp * std::pow(h - r.norm(), 2) * r / r.norm() : Eigen::Vector3d::Zero();
	}

	//viscosity force
	double DWv(const Eigen::Vector3d& r) const {
		return (r.norm() < h) ? cDWv * (h - r.norm()) : 0;
	}
};
