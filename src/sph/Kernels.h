#pragma once
#include <numbers>
#include <cmath>
#include <Eigen/Dense>

struct Kernel {
	double h;
	double cWd, cDWp, cDWv;

	Kernel(double h, int dim) : h(h) {
		double pi = std::numbers::pi;
		if (dim == 2) {
			cWd  = 4 / ( pi * std::pow(h, 8));
			cDWp = -30 / (pi * std::pow(h, 5));
			cDWv = 40 / (pi * std::pow(h, 5));
		} else {
			cWd  = 315 / (64 * pi * std::pow(h, 9));
			cDWp = -45 / (pi * std::pow(h, 6));
			cDWv = 45 / (pi * std::pow(h, 6));
		}
	}

	//density
	double Wd(const Eigen::Vector3d& r) const {
		return (r.norm() < h) ? cWd * std::pow(h * h - r.squaredNorm(), 3) : 0;
	}

	//pressure force
	Eigen::Vector3d DWp(const Eigen::Vector3d& r) const {
		double rn = r.norm();
		if (rn < 1e-9 || rn >= h)
			return Eigen::Vector3d::Zero();
		return cDWp * (h - rn) * (h - rn) * r / rn;
	}

	//viscosity force
	double DWv(const Eigen::Vector3d& r) const {
		return (r.norm() < h) ? cDWv * (h - r.norm()) : 0;
	}
};
