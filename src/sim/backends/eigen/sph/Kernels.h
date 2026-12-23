#pragma once
#include "sim/Types.h"
#include <numbers>
#include <cmath>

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
	double Wd(const Vec3& r) const {
		return (r.norm() < h) ? cWd * std::pow(h * h - dot(r, r), 3) : 0;
	}

	//pressure force
	Vec3 DWp(const Vec3& r) const {
		double rn = r.norm();
		if (rn < 1e-9 || rn >= h)
			return Vec3{};
		return cDWp * (h - rn) * (h - rn) * r / rn;
	}

	//viscosity force
	double DWv(const Vec3& r) const {
		return (r.norm() < h) ? cDWv * (h - r.norm()) : 0;
	}
};
