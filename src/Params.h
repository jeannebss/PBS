#pragma once
#include <Eigen/Dense>
#include <vector>

struct Params {
    double dt = 0.002;
    int dim = 2;

    // water
    double rho0   = 1000.0;
    double gasK   = 1000.0;
    double nu     = 0.01;
    double spacing = 0.05;
    double re()   const { return 2.0 * spacing; }
    double mass() const { return rho0 * (dim == 2 ? spacing * spacing : spacing * spacing * spacing); }

    double alphaSur = 0.79;
    double alphaIso = 0.45;

    //spray
    double Cr = 0.5;
    double rhoAir = 1.2;
    double sprayLifetime = 1.0;

    // cloud
    double beta = 500.0;
    int nx = 40, ny = 40, nz = 1;
    double gridH = 0.1;

    Eigen::Vector3d gravity{0, -9.81, 0};
};