#pragma once
#include <Eigen/Dense>
#include <vector>

struct Params {
    double dt = 0.002;
    int dim = 3;

    // water
    double rho0   = 1000.0;
    double gasK   = 1000.0;
    double nu     = 0.05;
    double spacing = 0.05;
    double re()   const { return 2.0 * spacing; }
    double mass() const { return rho0 * (dim == 2 ? spacing * spacing : spacing * spacing * spacing); }

    // injection flow
    Eigen::Vector3d flowPos{0.025, 3.025, 0.55};
    Eigen::Vector3d flowVelocity{1, 0.0, 0.0};
    int flowParticleNumber = 5;
    int flowWidthNumber = 10;
    double flowInletLength = 0.076;
    double flowColumnGap = 1.5;
    double flowPrefillLength = 0.95;
    size_t maxParticles = 20000;

    double alphaSur = 0.79;
    double alphaIso = 0.45;
    double rhoSur()   const { return alphaSur * rho0; }
    double rhoIso()   const { return alphaIso * rho0; }

    Eigen::Vector3d boxMin{0.0, 0.0, 0.0};
    Eigen::Vector3d boxMax{4.0, 4.0, 1.6};
    double wallDamping = 0.5;

    //spray
    double Cr = 0.5;
    double rhoAir = 1.2;
    double sprayLifetime = 1.0;
    size_t maxSpray = 20000;

    // cloud
    double beta = 500.0;
    int nx = 40, ny = 40, nz = 16;
    double gridH = 0.1;
    double cloudBuoyancy = 0.002;
    double cloudLifetime = 3.0;

    Eigen::Vector3d gravity{0, -9.81, 0};
};
