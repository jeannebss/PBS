#pragma once

#include "sim/SceneGeometry.h"
#include "sim/Types.h"

#include <cstddef>

struct Params {
    double dt = 0.002;
    int dim = 3;

    double rho0 = 1000.0;
    double gasK = 1000.0;
    double nu = 0.05;
    double spacing = 0.05;
    double cflFactor = 0.4;
    double re() const { return 2.0 * spacing; }
    double mass() const {
        return rho0 * (dim == 2 ? spacing * spacing : spacing * spacing * spacing);
    }

    // Inlet sits half a particle spacing above the cliff top, so raising
    // SceneGeometry::kCliffTopY raises the source with the cliff.
    Vec3 flowPos{0.025, SceneGeometry::kCliffTopY + 0.025, 0.55};
    Vec3 flowVelocity{1.0, 0.0, 0.0};
    // One column of flowParticleNumber (y) by flowWidthNumber (z) particles
    // every flowColumnGap spacings: 8 x 10 x 1 m/s / 0.05 m = 1600 particles/s.
    int flowParticleNumber = 8;
    int flowWidthNumber = 10;
    double flowInletLength = 0.076;
    double flowColumnGap = 1.0;
    double flowPrefillLength = 0.95;
    std::size_t maxParticles = 20000;

    double alphaSur = 0.79;
    double alphaIso = 0.45;
    double rhoSur() const { return alphaSur * rho0; }
    double rhoIso() const { return alphaIso * rho0; }

    Vec3 boxMin{0.0, 0.0, 0.0};
    Vec3 boxMax{4.0, 6.0, 1.6};
    double wallDamping = 0.5;

    double Cr = 0.5;
    double rhoAir = 1.2;
    double sprayLifetime = 1.0;
    std::size_t maxSpray = 20000;

    // Cloud density is normalised to [0, 1]: a cell holding n spray droplets
    // is raised to at least min(1, beta * n), so 1 / beta droplets saturate it.
    double beta = 0.5;
    int nx = 40;
    int ny = 80;
    int nz = 16;
    double gridH = 0.1;
    double cloudBuoyancy = 4.0;  // upward acceleration (m/s^2) at density 1
    double cloudDamping = 2.0;   // air velocity decay rate (1/s)
    double cloudLifetime = 3.0;
    // Display only, not used by the backends: a cell's opacity is
    // 1 - exp(-cloudExtinction * density * gridH), times cloudOpacity.
    double cloudExtinction = 6.0;
    double cloudOpacity = 0.04;

    Vec3 gravity{0.0, -9.81, 0.0};
};
