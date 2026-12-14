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
    int flowParticleNumber = 5;
    int flowWidthNumber = 10;
    double flowInletLength = 0.076;
    double flowColumnGap = 1.5;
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

    double beta = 500.0;
    int nx = 40;
    int ny = 80;
    int nz = 16;
    double gridH = 0.1;
    double cloudBuoyancy = 0.002;
    double cloudLifetime = 3.0;
    // Display only, not used by the backends: multiplies the opacity of the
    // rendered cloud cells (1 = full density-derived opacity).
    double cloudOpacity = 0.5;

    Vec3 gravity{0.0, -9.81, 0.0};
};
