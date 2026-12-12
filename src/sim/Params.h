#pragma once

#include <cmath>

#include "sim/HostDevice.h"

namespace waterfall {

// Plain 3-component vector, POD so it can be passed to kernels by value.
struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

// All simulation parameters. Plain POD (floats only) so values can be handed
// to CUDA kernels by value.
struct Params {
    float dt = 0.002f;
    int dim = 2;
    float rho0 = 1000.0f;
    float gasK = 1000.0f;
    float nu = 0.05f;
    float spacing = 0.05f;

    WF_HOST_DEVICE float re() const { return 2.0f * spacing; }
    WF_HOST_DEVICE float mass() const { return rho0 * spacing * spacing; }

    Vec3f flowPos{0.025f, 3.025f, 0.0f};
    Vec3f flowVelocity{1.0f, 0.0f, 0.0f};
    int flowParticleNumber = 5;
    float flowInletLength = 0.076f;
    float flowColumnGap = 1.5f;
    float flowPrefillLength = 0.95f;
    int maxParticles = 300;

    float alphaSur = 0.79f;
    float alphaIso = 0.45f;
    WF_HOST_DEVICE float rhoSur() const { return alphaSur * rho0; }
    WF_HOST_DEVICE float rhoIso() const { return alphaIso * rho0; }

    Vec3f boxMin{0.0f, 0.0f, 0.0f};
    Vec3f boxMax{4.0f, 4.0f, 4.0f};
    float wallDamping = 0.5f;

    float Cr = 0.5f;
    float rhoAir = 1.2f;
    float sprayLifetime = 1.0f;
    float beta = 500.0f;

    int nx = 40;
    int ny = 40;
    int nz = 1;
    float gridH = 0.1f;
    float cloudBuoyancy = 0.002f;
    float cloudLifetime = 3.0f;

    Vec3f gravity{0.0f, -9.81f, 0.0f};
};

// Precomputed kernel constants for the SPH Wendland-ish smoothing kernels
// (computed once per step on the host, all in float).
struct SphKernelConsts {
    float h = 0.0f;
    float h2 = 0.0f;
    float mass = 0.0f;
    float cWd = 0.0f;
    float cDWp = 0.0f;
    float cDWv = 0.0f;
};

// 2D coefficients (project is 2D); a 3D variant is kept for completeness.
inline SphKernelConsts makeSphKernelConsts(const Params& P) {
    const float h = P.re();
    const float h2 = h * h;
    const float h3 = h2 * h;
    const float h4 = h3 * h;
    const float h5 = h4 * h;
    const float h8 = h4 * h4;
    const float h9 = h8 * h;
    SphKernelConsts c;
    c.h = h;
    c.h2 = h2;
    c.mass = P.mass();
    if (P.dim == 2) {
        c.cWd = 4.0f / (static_cast<float>(M_PI) * h8);
        c.cDWp = -30.0f / (static_cast<float>(M_PI) * h5);
        c.cDWv = 40.0f / (static_cast<float>(M_PI) * h5);
    } else {
        c.cWd = 315.0f / (64.0f * static_cast<float>(M_PI) * h9);
        c.cDWp = -45.0f / (static_cast<float>(M_PI) * h5 * h);
        c.cDWv = 45.0f / (static_cast<float>(M_PI) * h5 * h);
    }
    return c;
}

} // namespace waterfall
