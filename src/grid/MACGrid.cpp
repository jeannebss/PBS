#include "grid/MACGrid.h"

#include <cmath>

#include <Eigen/IterativeLinearSolvers>

// The grid layout, the cell types and the order of the steps are described in
// MACGrid.h. The exercise pbs26/3_fluid (solution/FluidSim.cpp, FluidApp.h)
// has 2D versions of the advection, the pressure solve and the correction,
// useful for comparison.
//
// Face loops. Several steps loop over the faces of one velocity array with
// the same pattern: (di, dj, dk) is one step along that array's axis, and
// face (i, j, k) lies between the cell "low" = (i-di, j-dj, k-dk) and the
// cell "high" = (i, j, k). cellType() also answers for cells one step outside
// the grid, so the faces on the domain sides need no special case.

namespace {
// Where entry (i, j, k) of each array sits, in cells:
// world position = ((i, j, k) + offset) * h. See the layout in MACGrid.h.
const Eigen::Vector3d kOffsetX(0.0, 0.5, 0.5);    // m_x faces
const Eigen::Vector3d kOffsetY(0.5, 0.0, 0.5);    // m_y faces
const Eigen::Vector3d kOffsetZ(0.5, 0.5, 0.0);    // m_z faces
const Eigen::Vector3d kOffsetCell(0.5, 0.5, 0.5); // cell centres
} // namespace

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

MACGrid::MACGrid(const Params &P)
    : n_x(P.nx), n_y(P.ny), n_z(P.nz), m_cellSize(P.gridH), m_x(n_x + 1, n_y, n_z), m_y(n_x, n_y + 1, n_z),
      m_z(n_x, n_y, n_z + 1), m_xNew(m_x), m_yNew(m_y), m_zNew(m_z), m_density(n_x, n_y, n_z), m_densityNew(m_density),
      m_pressure(n_x, n_y, n_z), m_divergence(n_x, n_y, n_z), m_solid(n_x, n_y, n_z, 0), m_sprayCount(n_x, n_y, n_z, 0),
      m_spraySum(n_x, n_y, n_z, Eigen::Vector3d::Zero()) {
}

void MACGrid::setSolids(const std::function<double(const Eigen::Vector3d &)> &sdf) {
    // A cell is solid when its centre is inside the terrain. Coarse (a rock
    // edge snaps to whole cells) but simple, and enough at this resolution.
    for (int k = 0; k < n_z; ++k)
        for (int j = 0; j < n_y; ++j)
            for (int i = 0; i < n_x; ++i) {
                m_solid(i, j, k) = sdf(cellCenter(i, j, k)) < 0.0;
                // Cloud caught in a cell that just became solid would never
                // move again, so remove it.
                if (m_solid(i, j, k))
                    m_density(i, j, k) = 0.0;
            }
    enforceBoundaries();
}

void MACGrid::clearSources() {
    m_sprayCount.fill(0);
    m_spraySum.fill(Eigen::Vector3d::Zero());
}

void MACGrid::splatSpray(const SprayParticles &s) {
    // Counts the droplets in each cell (n(x) in Eq. 20) and sums their
    // velocities; applySources() turns both into density and velocity. Each
    // droplet goes entirely to the cell that contains it, with no spreading
    // over neighbours.
    //
    // Droplets outside the grid are skipped: they can leave the domain before
    // the spray module removes them. The test is written as !(inside) so that
    // a NaN position is skipped too. A droplet exactly on the far side
    // (x == nx*h) also counts as outside, which loses at most a rare droplet.
    // Inside, g >= 0, so the int cast is the same as floor.
    // In 2D the droplets sit at z = h/2, so k is always 0.

    for (size_t d = 0; d < s.size(); d++) {
        const Eigen::Vector3d g = s.x[d] / m_cellSize;

        if (!(g.x() >= 0.0 && g.x() < n_x && g.y() >= 0.0 && g.y() < n_y && g.z() >= 0.0 && g.z() < n_z))
            continue;

        int i = static_cast<int>(g.x());
        int j = static_cast<int>(g.y());
        int k = static_cast<int>(g.z());

        m_sprayCount(i, j, k) += 1;
        m_spraySum(i, j, k) += s.v[d];
    }
}

Eigen::Vector3d MACGrid::sampleVelocity(const Eigen::Vector3d &x) const {
    // Each component comes from its own array, which sits at its own offset.
    return Eigen::Vector3d(sample(m_x, kOffsetX, x), sample(m_y, kOffsetY, x), sample(m_z, kOffsetZ, x));
}

void MACGrid::step(const Params &P) {
    const double dt = P.dt;
    applySources(P);     // 1. u0 and new cloud from the spray (Eq. 20)
    addForces(P);        // 2. u1 = u0 + f dt (buoyancy)
    advectVelocity(dt);  // 3. u2(x) = u1(x - u1 dt)
    diffuseVelocity(dt); // 4. (I - nu dt Laplacian) u3 = u2   (empty for now)
    enforceBoundaries(); //    no flow through walls before projecting
    project(P);          // 5-6. pressure solve and correction: div u4 = 0
    advectDensity(P);    // the cloud rides on the divergence-free velocity
}

const std::vector<double> &MACGrid::density() const {
    return m_density.data;
}

// ---------------------------------------------------------------------------
// Solver steps
// ---------------------------------------------------------------------------

void MACGrid::applySources(const Params &P) {
    // Step 1, Eq. 20: the cloud density is Dc(x) = beta * n(x), with
    // n(x) = m_sprayCount, and u0 is the velocity of the droplets. Solid cells
    // and wall faces are skipped.
    //
    // How the spray blends into the grid is still to be agreed with Adrien
    // (docs/TODO.md, "decide how spray velocity blends into the grid
    // velocity"). The two choices made for now are explained below.

    // Density: max(current, beta * n) per cell. Assigning beta * n would erase
    // the cloud that has drifted away from the spray. The alternative,
    // += beta * n * dt, lets the cloud build up over time, and only the fading
    // in advectDensity would keep it bounded.
    for (size_t c = 0; c < m_density.data.size(); ++c) {
      if (m_solid.data[c])
          continue; // Skip solid cells
      m_density.data[c] = std::max(m_density.data[c], P.beta * m_sprayCount.data[c]);
    }

    // Velocity: droplets are gathered per cell, but velocities live on faces.
    // Each m_x face takes the mean x-velocity of all droplets in the two cells
    // beside it (likewise for y and z) and blends it with its current value:
    //   u_face = (1 - a) * u_face + a * u_droplets,  a in [0, 1]
    // a = 1 is the paper ("u0 is the velocity of the splashing spray");
    // smaller a would give smoother air. Faces with no droplets beside them
    // keep their velocity.
    const double a = 1.0;  // blend factor; 1 = the paper. Move to Params later.
    auto blendFaces = [&](Field3& f, int axis) {
        const int di = axis == 0, dj = axis == 1, dk = axis == 2;  // one step along the axis
        for (int k = 0; k < f.nz; ++k)
            for (int j = 0; j < f.ny; ++j)
                for (int i = 0; i < f.nx; ++i) {
                    const CellType low = cellType(i - di, j - dj, k - dk);
                    const CellType high = cellType(i, j, k);
                    if (low == CellType::Solid || high == CellType::Solid)
                        continue;  // wall face: stays 0

                    // Fluid means inside the grid; Outflow cells hold no droplets.
                    int n = 0;
                    double sum = 0.0;
                    if (low == CellType::Fluid) {
                        n += m_sprayCount(i - di, j - dj, k - dk);
                        sum += m_spraySum(i - di, j - dj, k - dk)[axis];
                    }
                    if (high == CellType::Fluid) {
                        n += m_sprayCount(i, j, k);
                        sum += m_spraySum(i, j, k)[axis];
                    }
                    if (n == 0) continue;  // no droplets nearby: keep the velocity

                    f(i, j, k) = (1 - a) * f(i, j, k) + a * sum / n;
                }
    };
    blendFaces(m_x, 0);
    blendFaces(m_y, 1);
    blendFaces(m_z, 2);
}

void MACGrid::addForces(const Params &P) {
    // Step 2: u1 = u0 + dt * f, with f an acceleration (Eq. 29).
    //
    // Buoyancy, as a stand-in for Eqs. 30-31. The paper derives an air density
    // from the vapour pressure (Eq. 30) and adds
    // (rho_lower - rho_upper) / rho_lower * g between vertically adjacent
    // cells. How vapour pressure follows from cloud density is still open
    // (docs/TODO.md, by 15.12). Until then, each m_y face is pushed up in
    // proportion to the cloud density on either side of it:
    //   m_y(i, j, k) += dt * cloudBuoyancy * 0.5 * (density below + density above)
    // so dense cloud rises. A cell outside an open side counts as density 0.
    //
    // No plain gravity on the air. Still air is in balance, and only density
    // differences should move it: a uniform downward g would be cancelled by
    // the pressure solve in a closed box, and here it would make the air pour
    // out of the open sides.
    //
    // Not done yet (bonus): wind, by nudging m_x towards a target speed, e.g.
    // on the inflow side.

    for (int k = 0; k < m_y.nz; ++k)
      for (int j = 0; j < m_y.ny; ++j)
          for (int i = 0; i < m_y.nx; ++i) {
              const CellType low = cellType(i, j - 1, k);
              const CellType high = cellType(i, j, k);
              if (low == CellType::Solid || high == CellType::Solid)
                  continue;  // wall face: stays 0

              const double dLow = low == CellType::Fluid ? m_density(i, j - 1, k) : 0.0;
              const double dHigh = high == CellType::Fluid ? m_density(i, j, k) : 0.0;
              m_y(i, j, k) += P.dt * P.cloudBuoyancy * 0.5 * (dLow + dHigh);

          }
}

void MACGrid::advectVelocity(double dt) {
    // Step 3, semi-Lagrangian advection (Stam): the new velocity at a face is
    // the old velocity at the point the air there came from one step ago,
    //   u_new(X) = u_old(X - dt * u_old(X)).
    // The backtrace uses the full velocity (sampleVelocity), and the value is
    // then read from the face's own component array.
    //
    // Only the old arrays are read while the m_*New ones are written, then
    // they are swapped: updating in place would let faces see half-updated
    // neighbours.
    //
    // Why this method: it only interpolates existing values, so it can never
    // create a value larger than its neighbours, and it is stable for any dt.
    // The price is some smoothing; the exercise's MacCormack step reduces it,
    // worth trying later.
    //
    // Wall faces are written as 0 instead of advected. In 2D that is every
    // m_z face (k = 0 and k = 1 both border the closed front and back), so
    // m_z stays 0.

    auto advect = [&](const Field3& f, Field3& fNew, Eigen::Vector3d offset, int axis) {
      const int di = axis == 0, dj = axis == 1, dk = axis == 2;  // one step along the axis

      for (int k = 0; k < f.nz; ++k)
        for (int j = 0; j < f.ny; ++j)
            for (int i = 0; i < f.nx; ++i) {
              CellType low = cellType(i - di, j - dj, k - dk);
              CellType high = cellType(i, j, k);
                if (low == CellType::Solid || high == CellType::Solid) {
                  fNew(i, j, k) = 0.0;  // wall face: no flow through
                  continue;
                }

                // World position of the face
                const Eigen::Vector3d worldPos = (Eigen::Vector3d(i, j, k) + offset) * m_cellSize;
                fNew(i, j, k) = sample(
                  f,
                  offset,
                  worldPos - dt * sampleVelocity(worldPos)
                );

            }
    };

    advect(m_x, m_xNew, kOffsetX, 0);
    advect(m_y, m_yNew, kOffsetY, 1);
    advect(m_z, m_zNew, kOffsetZ, 2);
    std::swap(m_x, m_xNew);
    std::swap(m_y, m_yNew);
    std::swap(m_z, m_zNew);
}

void MACGrid::diffuseVelocity(double dt) {
    // Step 4, left empty on purpose. Air's kinematic viscosity is about
    // 1.5e-5 m^2/s; at h = 0.1 m and dt = 0.002 s it changes nothing visible,
    // because semi-Lagrangian advection already smooths far more.
    //
    // To add it later (with a viscosity nu in Params): per face array, a few
    // Gauss-Seidel sweeps of
    //   (1 + 2*d*a) * u_new - a * (sum of the 2*d neighbours of u_new) = u_old,
    // with a = nu * dt / h^2 and d = 2 or 3 the dimension.
    (void)dt;
}

void MACGrid::project(const Params &P) {
    computeDivergence();
    solvePressure(P);
    subtractPressureGradient(P);
}

void MACGrid::computeDivergence() {
    // Net outflow of each cell per unit volume, the right-hand side of Eq. 28:
    //   div(i, j, k) = ( m_x(i+1, j, k) - m_x(i, j, k)
    //                  + m_y(i, j+1, k) - m_y(i, j, k)
    //                  + m_z(i, j, k+1) - m_z(i, j, k) ) / h
    // m_x faces i and i+1 are exactly the left and right faces of cell i:
    // this is the reason for the staggered layout.
    //
    // Solid cells get 0; they are not part of the pressure solve.
    // Debug check: calling this again after project() should give ~0 in every
    // Fluid cell, up to the solver tolerance.

    for (int k = 0; k < n_z; ++k)
        for (int j = 0; j < n_y; ++j)
            for (int i = 0; i < n_x; ++i) {
                CellType cell = cellType(i, j, k);
                if (cell == CellType::Solid) {
                    m_divergence(i, j, k) = .0;
                    continue;
                }

                m_divergence(i, j, k) = (
                  m_x(i + 1, j, k) - m_x(i, j, k) +
                  m_y(i, j + 1, k) - m_y(i, j, k) +
                  m_z(i, j, k + 1) - m_z(i, j, k)
                ) / m_cellSize;

            }
}

void MACGrid::solvePressure(const Params &P) {
    // Step 5, Eq. 28: find the pressure p whose gradient, subtracted in step 6,
    // removes the divergence:
    //   (dt / rho) * Laplacian(p) = div u3,     rho = P.rhoAir, dt = P.dt
    //
    // Discretisation. At Fluid cell c, each of its 6 neighbours (cellType) is
    //   Fluid    p_n is unknown: it enters the sum and counts in N
    //   Solid    skipped entirely (Neumann, dp/dn = 0: pressure cannot push
    //            through a wall); it does NOT count in N
    //   Outflow  p_n = 0 (Dirichlet: ambient air outside); counts in N
    // which gives
    //   (dt / (rho h^2)) * (sum of p_n - N * p_c) = divergence_c
    // In 2D cellType() reports the two z neighbours as Solid, so they drop out
    // and N <= 4 by itself: the same code serves 2D and 3D.
    //
    // Multiplying by -(rho h^2 / dt) gives A p = b with
    //   A: N on the diagonal, -1 for each Fluid neighbour
    //   b = -(rho h^2 / dt) * divergence
    // A is symmetric and positive definite, which conjugate gradient needs. It
    // holds only small integers that depend on the cell types alone, so it is
    // kept between steps and rebuilt only when m_solid changes; a change of dt
    // in the GUI only changes b.
    //
    // Why conjugate gradient and not the exercise's Gauss-Seidel: Gauss-Seidel
    // is fine at 40 x 40, but at 80^3 it needs thousands of sweeps
    // (docs/TODO.md, "3D with a fast enough pressure solve").
    //
    // Uniqueness. Air connected to an open side has a unique pressure. A pocket
    // of air sealed in by terrain has its pressure only defined up to a
    // constant, which makes A semi-definite there. Every face around such a
    // pocket is a wall, so its divergences sum to 0, the system stays
    // consistent and CG still converges.
    static const int kNeighbours[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
                                          {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};

    // ---- Build A, only when the solids have changed (or on the first call) ----
    // m_pressureSolid starts empty, so the first call always builds A.
    if (m_pressureSolid != m_solid.data) {
        m_pressureSolid = m_solid.data;
        m_pressureRow.assign(m_solid.data.size(), -1);

        // Number the unknowns: every Fluid cell with at least one non-Solid
        // neighbour. A Fluid cell walled in on all sides (N == 0) has no flow
        // to correct and would put a 0 on the diagonal, so it keeps p = 0.
        int nUnknowns = 0;
        for (int k = 0; k < n_z; ++k)
            for (int j = 0; j < n_y; ++j)
                for (int i = 0; i < n_x; ++i) {
                    if (cellType(i, j, k) != CellType::Fluid)
                        continue;
                    int N = 0;
                    for (const auto &d : kNeighbours)
                        if (cellType(i + d[0], j + d[1], k + d[2]) != CellType::Solid)
                            ++N;
                    if (N > 0)
                        m_pressureRow[m_pressure.index(i, j, k)] = nUnknowns++;
                }

        // One row per unknown: N on the diagonal, -1 in the column of each
        // Fluid neighbour. Outflow neighbours count in N but have p_n = 0, so
        // they add nothing else; Solid neighbours are skipped entirely.
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(static_cast<std::size_t>(nUnknowns) * 7);
        for (int k = 0; k < n_z; ++k)
            for (int j = 0; j < n_y; ++j)
                for (int i = 0; i < n_x; ++i) {
                    const int row = m_pressureRow[m_pressure.index(i, j, k)];
                    if (row < 0)
                        continue;
                    int N = 0;
                    for (const auto &d : kNeighbours) {
                        const int ni = i + d[0], nj = j + d[1], nk = k + d[2];
                        switch (cellType(ni, nj, nk)) {
                        case CellType::Fluid: {
                            // Has this cell as a non-Solid neighbour, so it is an unknown too.
                            const int col = m_pressureRow[m_pressure.index(ni, nj, nk)];
                            assert(col >= 0);
                            triplets.emplace_back(row, col, -1.0);
                            ++N;
                            break;
                        }
                        case CellType::Outflow:
                            ++N;
                            break;
                        case CellType::Solid:
                            break;
                        }
                    }
                    triplets.emplace_back(row, row, static_cast<double>(N));
                }

        m_pressureMatrix.resize(nUnknowns, nUnknowns);
        m_pressureMatrix.setFromTriplets(triplets.begin(), triplets.end());
    }

    // ---- Right-hand side and warm start ----
    // Every cell-centred array has the same layout, so one flat index c works
    // for m_pressure, m_divergence and m_pressureRow alike.
    const int nUnknowns = static_cast<int>(m_pressureMatrix.rows());
    const double scale = P.rhoAir * m_cellSize * m_cellSize / P.dt;
    Eigen::VectorXd b(nUnknowns), guess(nUnknowns);
    for (std::size_t c = 0; c < m_pressureRow.size(); ++c) {
        const int row = m_pressureRow[c];
        if (row < 0) {
            m_pressure.data[c] = 0.0; // Solid or walled in: no pressure
            continue;
        }
        b[row] = -scale * m_divergence.data[c];
        guess[row] = m_pressure.data[c]; // last step's pressure
    }
    if (nUnknowns == 0)
        return;

    // ---- Solve ----
    // Lower | Upper: A is stored in full, so the matrix-vector product uses it
    // directly, and can run on several threads when OpenMP is found at build
    // time (CMakeLists.txt). The default preconditioner is Jacobi (divide by
    // the diagonal N). The tolerance is relative: stop when
    // |A p - b| <= m_pressureTolerance * |b|.
    Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper> cg;
    cg.setMaxIterations(m_pressureIterations);
    cg.setTolerance(m_pressureTolerance);
    cg.compute(m_pressureMatrix);
    const Eigen::VectorXd p = cg.solveWithGuess(b, guess);
    // If m_pressureIterations runs out first, p is still the best estimate so
    // far; the projection then leaves a small divergence for this step.

    // ---- Write back ----
    for (std::size_t c = 0; c < m_pressureRow.size(); ++c)
        if (m_pressureRow[c] >= 0)
            m_pressure.data[c] = p[m_pressureRow[c]];
}

void MACGrid::subtractPressureGradient(const Params &P) {
    // Step 6: u4 = u3 - (dt / rho) grad p, face by face. Thanks to the
    // staggered layout, the gradient on a face is the difference of the two
    // cells beside it, with no averaging:
    //   m_x(i, j, k) -= dt / (rho h) * (p(i, j, k) - p(i-1, j, k))
    // and the same for m_y (j-1, j) and m_z (k-1, k).
    //
    // Per face, by the types of its two cells:
    //   either is Solid    left alone: a wall face, which stays 0
    //   one is Outflow     that cell has p = 0, so air can leave or enter
    //   both Fluid         the formula above

    auto subtract = [&](Field3& f, int axis) {
      const int di = axis == 0, dj = axis == 1, dk = axis == 2;  // one step along the axis

      for (int k = 0; k < f.nz; ++k)
        for (int j = 0; j < f.ny; ++j)
            for (int i = 0; i < f.nx; ++i) {
              CellType low = cellType(i - di, j - dj, k - dk);
              CellType high = cellType(i, j, k);
              if (low == CellType::Solid || high == CellType::Solid) {
                continue;
              }

              const double ph = high == CellType::Fluid ?
                m_pressure(i, j, k) : 0.0;
              const double pl = low == CellType::Fluid ?
                m_pressure(i - di, j - dj, k - dk) : 0.0;

              f(i, j, k) -= P.dt / (P.rhoAir * m_cellSize) * (ph - pl);

            }
    };

    subtract(m_x, 0);
    subtract(m_y, 1);
    subtract(m_z, 2);
}

void MACGrid::advectDensity(const Params &P) {
    // Moves the cloud with the final, divergence-free velocity: the same
    // semi-Lagrangian backtrace as advectVelocity, from the cell centres, into
    // m_densityNew, then swapped in. Solid cells hold no cloud.
    //
    // A backtrace that lands outside the domain fetches air from outside,
    // which carries no cloud, so it reads 0 rather than the clamped boundary
    // value. Otherwise density would smear in from the edges.
    //
    // Then the cloud fades, paper B4 ("removed after a constant time"):
    // multiplying by exp(-dt / cloudLifetime) every step leaves 1/e of a
    // patch of cloud after cloudLifetime seconds (P.sprayLifetime is for the
    // droplets).

    const Eigen::Vector3d lo = Eigen::Vector3d::Zero();
    const Eigen::Vector3d hi = Eigen::Vector3d(n_x, n_y, n_z) * m_cellSize;

    for (int k = 0; k < m_density.nz; ++k)
      for (int j = 0; j < m_density.ny; ++j)
          for (int i = 0; i < m_density.nx; ++i) {
              if (m_solid(i, j, k)) {
                m_densityNew(i, j, k) = 0.0;
                continue;
              }

              const Eigen::Vector3d X = cellCenter(i, j, k);
              const Eigen::Vector3d from = X - P.dt * sampleVelocity(X);

              // Air from outside the domain carries no cloud.
              const bool outside =
                (from.array() < lo.array()).any() ||
                (from.array() > hi.array()).any();

              m_densityNew(i, j, k) =
                  outside ? 0.0 :
                  sample(m_density, kOffsetCell, from);
          }

  std::swap(m_density, m_densityNew);

  const double fade = std::exp(-P.dt / P.cloudLifetime);
  for (double &d : m_density.data) d *= fade;
}

void MACGrid::enforceBoundaries() {
    // Air cannot cross a wall: every face with a Solid cell on either side
    // gets velocity 0. That one rule covers the faces touching the terrain,
    // the bottom row of m_y (j = 0, the ground) and, in 2D, the m_z faces at
    // k = 0 and k = 1.
    //
    // Only the velocity through the wall is set to 0; air may still slide
    // along it (free slip), since faces parallel to the wall are left alone.
    // Faces on open sides stay free, so the cloud can leave the domain.

    auto enforce = [&](Field3& f, int axis) {
      const int di = axis == 0, dj = axis == 1, dk = axis == 2;  // one step along the axis

      for (int k = 0; k < f.nz; ++k)
        for (int j = 0; j < f.ny; ++j)
            for (int i = 0; i < f.nx; ++i) {
              CellType low = cellType(i - di, j - dj, k - dk);
              CellType high = cellType(i, j, k);
              if (low == CellType::Solid || high == CellType::Solid) {
                f(i, j, k) = 0.0;
              }
            }
    };
    enforce(m_x, 0);
    enforce(m_y, 1);
    enforce(m_z, 2);
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

double MACGrid::sample(const Field3 &f, const Eigen::Vector3d &offset, const Eigen::Vector3d &x) const {
    // Trilinear interpolation of f at world position x. g is the continuous
    // index of x in f's own layout. It is clamped to [0, size - 1] on each
    // axis, so points outside the domain take the boundary value; with
    // nz == 1 the z range is [0, 0] and the z interpolation disappears by
    // itself. The 8 surrounding values are then weighted by (1 - t) for the
    // lower neighbour and t for the upper one, on each axis.
    // The exercise's advect*SL() functions repeat the 2D version of this once
    // per field; here it is written once for every field.

    // Continuous index
    Eigen::Vector3d g = x / m_cellSize - offset;
    // Clamp to [0, size - 1]
    g.x() = std::max(0.0, std::min(g.x(), (double)(f.nx - 1)));
    g.y() = std::max(0.0, std::min(g.y(), (double)(f.ny - 1)));
    g.z() = std::max(0.0, std::min(g.z(), (double)(f.nz - 1)));

    // Trilinear interpolation
    int i0 = (int)std::floor(g.x());
    int j0 = (int)std::floor(g.y());
    int k0 = (int)std::floor(g.z());
    int i1 = std::min(i0 + 1, f.nx - 1);
    int j1 = std::min(j0 + 1, f.ny - 1);
    int k1 = std::min(k0 + 1, f.nz - 1);
    double tx = g.x() - i0;
    double ty = g.y() - j0;
    double tz = g.z() - k0;

    return f(i0, j0, k0) * (1.0 - tx) * (1.0 - ty) * (1.0 - tz) +
           f(i1, j0, k0) * tx * (1.0 - ty) * (1.0 - tz) +
           f(i0, j1, k0) * (1.0 - tx) * ty * (1.0 - tz) +
           f(i1, j1, k0) * tx * ty * (1.0 - tz) +
           f(i0, j0, k1) * (1.0 - tx) * (1.0 - ty) * tz +
           f(i1, j0, k1) * tx * (1.0 - ty) * tz +
           f(i0, j1, k1) * (1.0 - tx) * ty * tz +
           f(i1, j1, k1) * tx * ty * tz;
}

Eigen::Vector3d MACGrid::cellCenter(int i, int j, int k) const {
    return (Eigen::Vector3d(i, j, k) + kOffsetCell) * m_cellSize;
}

MACGrid::CellType MACGrid::cellType(int i, int j, int k) const {
    if (i >= 0 && i < n_x && j >= 0 && j < n_y && k >= 0 && k < n_z)
        return m_solid(i, j, k) ? CellType::Solid : CellType::Fluid;

    // Outside the grid. The bottom is the ground, and in 2D the front and
    // back are closed so the z direction drops out. Every other side is open,
    // so the cloud can leave through the top and sides. The wall behind the
    // waterfall is terrain (setSolids), not a domain side.
    if (j < 0)
        return CellType::Solid;
    if (n_z == 1 && (k < 0 || k >= n_z))
        return CellType::Solid;
    return CellType::Outflow;
}
