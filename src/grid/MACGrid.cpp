#include "grid/MACGrid.h"

#include <cmath>

#include <Eigen/IterativeLinearSolvers>

// Layout and step order: see MACGrid.h.

namespace {
// Entry (i, j, k) of each array sits at world position ((i, j, k) + offset) * h.
const Eigen::Vector3d kOffsetX(0.0, 0.5, 0.5);    // m_x faces
const Eigen::Vector3d kOffsetY(0.5, 0.0, 0.5);    // m_y faces
const Eigen::Vector3d kOffsetZ(0.5, 0.5, 0.0);    // m_z faces
const Eigen::Vector3d kOffsetCell(0.5, 0.5, 0.5); // cell centres
} // namespace

template <typename Fn>
void MACGrid::forEachFace(int axis, Fn &&fn) const {
    // (di, dj, dk) is one step along the axis; the array has one more entry
    // along it than there are cells.
    const int di = axis == 0, dj = axis == 1, dk = axis == 2;
    for (int k = 0; k < n_z + dk; ++k)
        for (int j = 0; j < n_y + dj; ++j)
            for (int i = 0; i < n_x + di; ++i)
                fn(Face{i, j, k, i - di, j - dj, k - dk, cellType(i - di, j - dj, k - dk), cellType(i, j, k)});
}

// ---- Public interface ----

MACGrid::MACGrid(const Params &P)
    : n_x(P.nx), n_y(P.ny), n_z(P.nz), m_cellSize(P.gridH), m_x(n_x + 1, n_y, n_z), m_y(n_x, n_y + 1, n_z),
      m_z(n_x, n_y, n_z + 1), m_xNew(m_x), m_yNew(m_y), m_zNew(m_z), m_density(n_x, n_y, n_z), m_densityNew(m_density),
      m_pressure(n_x, n_y, n_z), m_divergence(n_x, n_y, n_z), m_solid(n_x, n_y, n_z, 0), m_sprayCount(n_x, n_y, n_z, 0),
      m_spraySum(n_x, n_y, n_z, Eigen::Vector3d::Zero()) {
    buildPressureMatrix();
}

void MACGrid::setSolids(const std::function<double(const Eigen::Vector3d &)> &sdf) {
    // A cell is solid when its centre is inside the terrain.
    for (int k = 0; k < n_z; ++k)
        for (int j = 0; j < n_y; ++j)
            for (int i = 0; i < n_x; ++i) {
                m_solid(i, j, k) = sdf(cellCenter(i, j, k)) < 0.0;
                if (m_solid(i, j, k))
                    m_density(i, j, k) = 0.0; // cloud trapped in a solid would never move
            }
    enforceBoundaries();
    buildPressureMatrix();
}

void MACGrid::clearSources() {
    m_sprayCount.fill(0);
    m_spraySum.fill(Eigen::Vector3d::Zero());
}

void MACGrid::splatSpray(const SprayParticles &s) {
    for (size_t d = 0; d < s.size(); d++) {
        const Eigen::Vector3d g = s.x[d] / m_cellSize;

        // Skip droplets outside the grid; written as !(inside) so NaN is skipped too.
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
    return Eigen::Vector3d(sample(m_x, kOffsetX, x), sample(m_y, kOffsetY, x), sample(m_z, kOffsetZ, x));
}

void MACGrid::step(const Params &P) {
    // The solver steps write every face, wall faces included; enforceBoundaries()
    // sets those back to 0 before anything reads the velocity.
    const double dt = P.dt;
    applySources(P);     // 1. u0 and new cloud from the spray (Eq. 20)
    addForces(P);        // 2. u1 = u0 + f dt (buoyancy)
    enforceBoundaries();
    advectVelocity(dt);  // 3. u2(x) = u1(x - u1 dt)
    diffuseVelocity(dt); // 4. (I - nu dt Laplacian) u3 = u2   (empty for now)
    enforceBoundaries();
    project(P);          // 5-6. pressure solve and correction: div u4 = 0
    enforceBoundaries();
    advectDensity(P);    // the cloud rides on the divergence-free velocity
}

const std::vector<double> &MACGrid::density() const {
    return m_density.data;
}

// ---- Solver steps ----

void MACGrid::applySources(const Params &P) {
    // Eq. 20. How the spray blends in is still open (docs/TODO.md).

    // max rather than =, so cloud that drifted away from the spray is kept.
    for (size_t c = 0; c < m_density.data.size(); ++c) {
      if (m_solid.data[c])
          continue;
      m_density.data[c] = std::max(m_density.data[c], P.beta * m_sprayCount.data[c]);
    }

    // Each face takes the mean velocity of the droplets in its two cells.
    const double a = 1.0;  // blend factor; 1 = the paper. Move to Params later.
    for (int axis = 0; axis < 3; ++axis) {
        Field3 &f = velocity(axis);
        forEachFace(axis, [&](const Face &face) {
            // Only Fluid cells count: Outflow cells hold no droplets.
            int n = 0;
            double sum = 0.0;
            if (face.low == CellType::Fluid) {
                n += m_sprayCount(face.li, face.lj, face.lk);
                sum += m_spraySum(face.li, face.lj, face.lk)[axis];
            }
            if (face.high == CellType::Fluid) {
                n += m_sprayCount(face.i, face.j, face.k);
                sum += m_spraySum(face.i, face.j, face.k)[axis];
            }
            if (n == 0)
                return;  // no droplets nearby: keep the velocity

            double &u = f(face.i, face.j, face.k);
            u = (1 - a) * u + a * sum / n;
        });
    }
}

void MACGrid::addForces(const Params &P) {
    // Stand-in buoyancy until Eqs. 30-31 (docs/TODO.md): dense cloud rises.
    // No plain gravity on the air: only density differences should move it.
    forEachFace(1, [&](const Face &face) {
        const double dLow = face.low == CellType::Fluid ? m_density(face.li, face.lj, face.lk) : 0.0;
        const double dHigh = face.high == CellType::Fluid ? m_density(face.i, face.j, face.k) : 0.0;
        m_y(face.i, face.j, face.k) += P.dt * P.cloudBuoyancy * 0.5 * (dLow + dHigh);
    });
}

void MACGrid::advectVelocity(double dt) {
    // Semi-Lagrangian (Stam), stable for any dt. Reads the old arrays, writes
    // the m_*New ones, then swaps.
    auto advect = [&](const Field3 &f, Field3 &fNew, const Eigen::Vector3d &offset, int axis) {
        forEachFace(axis, [&](const Face &face) {
            const Eigen::Vector3d X = (Eigen::Vector3d(face.i, face.j, face.k) + offset) * m_cellSize;
            fNew(face.i, face.j, face.k) = sample(f, offset, X - dt * sampleVelocity(X));
        });
    };

    advect(m_x, m_xNew, kOffsetX, 0);
    advect(m_y, m_yNew, kOffsetY, 1);
    advect(m_z, m_zNew, kOffsetZ, 2);
    std::swap(m_x, m_xNew);
    std::swap(m_y, m_yNew);
    std::swap(m_z, m_zNew);
}

void MACGrid::diffuseVelocity(double dt) {
    // Left empty: air viscosity is negligible next to the smoothing of
    // semi-Lagrangian advection at this resolution.
    (void)dt;
}

void MACGrid::project(const Params &P) {
    computeDivergence();
    solvePressure(P);
    subtractPressureGradient(P);
}

void MACGrid::computeDivergence() {
    // Net outflow per unit volume, the right-hand side of Eq. 28.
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

void MACGrid::buildPressureMatrix() {
    // A of Eq. 28: one row per Fluid cell, N on the diagonal and -1 per Fluid
    // neighbour. Solid neighbours are skipped (dp/dn = 0); Outflow neighbours
    // have p = 0 and count in N.
    static const int kNeighbours[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
                                          {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};

    // All cell-centred arrays share one layout, so one flat index c serves all.
    m_pressureRow.assign(m_solid.data.size(), -1);
    int nUnknowns = 0;
    for (std::size_t c = 0; c < m_solid.data.size(); ++c)
        if (!m_solid.data[c])
            m_pressureRow[c] = nUnknowns++;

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
                    const CellType type = cellType(ni, nj, nk);
                    if (type == CellType::Solid)
                        continue;
                    ++N;
                    if (type == CellType::Fluid)
                        triplets.emplace_back(row, m_pressureRow[m_pressure.index(ni, nj, nk)], -1.0);
                }
                // A cell walled in on all sides (N == 0) has no divergence;
                // 1 on the diagonal gives it p = 0 instead of a singular row.
                triplets.emplace_back(row, row, static_cast<double>(std::max(N, 1)));
            }

    m_pressureMatrix.resize(nUnknowns, nUnknowns);
    m_pressureMatrix.setFromTriplets(triplets.begin(), triplets.end());
}

void MACGrid::solvePressure(const Params &P) {
    // Solves A p = b with conjugate gradient, b = -(rho h^2 / dt) * div.
    const int nUnknowns = static_cast<int>(m_pressureMatrix.rows());
    const double scale = P.rhoAir * m_cellSize * m_cellSize / P.dt;
    Eigen::VectorXd b(nUnknowns), guess(nUnknowns);
    for (std::size_t c = 0; c < m_pressureRow.size(); ++c) {
        const int row = m_pressureRow[c];
        if (row < 0) {
            m_pressure.data[c] = 0.0; // Solid: no pressure
            continue;
        }
        b[row] = -scale * m_divergence.data[c];
        guess[row] = m_pressure.data[c]; // warm start from last step's pressure
    }
    if (nUnknowns == 0)
        return;

    // Lower | Upper: use the full matrix (multithreaded when built with OpenMP).
    Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper> cg;
    cg.setMaxIterations(m_pressureIterations);
    cg.setTolerance(m_pressureTolerance);
    cg.compute(m_pressureMatrix);
    const Eigen::VectorXd p = cg.solveWithGuess(b, guess);

    for (std::size_t c = 0; c < m_pressureRow.size(); ++c)
        if (m_pressureRow[c] >= 0)
            m_pressure.data[c] = p[m_pressureRow[c]];
}

void MACGrid::subtractPressureGradient(const Params &P) {
    // Step 6: u4 = u3 - (dt / rho) grad p. Outflow cells have p = 0, so air can
    // leave.
    const double scale = P.dt / (P.rhoAir * m_cellSize);
    for (int axis = 0; axis < 3; ++axis) {
        Field3 &f = velocity(axis);
        forEachFace(axis, [&](const Face &face) {
            const double pHigh = face.high == CellType::Fluid ? m_pressure(face.i, face.j, face.k) : 0.0;
            const double pLow = face.low == CellType::Fluid ? m_pressure(face.li, face.lj, face.lk) : 0.0;
            f(face.i, face.j, face.k) -= scale * (pHigh - pLow);
        });
    }
}

void MACGrid::advectDensity(const Params &P) {
    // Same backtrace as advectVelocity, from the cell centres, then fade
    // (paper B4: the cloud is removed after a constant time).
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

              // Air from outside the domain carries no cloud (instead of
              // clamping, which would smear density in from the edges).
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
    // No flow through faces touching a Solid cell. Faces along a wall are left
    // alone (free slip), and open sides stay free so the cloud can leave.
    for (int axis = 0; axis < 3; ++axis) {
        Field3 &f = velocity(axis);
        forEachFace(axis, [&](const Face &face) {
            if (face.isWall())
                f(face.i, face.j, face.k) = 0.0;
        });
    }
}

// ---- Helpers ----

double MACGrid::sample(const Field3 &f, const Eigen::Vector3d &offset, const Eigen::Vector3d &x) const {
    // Trilinear. Clamping gives points outside the domain the boundary value,
    // and with nz == 1 makes the z interpolation drop out.
    Eigen::Vector3d g = x / m_cellSize - offset;
    g.x() = std::max(0.0, std::min(g.x(), (double)(f.nx - 1)));
    g.y() = std::max(0.0, std::min(g.y(), (double)(f.ny - 1)));
    g.z() = std::max(0.0, std::min(g.z(), (double)(f.nz - 1)));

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

    // Outside the grid: the ground below, closed front and back in 2D, open
    // everywhere else.
    if (j < 0)
        return CellType::Solid;
    if (n_z == 1 && (k < 0 || k >= n_z))
        return CellType::Solid;
    return CellType::Outflow;
}
