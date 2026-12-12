#pragma once
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "sim/Params.h"
#include "sim/Types.h"

// 3D array in one flat vector, x fastest: (i, j, k) is at i + nx * (j + ny * k), Polyscope's cell order.
template <typename T>
struct Array3 {
    int nx = 0, ny = 0, nz = 0;
    std::vector<T> data;

    Array3() = default;
    Array3(int sx, int sy, int sz, const T& value = T())
        : nx(sx), ny(sy), nz(sz), data(static_cast<std::size_t>(sx) * sy * sz, value) {}

    T& operator()(int i, int j, int k) { return data[index(i, j, k)]; }
    const T& operator()(int i, int j, int k) const { return data[index(i, j, k)]; }
    void fill(const T& value) { std::fill(data.begin(), data.end(), value); }

    std::size_t index(int i, int j, int k) const {
        assert(i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz);
        return static_cast<std::size_t>(i) +
               static_cast<std::size_t>(nx) * (j + static_cast<std::size_t>(ny) * k);
    }
};
using Field3 = Array3<double>;

// Cloud solver (paper Sec. 4.3): Stable Fluids on a staggered MAC grid. Usage: docs/MACGrid.md.
class MACGrid {
public:
    // The resolution (nx, ny, nz, gridH) is fixed; build a new grid to change it.
    explicit MACGrid(const Params& P);

    // Cells whose centre has sdf < 0 become solid. Call again when the terrain changes.
    void setSolids(const std::function<double(const Eigen::Vector3d&)>& sdf);

    // Every step: clearSources() -> splatSpray(spray) -> step(P).
    void clearSources();

    // Counts the droplets per cell (n(x) in Eq. 20) and sums their velocities.
    void splatSpray(const SprayParticles& s);

    // Air velocity at x (u_a in Eq. 18); outside the domain, the boundary value.
    Eigen::Vector3d sampleVelocity(const Eigen::Vector3d& x) const;

    // One step of the paper's algorithm (steps 1-6), then moves the cloud.
    void step(const Params& P);

    // Cloud density per cell, nx*ny*nz values, x fastest.
    const std::vector<double>& density() const;

protected:
    // What lies across a face. Outside the grid: Solid on closed sides, Outflow on open ones.
    enum class CellType : std::uint8_t {
        Fluid,    // air we simulate
        Solid,    // terrain or a closed side: no flow through
        Outflow,  // outside an open side: ambient air at pressure 0
    };

    // Face (i, j, k) of a velocity array, between cell low (li, lj, lk) and cell high (i, j, k).
    struct Face {
        int i, j, k;
        int li, lj, lk;
        CellType low, high;
        bool isWall() const { return low == CellType::Solid || high == CellType::Solid; }
    };

    // ---- Solver steps, called by step() in this order ----
    void applySources(const Params& P);               // step 1 (Eq. 20): cloud and u0 from the spray
    void addForces(const Params& P);                  // step 2: stand-in buoyancy until Eqs. 30-31
    void advectVelocity(double dt);                   // step 3: semi-Lagrangian advection
    void diffuseVelocity(double dt);                  // step 4: viscosity, empty (negligible for air)
    void project(const Params& P);                    // steps 5-6: divergence-free velocity (Eq. 22)
    void computeDivergence();                         // right-hand side of Eq. 28
    void solvePressure(const Params& P);              // step 5: pressure from Eq. 28
    void subtractPressureGradient(const Params& P);   // step 6: u4 = u3 - dt/rho grad p
    void advectDensity(const Params& P);              // moves the cloud and fades it (paper B4)
    void enforceBoundaries();                         // zero velocity on faces touching a Solid cell

    // ---- Helpers ----

    // Trilinear interpolation of f at x, where entry (i, j, k) sits at ((i, j, k) + offset) * h.
    double sample(const Field3& f, const Eigen::Vector3d& offset, const Eigen::Vector3d& x) const;

    Eigen::Vector3d cellCenter(int i, int j, int k) const;

    // Also valid one step outside the grid; decides which domain sides are open.
    CellType cellType(int i, int j, int k) const;

    // A of Eq. 28, built from the cell types by the constructor and setSolids().
    void buildPressureMatrix();

    // Calls fn(Face) for every face along axis (0, 1, 2 = m_x, m_y, m_z). Defined in MACGrid.cpp.
    template <typename Fn>
    void forEachFace(int axis, Fn&& fn) const;

    Field3& velocity(int axis) { return axis == 0 ? m_x : axis == 1 ? m_y : m_z; }

    int n_x, n_y, n_z;  // cells per axis; n_z == 1 is 2D
    double m_cellSize;        // h, in metres

    Field3 m_x, m_y, m_z;  // velocity on faces: m_x is (nx+1) x ny x nz, m_x(i, j, k) between cells i-1 and i
    Field3 m_xNew, m_yNew, m_zNew;  // advection scratch: advection cannot work in place

    Field3 m_density;     // cloud density Dc (Eq. 20), what is rendered
    Field3 m_densityNew;  // advection scratch
    Field3 m_pressure;    // kept between steps as the solver's first guess
    Field3 m_divergence;  // right-hand side of Eq. 28
    Array3<std::uint8_t> m_solid;  // 1 inside the terrain

    Array3<int> m_sprayCount;            // n(x) in Eq. 20: droplets per cell
    Array3<Eigen::Vector3d> m_spraySum;  // sum of their velocities

    int m_pressureIterations = 200;     // max CG iterations per step
    double m_pressureTolerance = 1e-5;  // relative: stop once |A p - b| <= tol * |b|

    Eigen::SparseMatrix<double> m_pressureMatrix;  // one row per Fluid cell
    std::vector<int> m_pressureRow;                // cell index -> matrix row, -1 for Solid cells
};
