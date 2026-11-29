#pragma once
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "Params.h"
#include "Types.h"

// 3D array stored as one flat vector, x fastest: (i, j, k) is at
// i + nx * (j + ny * k). That is the order Polyscope uses for grid cells, so
// the density can be handed to the renderer without reordering. In Debug builds
// the assert catches the off-by-one indices that face arrays invite.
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

// Cloud solver (paper Sec. 4.3): Stable Fluids [Stam 1999] on a staggered MAC
// grid, carrying the density of the spray cloud.
//
// Geometry. h = m_cellSize = P.gridH and the domain is [0, nx*h] x [0, ny*h] x [0, nz*h].
// Cell (i, j, k) is the cube from (i, j, k)*h to (i+1, j+1, k+1)*h.
//   - Scalars sit at cell centres, (i+0.5, j+0.5, k+0.5)*h: cloud density,
//     pressure, divergence, solid flag.
//   - Each velocity component sits on the faces it flows through:
//       m_x (x-velocity)  (nx+1) x ny x nz   at (i,     j+0.5, k+0.5)*h
//       m_y (y-velocity)  nx x (ny+1) x nz   at (i+0.5, j,     k+0.5)*h
//       m_z (z-velocity)  nx x ny x (nz+1)   at (i+0.5, j+0.5, k    )*h
//     So m_x(i, j, k) is the flow between cells (i-1, j, k) and (i, j, k);
//     m_x(0, ...) is the left side of the domain and m_x(nx, ...) the right.
//
// Why staggered: the two operations that make the flow incompressible become
// exact one-cell differences. A cell's divergence uses its own six faces, and
// the pressure gradient on a face uses the two cells on either side. With
// every value at the cell centre both would be differences over 2h, which
// cannot see a checkerboard pressure pattern, and the projection would leave
// visible noise.
//
// 2D is nz == 1: one layer of cells. m_z still exists (two layers of faces)
// but stays 0, and the front and back are closed walls, so every z term drops
// out. Write each loop for 3D and the 2D case comes for free.
//
// Every simulation step, in this order (cloud_demo does this, and the coupling
// will):
//   clearSources() -> splatSpray(spray) -> step(P)
// after which density() and sampleVelocity() describe the new state.
class MACGrid {
public:
    // Allocates every field from P.nx, P.ny, P.nz and P.gridH. The resolution
    // is fixed for the life of the object; to change it, build a new MACGrid
    // (cloud_demo does this on Reset).
    explicit MACGrid(const Params& P);

    // Marks the cells whose centre is inside the terrain (sdf < 0) as solid.
    // Air cannot flow into solid cells: faces touching one keep zero velocity,
    // and the pressure solve treats them as walls. Call again whenever the
    // terrain changes.
    void setSolids(const std::function<double(const Eigen::Vector3d&)>& sdf);

    // Forgets the spray gathered in the previous step. Sources are rebuilt
    // every step from the droplets that exist now, so this comes first.
    void clearSources();

    // Gathers the droplets for Eq. 20: counts them per cell (n(x)) and sums
    // their velocities. Only gathers; applySources() turns this into cloud
    // density and velocity inside step(), where Params is available.
    void splatSpray(const SprayParticles& s);

    // Air velocity at world position x, interpolated from the face arrays.
    // The spray will read this as the air velocity u_a in its drag (Eq. 18,
    // two-way coupling), and cloud_demo draws it as arrows. Positions outside
    // the domain get the value at the nearest boundary, so callers need not
    // check.
    Eigen::Vector3d sampleVelocity(const Eigen::Vector3d& x) const;

    // One time step of the paper's algorithm for the spray cloud (steps 1-6),
    // then moves the cloud density with the new velocity. Takes Params every
    // step so GUI changes (dt, beta, ...) apply at once.
    void step(const Params& P);

    // Cloud density per cell for rendering: nx*ny*nz values, x fastest.
    const std::vector<double>& density() const;

protected:
    // What lies across a face, as seen by the boundary code and the pressure
    // solve. Cells outside the grid are Solid on closed sides of the domain
    // and Outflow on open ones.
    enum class CellType : std::uint8_t {
        Fluid,    // air we simulate
        Solid,    // terrain or a closed side: no flow through, dp/dn = 0
        Outflow,  // outside an open side: ambient air at pressure 0
    };

    // Entry (i, j, k) of m_x, m_y or m_z: the face between the cell "low" at
    // (li, lj, lk) = (i, j, k) - e_axis and the cell "high" at (i, j, k).
    struct Face {
        int i, j, k;
        int li, lj, lk;
        CellType low, high;
        // No flow through a face that touches a Solid cell.
        bool isWall() const { return low == CellType::Solid || high == CellType::Solid; }
    };

    // ---- Solver steps, called by step() in this order ----

    // Step 1 (Eq. 20): cloud density from the droplet count, and the initial
    // velocity u0: each face takes the mean velocity of the droplets in the
    // two cells beside it. Faces with no droplets nearby keep their velocity.
    void applySources(const Params& P);

    // Step 2: u1 = u0 + f dt, with f a stand-in buoyancy proportional to the
    // cloud density, until Eqs. 30-31 are implemented (later also wind). This
    // is what makes the cloud rise instead of only drifting.
    void addForces(const Params& P);

    // Step 3: u2(x) = u1(x - u1 dt). Semi-Lagrangian advection: the air
    // carries its own velocity along. Stable for any dt.
    void advectVelocity(double dt);

    // Step 4: (I - nu dt Laplacian) u3 = u2, viscous smoothing. Empty for now;
    // the .cpp explains why.
    void diffuseVelocity(double dt);

    // Steps 5-6: makes the velocity divergence-free (Eq. 22), so air is
    // neither created nor destroyed. Without this the cloud would pile up or
    // vanish instead of swirling. Calls the next three methods.
    void project(const Params& P);
    void computeDivergence();                         // right-hand side of Eq. 28
    void solvePressure(const Params& P);              // step 5: pressure from Eq. 28
    void subtractPressureGradient(const Params& P);   // step 6: u4 = u3 - dt/rho grad p

    // Moves the cloud density with the final velocity and lets it fade over
    // time (paper B4: the cloud is removed after a constant time).
    void advectDensity(const Params& P);

    // Sets the velocity to zero on every face that touches a Solid cell (the
    // terrain, the ground, and the front and back walls in 2D). The solver
    // steps write every face, so step() calls this after each stage that
    // changes the velocity, before anything reads it. setSolids() calls it too.
    void enforceBoundaries();

    // ---- Helpers ----

    // Trilinear interpolation of f at world position x, where entry (i, j, k)
    // of f sits at ((i, j, k) + offset) * h. Every field differs only in its
    // offset, so one function serves advection, density and sampleVelocity().
    double sample(const Field3& f, const Eigen::Vector3d& offset, const Eigen::Vector3d& x) const;

    // World position of the centre of cell (i, j, k).
    Eigen::Vector3d cellCenter(int i, int j, int k) const;

    // Fluid / Solid / Outflow for any cell index, including indices one step
    // outside the grid (the neighbour across a boundary face). This is where
    // the choice of open and closed domain sides is made.
    CellType cellType(int i, int j, int k) const;

    // Builds A of Eq. 28 from the cell types. Called by the constructor and
    // setSolids(), the only places where the cell types change.
    void buildPressureMatrix();

    // Calls fn(const Face&) for every face of the velocity array along axis
    // (0, 1, 2 = m_x, m_y, m_z), x fastest. Defined in MACGrid.cpp, its only
    // user, so it cannot be called from other files.
    template <typename Fn>
    void forEachFace(int axis, Fn&& fn) const;

    // m_x, m_y or m_z for axis 0, 1 or 2.
    Field3& velocity(int axis) { return axis == 0 ? m_x : axis == 1 ? m_y : m_z; }

    // ---- Grid size (fixed at construction) ----
    int n_x, n_y, n_z;  // cells per axis; n_z == 1 is 2D
    double m_cellSize;        // cell size h in metres (Params::gridH)

    // ---- Velocity on faces (m/s), sizes as in the layout above ----
    Field3 m_x, m_y, m_z;  // x-, y- and z-velocity
    // Scratch arrays for advection. Semi-Lagrangian advection must read the
    // old field everywhere while writing the new one, so it cannot work in
    // place; the result goes here and is then swapped in. They are members
    // so the arrays are not reallocated every step.
    Field3 m_xNew, m_yNew, m_zNew;

    // ---- Cell-centred scalars (nx x ny x nz) ----
    Field3 m_density;     // cloud density Dc (Eq. 20); this is what is rendered
    Field3 m_densityNew;  // scratch for density advection, as for velocity
    Field3 m_pressure;    // pressure from step 5. Kept between steps: last
                          // step's pressure is a good first guess for the next
                          // solve and saves many iterations.
    Field3 m_divergence;  // net outflow of each cell, right-hand side of Eq. 28
    Array3<std::uint8_t> m_solid;  // 1 where the terrain is (see setSolids)

    // ---- Spray gathered this step (see splatSpray / applySources) ----
    Array3<int> m_sprayCount;            // n(x) in Eq. 20: droplets per cell
    Array3<Eigen::Vector3d> m_spraySum;  // sum of their velocities; divided by
                                         // the count gives the cell's mean velocity

    // ---- Pressure solver settings ----
    // Move these to Params once they need tuning from the GUI.
    int m_pressureIterations = 200;     // upper limit on CG iterations per step
    double m_pressureTolerance = 1e-5;  // stop once |A p - b| <= this * |b| (relative)

    // ---- Pressure system (built by buildPressureMatrix) ----
    // The matrix only depends on which cells are Fluid, Solid or Outflow, not
    // on dt, rho or h, so it is only rebuilt when the solids change.
    Eigen::SparseMatrix<double> m_pressureMatrix;  // one row per Fluid cell
    std::vector<int> m_pressureRow;                // cell index -> matrix row, -1 for Solid cells
};
