# CUDA backend

`CudaBackend` owns water and spray particles, SPH data, and spray cloud-source
cells on the CUDA device. It stages renderer views through host arrays. CUDA
runtime types, allocations, and kernel launches stay in this directory.

The backend advances water and inlet state, creates spray from isolated water,
integrates and compacts spray, and splats spray counts and velocity sums into
cloud cells. The view exposes source density before cloud advection and
pressure projection, which are planned for Sprint 6.
