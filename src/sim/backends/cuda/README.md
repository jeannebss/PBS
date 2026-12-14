# CUDA backend

`CudaBackend` owns water particles and SPH data on the CUDA device. It stages
renderer views through host arrays. CUDA runtime types, allocations, and kernel
launches stay in this directory.

The backend currently advances water and inlet state. Spray and cloud are not
implemented in the CUDA backend yet.
