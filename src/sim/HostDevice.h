#pragma once

// Shared by CUDA (.cu, nvcc) and plain C++ (clang/gcc) translation units.
// Expands to __host__ __device__ under nvcc so the marked members can be
// called from kernels; empty elsewhere, keeping the C++ side CUDA-free.
#if defined(__CUDACC__)
#define WF_HOST_DEVICE __host__ __device__
#else
#define WF_HOST_DEVICE
#endif
