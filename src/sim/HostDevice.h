#pragma once

// Marks small shared helpers as callable from host and CUDA device code.
// Expands to nothing in ordinary C++ translation units.
#if defined(__CUDACC__)
#define WATERFALL_HD __host__ __device__
#else
#define WATERFALL_HD
#endif
