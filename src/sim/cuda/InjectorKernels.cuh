#pragma once

#include <cuda_runtime.h>

#include "sim/Params.h"
#include "sim/Scene.h"

namespace waterfall::cuda {

// ---------------------------------------------------------------------------
// Flow injector. All state (clock, particle count) is device-side; the CPU
// only passes parameters. One thread does the (deterministic) work so the
// result is bit-identical to the CPU reference for a given dt sequence.
// ---------------------------------------------------------------------------

struct InjectArgs {
    float* clock;      // device scalar, initialized to injectDt on reset
    int* count;        // device particle count (grows on injection)
    float3* x;         // target (active) buffer set
    float3* v;
    int capacity;
    Params P;
    Scene scene;
    float injectDt;    // flowColumnGap * spacing / |flowVelocity|
};

// Prefill the channel: columns from flowPos.x + flowColumnGap*spacing to
// flowPos.x + flowPrefillLength, flowParticleNumber particles stacked per
// column above surfaceY(x). Writes to set 0 and sets the count.
__global__ void injectPrefillKernel(const InjectArgs args);

// Advance the clock and emit whole particle columns while clock >= injectDt
// (bounded by capacity).
__global__ void injectStepKernel(const InjectArgs args);

// Reset the device clock to injectDt.
__global__ void injectResetClockKernel(float* clock, float injectDt);

// ---------------------------------------------------------------------------
// Inlet hold: particles still inside the inlet box are forced to the flow
// velocity (keeps the inflow steady while the column advances).
// ---------------------------------------------------------------------------
__global__ void holdInletKernel(int capacity, const int* count, float3* x, float3* v,
                                const Params& P);

void injectPrefill(cudaStream_t stream, const InjectArgs& args);
void injectStep(cudaStream_t stream, const InjectArgs& args);
void holdInlet(cudaStream_t stream, const Params& P, int capacity, const int* count, float3* x,
               float3* v);

} // namespace waterfall::cuda
