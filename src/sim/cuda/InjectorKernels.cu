#include "InjectorKernels.cuh"

namespace waterfall::cuda {

namespace {
constexpr int kInjectorBlockSize = 256;

inline __device__ float3 toFloat3(const Vec3f& p) {
    return make_float3(p.x, p.y, p.z);
}
} // namespace

__global__ void injectPrefillKernel(const InjectArgs args) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const float xStart = args.P.flowPos.x + args.P.flowColumnGap * args.P.spacing;
    const float xEnd = args.P.flowPos.x + args.P.flowPrefillLength;
    int n = 0;
    // Double accumulation mirrors the CPU reference loop exactly.
    for (double xd = xStart; xd <= xEnd; xd += args.P.spacing) {
        const float baseY = args.scene.surfaceY(static_cast<float>(xd)) + 0.5f * args.P.spacing;
        for (int i = 0; i < args.P.flowParticleNumber; ++i) {
            args.x[n] =
                make_float3(static_cast<float>(xd), baseY + i * args.P.spacing, args.P.flowPos.z);
            args.v[n] = toFloat3(args.P.flowVelocity);
            ++n;
        }
    }
    *args.count = n;
}

__global__ void injectStepKernel(const InjectArgs args) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int n = *args.count;
    float clock = *args.clock + args.P.dt;
    int guard = 0;
    while (clock >= args.injectDt && guard < 1000) {
        if (n + args.P.flowParticleNumber > args.capacity) break; // full; retry next step
        for (int i = 0; i < args.P.flowParticleNumber; ++i) {
            args.x[n + i] = make_float3(args.P.flowPos.x,
                                        args.P.flowPos.y + i * args.P.spacing, args.P.flowPos.z);
            args.v[n + i] = toFloat3(args.P.flowVelocity);
        }
        n += args.P.flowParticleNumber;
        clock -= args.injectDt;
        ++guard;
    }
    *args.count = n;
    *args.clock = clock;
}

__global__ void injectResetClockKernel(float* clock, float injectDt) {
    *clock = injectDt;
}

__global__ void holdInletKernel(int capacity, const int* count, float3* x, float3* v,
                                const Params& P) {
    (void)capacity;
    const int i = blockIdx.x * kInjectorBlockSize + threadIdx.x;
    if (i >= *count) return;
    const float xMax = P.flowPos.x + P.flowInletLength;
    const float yMin = P.flowPos.y - 0.5f * P.spacing;
    const float yMax = P.flowPos.y + (P.flowParticleNumber - 0.5f) * P.spacing;
    if (x[i].x < xMax && x[i].y > yMin && x[i].y < yMax) {
        v[i] = toFloat3(P.flowVelocity);
    }
}

void injectPrefill(cudaStream_t stream, const InjectArgs& args) {
    injectPrefillKernel<<<1, 1, 0, stream>>>(args);
}

void injectStep(cudaStream_t stream, const InjectArgs& args) {
    injectStepKernel<<<1, 1, 0, stream>>>(args);
}

void holdInlet(cudaStream_t stream, const Params& P, int capacity, const int* count, float3* x,
               float3* v) {
    const dim3 grid((capacity + kInjectorBlockSize - 1) / kInjectorBlockSize);
    const dim3 block(kInjectorBlockSize);
    holdInletKernel<<<grid, block, 0, stream>>>(capacity, count, x, v, P);
}

} // namespace waterfall::cuda
