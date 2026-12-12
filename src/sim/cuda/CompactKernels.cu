#include "CompactKernels.cuh"

namespace waterfall::cuda {

namespace {

constexpr int kCompactBlockSize = 256;

// Hillis-Steele inclusive scan over one block (kCompactBlockSize lanes),
// double-buffered in shared memory. Returns the inclusive prefix of lane tid.
__device__ __forceinline__ int blockInclusiveScan(int val, int* s0, int* s1) {
    const int tid = threadIdx.x;
    s0[tid] = val;
    __syncthreads();
    int* readBuf = s0;
    int* writeBuf = s1;
    for (int stride = 1; stride < kCompactBlockSize; stride <<= 1) {
        int v = readBuf[tid];
        if (tid >= stride) v += readBuf[tid - stride];
        writeBuf[tid] = v;
        __syncthreads();
        int* tmp = readBuf;
        readBuf = writeBuf;
        writeBuf = tmp;
        __syncthreads();
    }
    return readBuf[tid];
}

// Bitonic sort of parallel (key, value) arrays in shared memory, ascending
// by key. N must be a power of two; blockDim.x threads cooperate, each
// handling several compare-exchange pairs per phase.
template <int N>
__device__ __forceinline__ void bitonicSortAsc(float* keys, int* values) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < N / (2 * j); p += blockDim.x) {
                const int i = 2 * j * p;
                const bool up = ((i & k) == 0);
                const bool bad = (keys[i] > keys[i + j]);
                if (bad != up) {
                    const float tk = keys[i];
                    keys[i] = keys[i + j];
                    keys[i + j] = tk;
                    const int tv = values[i];
                    values[i] = values[i + j];
                    values[i + j] = tv;
                }
            }
            __syncthreads();
        }
    }
}

constexpr float kPosInf = 1e30f;

} // namespace

// ---------------------------------------------------------------------------
// Compaction pipeline kernels
// ---------------------------------------------------------------------------

__global__ void compactScanKernel(int capacity, const int* countPtr, const unsigned char* keep,
                                  int* tempScan, int* blockTotals) {
    __shared__ int s[2][kCompactBlockSize];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * kCompactBlockSize + tid;
    int val = 0;
    if (i < *countPtr) val = keep[i] ? 0 : 1; // removed = 1 - keep
    const int inc = blockInclusiveScan(val, s[0], s[1]);
    tempScan[i] = inc;
    if (tid == kCompactBlockSize - 1) blockTotals[blockIdx.x] = inc;
}

__global__ void compactPrefixKernel(int numBlocks, int* blockTotals, int* blockPrefix,
                                    int* countPtr, int* oldCountSlot) {
    __shared__ int s[2][kCompactBlockSize];
    const int tid = threadIdx.x;
    if (tid == 0) *oldCountSlot = *countPtr;
    int val = (tid < numBlocks) ? blockTotals[tid] : 0;
    const int inc = blockInclusiveScan(val, s[0], s[1]);
    if (tid < numBlocks) blockPrefix[tid] = inc - val; // exclusive prefix
    if (tid == numBlocks - 1) *countPtr = *countPtr - inc; // total removed
}

__global__ void compactWaterScatter(const int* oldCountSlot, const unsigned char* keep,
                                    const int* blockPrefix, const int* tempScan,
                                    const WaterBuffers& src, const WaterBuffers& dst,
                                    int srcSet, int dstSet) {
    const int n = *oldCountSlot;
    const int i = blockIdx.x * kCompactBlockSize + threadIdx.x;
    if (i >= n || !keep[i]) return;
    // Position in the compacted set = count of kept particles before i
    // = i - (removed up to and including i), with keep[i] = 1.
    const int dstIdx = blockPrefix[blockIdx.x] + (i - tempScan[i]);
    dst.x[dstSet][dstIdx] = src.x[srcSet][i];
    dst.v[dstSet][dstIdx] = src.v[srcSet][i];
    dst.a[dstSet][dstIdx] = src.a[srcSet][i];
    dst.rho[dstSet][dstIdx] = src.rho[srcSet][i];
    dst.pres[dstSet][dstIdx] = src.pres[srcSet][i];
    dst.type[dstSet][dstIdx] = src.type[srcSet][i];
}

__global__ void compactSprayScatter(const int* oldCountSlot, const unsigned char* keep,
                                    const int* blockPrefix, const int* tempScan,
                                    const SprayBuffers& src, const SprayBuffers& dst,
                                    int srcSet, int dstSet) {
    const int n = *oldCountSlot;
    const int i = blockIdx.x * kCompactBlockSize + threadIdx.x;
    if (i >= n || !keep[i]) return;
    const int dstIdx = blockPrefix[blockIdx.x] + (i - tempScan[i]);
    dst.x[dstSet][dstIdx] = src.x[srcSet][i];
    dst.v[dstSet][dstIdx] = src.v[srcSet][i];
    dst.age[dstSet][dstIdx] = src.age[srcSet][i];
}

void compactWater(cudaStream_t stream, const WaterBuffers& buf, int srcSet, int dstSet,
                  int capacity, const unsigned char* keep, int* tempScan, int* blockTotals,
                  int* blockPrefix, int* countPtr, int* oldCountSlot) {
    const dim3 grid((capacity + kCompactBlockSize - 1) / kCompactBlockSize);
    const dim3 block(kCompactBlockSize);
    compactScanKernel<<<grid, block, 0, stream>>>(capacity, countPtr, keep, tempScan,
                                                  blockTotals);
    compactPrefixKernel<<<1, block, 0, stream>>>(grid.x, blockTotals, blockPrefix, countPtr,
                                                 oldCountSlot);
    compactWaterScatter<<<grid, block, 0, stream>>>(oldCountSlot, keep, blockPrefix, tempScan,
                                                    buf, buf, srcSet, dstSet);
}

void compactSpray(cudaStream_t stream, const SprayBuffers& buf, int srcSet, int dstSet,
                  int capacity, const unsigned char* keep, int* tempScan, int* blockTotals,
                  int* blockPrefix, int* countPtr, int* oldCountSlot) {
    const dim3 grid((capacity + kCompactBlockSize - 1) / kCompactBlockSize);
    const dim3 block(kCompactBlockSize);
    compactScanKernel<<<grid, block, 0, stream>>>(capacity, countPtr, keep, tempScan,
                                                  blockTotals);
    compactPrefixKernel<<<1, block, 0, stream>>>(grid.x, blockTotals, blockPrefix, countPtr,
                                                 oldCountSlot);
    compactSprayScatter<<<grid, block, 0, stream>>>(oldCountSlot, keep, blockPrefix, tempScan,
                                                    buf, buf, srcSet, dstSet);
}

// ---------------------------------------------------------------------------
// Mark kernels
// ---------------------------------------------------------------------------

__global__ void sprayExpiryMarkKernel(const int* count, const SprayBuffers& buf, int srcSet,
                                      const Params& P, unsigned char* keep) {
    const int n = *count;
    const int i = blockIdx.x * kCompactBlockSize + threadIdx.x;
    if (i >= n) return;
    bool ok = buf.age[srcSet][i] < P.sprayLifetime;
    if (ok) {
        const float3 p = buf.x[srcSet][i];
        if (p.x < P.boxMin.x || p.x > P.boxMax.x) ok = false;
        if (P.dim > 1 && (p.y < P.boxMin.y || p.y > P.boxMax.y)) ok = false;
    }
    keep[i] = ok ? 1 : 0;
}

// Single-block basin drain: keep everything, then drop the lowest `excess`
// basin particles (x > cliffEdgeX), where
//   excess = min(count - maxParticles, basinCount)   (if count > maxParticles)
__global__ void drainBasinMarkKernel(const WaterBuffers& buf, int srcSet, const int* count,
                                     const Scene& S, const Params& P, unsigned char* keep) {
    constexpr int kMaxBasin = 2048; // must match water capacity
    const int n = *count;
    __shared__ float sY[kMaxBasin];
    __shared__ int sIdx[kMaxBasin];
    __shared__ int sCount;
    if (threadIdx.x == 0) sCount = 0;
    __syncthreads();

    for (int i = threadIdx.x; i < n; i += blockDim.x) keep[i] = 1;
    __syncthreads();

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float3 p = buf.x[srcSet][i];
        if (p.x > S.cliffEdgeX) {
            const int s = atomicAdd(&sCount, 1);
            if (s < kMaxBasin) {
                sY[s] = p.y;
                sIdx[s] = i;
            }
        }
    }
    __syncthreads();

    const int basinN = min(sCount, kMaxBasin);
    const int excess = (n > P.maxParticles) ? min(n - P.maxParticles, basinN) : 0;
    if (excess > 0) {
        // Pad unused slots to +inf so they sort to the end.
        for (int s = threadIdx.x; s < kMaxBasin; s += blockDim.x)
            if (s >= basinN) sY[s] = kPosInf;
        __syncthreads();
        bitonicSortAsc<kMaxBasin>(sY, sIdx);
        for (int k = 0; k < excess; ++k) keep[sIdx[k]] = 0;
    }
}

} // namespace waterfall::cuda
