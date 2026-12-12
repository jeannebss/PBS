#pragma once
#include <cstddef>

namespace gpu_context {

class GpuContext;

// Bridges a CUDA device pointer and an OpenGL buffer object (VBO/SSBO).
// Allocates a GL buffer, registers it with cudaGraphicsGLRegisterBuffer,
// maps it to obtain a CUDA-OpenGL interop pointer, and unmaps before GL draws.
class CudaGLBuffer {
public:
    CudaGLBuffer() = default;
    ~CudaGLBuffer();

    CudaGLBuffer(const CudaGLBuffer&) = delete;
    CudaGLBuffer& operator=(const CudaGLBuffer&) = delete;

    void ensureSize(std::size_t byteSize, const GpuContext& ctx);
    void copyFromDevice(const void* srcDevicePtr, std::size_t byteSize, const GpuContext& ctx);

    void* map(const GpuContext& ctx, std::size_t* mappedBytes = nullptr);
    void unmap(const GpuContext& ctx);

    void release();

    unsigned int glHandle() const;
    std::size_t capacityBytes() const;

private:
    unsigned int m_glBuffer = 0;
    void* m_cudaResource = nullptr; // cudaGraphicsResource_t
    std::size_t m_capacityBytes = 0;
    bool m_mapped = false;
};

} // namespace gpu_context
