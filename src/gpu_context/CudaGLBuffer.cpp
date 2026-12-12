#include "gpu_context/CudaGLBuffer.h"
#include "gpu_context/GpuContext.h"

#include <glad/glad.h>

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#endif

namespace gpu_context {

CudaGLBuffer::~CudaGLBuffer() {
    release();
}

void CudaGLBuffer::ensureSize(std::size_t byteSize, const GpuContext& ctx) {
    if (byteSize == 0) {
        return;
    }

    if (m_glBuffer != 0 && byteSize <= m_capacityBytes) {
        return;
    }

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_cudaResource != nullptr) {
        cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource_t>(m_cudaResource));
        m_cudaResource = nullptr;
    }
#endif

    if (m_glBuffer == 0) {
        glGenBuffers(1, &m_glBuffer);
    }

    glBindBuffer(GL_ARRAY_BUFFER, m_glBuffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(byteSize), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    m_capacityBytes = byteSize;

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (ctx.isCudaAvailable()) {
        cudaGraphicsResource_t resource = nullptr;
        if (cudaGraphicsGLRegisterBuffer(&resource, m_glBuffer, cudaGraphicsRegisterFlagsWriteDiscard) == cudaSuccess) {
            m_cudaResource = static_cast<void*>(resource);
        }
    }
#else
    (void)ctx;
#endif
}

void CudaGLBuffer::copyFromDevice(const void* srcDevicePtr, std::size_t byteSize, const GpuContext& ctx) {
    if (byteSize == 0 || srcDevicePtr == nullptr) {
        return;
    }

    ensureSize(byteSize, ctx);

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (ctx.isCudaAvailable() && m_cudaResource != nullptr) {
        void* dstMappedPtr = map(ctx, nullptr);
        if (dstMappedPtr != nullptr) {
            cudaMemcpyAsync(dstMappedPtr, srcDevicePtr, byteSize, cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(ctx.stream()));
            unmap(ctx);
            return;
        }
    }
#endif

    // Host-staging fallback when built or running without CUDA interop.
    glBindBuffer(GL_ARRAY_BUFFER, m_glBuffer);
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(byteSize), srcDevicePtr);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void* CudaGLBuffer::map(const GpuContext& ctx, std::size_t* mappedBytes) {
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (!ctx.isCudaAvailable() || m_cudaResource == nullptr || m_mapped) {
        return nullptr;
    }
    auto resource = static_cast<cudaGraphicsResource_t>(m_cudaResource);
    auto stream = static_cast<cudaStream_t>(ctx.stream());
    if (cudaGraphicsMapResources(1, &resource, stream) != cudaSuccess) {
        return nullptr;
    }
    void* ptr = nullptr;
    std::size_t size = 0;
    if (cudaGraphicsResourceGetMappedPointer(&ptr, &size, resource) != cudaSuccess) {
        cudaGraphicsUnmapResources(1, &resource, stream);
        return nullptr;
    }
    m_mapped = true;
    if (mappedBytes != nullptr) {
        *mappedBytes = size;
    }
    return ptr;
#else
    (void)ctx;
    (void)mappedBytes;
    return nullptr;
#endif
}

void CudaGLBuffer::unmap(const GpuContext& ctx) {
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_mapped && m_cudaResource != nullptr) {
        auto resource = static_cast<cudaGraphicsResource_t>(m_cudaResource);
        auto stream = static_cast<cudaStream_t>(ctx.stream());
        cudaGraphicsUnmapResources(1, &resource, stream);
        m_mapped = false;
    }
#else
    (void)ctx;
#endif
}

void CudaGLBuffer::release() {
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_cudaResource != nullptr) {
        if (m_mapped) {
            cudaGraphicsUnmapResources(1, reinterpret_cast<cudaGraphicsResource_t*>(&m_cudaResource), nullptr);
            m_mapped = false;
        }
        cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource_t>(m_cudaResource));
        m_cudaResource = nullptr;
    }
#endif
    if (m_glBuffer != 0) {
        glDeleteBuffers(1, &m_glBuffer);
        m_glBuffer = 0;
    }
    m_capacityBytes = 0;
}

unsigned int CudaGLBuffer::glHandle() const {
    return m_glBuffer;
}

std::size_t CudaGLBuffer::capacityBytes() const {
    return m_capacityBytes;
}

} // namespace gpu_context
