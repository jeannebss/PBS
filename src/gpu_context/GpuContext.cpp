#include "gpu_context/GpuContext.h"

#include <cstdio>

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
// Including glad is necessary on Windows
#include <glad/glad.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#endif

namespace gpu_context {

GpuContext::~GpuContext() {
    shutdown();
}

bool GpuContext::initWithCurrentGLContext() {
    if (m_initialized) {
        return true;
    }

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    unsigned int glDeviceCount = 0;
    int glDevices[8] = {};
    cudaError_t err = cudaGLGetDevices(&glDeviceCount, glDevices, 8, cudaGLDeviceListAll);
    if (err == cudaSuccess && glDeviceCount > 0) {
        m_deviceId = glDevices[0];
    } else {
        // No current GL context (headless): the call above leaves a sticky
        // cudaErrorInvalidGraphicsContext — consume it so later error checks
        // see real faults only.
        (void)cudaGetLastError();
        int deviceCount = 0;
        if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) {
            std::fprintf(stderr, "[gpu_context] No CUDA device available; falling back to CPU staging.\n");
            m_initialized = true;
            m_cudaAvailable = false;
            return false;
        }
        m_deviceId = 0;
    }

    if (cudaSetDevice(m_deviceId) != cudaSuccess) {
        std::fprintf(stderr, "[gpu_context] cudaSetDevice(%d) failed.\n", m_deviceId);
        m_initialized = true;
        m_cudaAvailable = false;
        return false;
    }

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "[gpu_context] cudaStreamCreate failed.\n");
        m_initialized = true;
        m_cudaAvailable = false;
        return false;
    }

    m_stream = static_cast<void*>(stream);
    m_cudaAvailable = true;
    m_initialized = true;
    return true;
#else
    m_initialized = true;
    m_cudaAvailable = false;
    m_deviceId = -1;
    m_stream = nullptr;
    return false;
#endif
}

void GpuContext::shutdown() {
    if (!m_initialized) {
        return;
    }

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_stream != nullptr) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(m_stream));
        cudaStreamDestroy(static_cast<cudaStream_t>(m_stream));
        m_stream = nullptr;
    }
#endif
    m_cudaAvailable = false;
    m_deviceId = -1;
    m_initialized = false;
}

void GpuContext::synchronize() const {
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_cudaAvailable && m_stream != nullptr) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(m_stream));
    }
#endif
}

bool GpuContext::isCudaAvailable() const {
    return m_cudaAvailable;
}

int GpuContext::deviceId() const {
    return m_deviceId;
}

void* GpuContext::stream() const {
    return m_stream;
}

} // namespace gpu_context
