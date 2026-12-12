#include "gpu_context/DeviceBuffer.h"
#include "gpu_context/GpuContext.h"

#include <cstring>
#include <utility>

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace gpu_context {

DeviceBuffer::~DeviceBuffer() {
    release();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : m_devicePtr(std::exchange(other.m_devicePtr, nullptr)),
      m_sizeBytes(std::exchange(other.m_sizeBytes, 0)),
      m_capacityBytes(std::exchange(other.m_capacityBytes, 0)),
      m_usesCuda(std::exchange(other.m_usesCuda, false)),
      m_hostFallback(std::move(other.m_hostFallback)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        release();
        m_devicePtr = std::exchange(other.m_devicePtr, nullptr);
        m_sizeBytes = std::exchange(other.m_sizeBytes, 0);
        m_capacityBytes = std::exchange(other.m_capacityBytes, 0);
        m_usesCuda = std::exchange(other.m_usesCuda, false);
        m_hostFallback = std::move(other.m_hostFallback);
    }
    return *this;
}

void DeviceBuffer::allocate(std::size_t byteSize, const GpuContext& ctx) {
    m_sizeBytes = byteSize;
    if (byteSize == 0) {
        return;
    }

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (ctx.isCudaAvailable()) {
        if (byteSize > m_capacityBytes || !m_usesCuda) {
            release();
            m_sizeBytes = byteSize;
            if (cudaMalloc(&m_devicePtr, byteSize) == cudaSuccess) {
                m_capacityBytes = byteSize;
                m_usesCuda = true;
            }
        }
        return;
    }
#else
    (void)ctx;
#endif

    m_usesCuda = false;
    if (byteSize > m_hostFallback.capacity()) {
        m_hostFallback.reserve(byteSize);
    }
    m_hostFallback.resize(byteSize);
    m_capacityBytes = m_hostFallback.capacity();
    m_devicePtr = m_hostFallback.data();
}

void DeviceBuffer::upload(const void* hostPtr, std::size_t byteSize, const GpuContext& ctx) {
    allocate(byteSize, ctx);
    if (byteSize == 0 || hostPtr == nullptr) {
        return;
    }

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_usesCuda && m_devicePtr != nullptr) {
        cudaMemcpyAsync(m_devicePtr, hostPtr, byteSize, cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(ctx.stream()));
        return;
    }
#endif

    std::memcpy(m_hostFallback.data(), hostPtr, byteSize);
    m_devicePtr = m_hostFallback.data();
}

void DeviceBuffer::release() {
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (m_usesCuda && m_devicePtr != nullptr) {
        cudaFree(m_devicePtr);
    }
#endif
    m_devicePtr = nullptr;
    m_sizeBytes = 0;
    m_capacityBytes = 0;
    m_usesCuda = false;
    m_hostFallback.clear();
}

void* DeviceBuffer::devicePtr() {
    return m_devicePtr;
}

const void* DeviceBuffer::devicePtr() const {
    return m_devicePtr;
}

std::size_t DeviceBuffer::sizeBytes() const {
    return m_sizeBytes;
}

} // namespace gpu_context
