#include "gpu_context/GpuContext.h"

#include <cstdio>
#include <unordered_map>

#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
#include <glad/glad.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#endif

struct GpuContext::Impl {
    bool initialized = false;
    bool available = false;
    std::string reason;
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    std::unordered_map<unsigned int, cudaGraphicsResource*> buffers;
#endif
};

GpuContext::GpuContext() : impl(std::make_unique<Impl>()) {}

GpuContext::~GpuContext() {
    std::string error;
    if (!shutdown(error) && !error.empty())
        std::fprintf(stderr, "CUDA/OpenGL cleanup failed: %s\n", error.c_str());
}

bool GpuContext::initialize() {
    if (impl->initialized)
        return impl->available;
    impl->initialized = true;
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    unsigned int deviceCount = 0;
    int device = -1;
    const cudaError_t query = cudaGLGetDevices(
        &deviceCount, &device, 1, cudaGLDeviceListAll);
    if (query != cudaSuccess) {
        impl->reason = std::string("CUDA/OpenGL device matching failed: ") +
                       cudaGetErrorString(query);
        cudaGetLastError();
        return false;
    }
    if (deviceCount == 0) {
        impl->reason = "No CUDA device is associated with the current OpenGL context";
        return false;
    }
    const cudaError_t selection = cudaSetDevice(device);
    if (selection != cudaSuccess) {
        impl->reason = std::string("Select the OpenGL-matched CUDA device: ") +
                       cudaGetErrorString(selection);
        cudaGetLastError();
        return false;
    }
    impl->available = true;
    return true;
#else
    impl->reason = "CUDA/OpenGL interop is not enabled in this executable";
    return false;
#endif
}

bool GpuContext::interopAvailable() const {
    return impl->available;
}

const std::string& GpuContext::unavailableReason() const {
    return impl->reason;
}

bool GpuContext::registerBuffer(unsigned int buffer, std::string& error) {
    error.clear();
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    if (!impl->available) {
        error = impl->reason;
        return false;
    }
    if (impl->buffers.contains(buffer))
        return true;
    cudaGraphicsResource* resource = nullptr;
    const cudaError_t status = cudaGraphicsGLRegisterBuffer(
        &resource, buffer, cudaGraphicsRegisterFlagsWriteDiscard);
    if (status != cudaSuccess) {
        error = std::string("Register OpenGL buffer with CUDA: ") +
                cudaGetErrorString(status);
        cudaGetLastError();
        return false;
    }
    impl->buffers.emplace(buffer, resource);
    return true;
#else
    (void)buffer;
    error = impl->reason;
    return false;
#endif
}

bool GpuContext::unregisterBuffer(unsigned int buffer, std::string& error) {
    error.clear();
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    const auto found = impl->buffers.find(buffer);
    if (found == impl->buffers.end())
        return true;
    const cudaError_t status = cudaGraphicsUnregisterResource(found->second);
    if (status != cudaSuccess) {
        error = std::string("Unregister OpenGL buffer from CUDA: ") +
                cudaGetErrorString(status);
        cudaGetLastError();
        return false;
    }
    impl->buffers.erase(found);
    return true;
#else
    (void)buffer;
    (void)error;
    return true;
#endif
}

bool GpuContext::copyDeviceToBuffer(unsigned int buffer, const void* source,
                                    std::size_t bytes, std::string& error) {
    error.clear();
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    const auto found = impl->buffers.find(buffer);
    if (found == impl->buffers.end()) {
        error = "OpenGL buffer is not registered for CUDA interop";
        return false;
    }
    if (!source && bytes != 0) {
        error = "CUDA device view contains a null source pointer";
        return false;
    }
    cudaGraphicsResource* resource = found->second;
    cudaError_t status = cudaGraphicsMapResources(1, &resource, nullptr);
    if (status != cudaSuccess) {
        error = std::string("Map OpenGL buffer for CUDA: ") +
                cudaGetErrorString(status);
        cudaGetLastError();
        return false;
    }

    void* destination = nullptr;
    std::size_t capacity = 0;
    status = cudaGraphicsResourceGetMappedPointer(
        &destination, &capacity, resource);
    if (status != cudaSuccess) {
        error = std::string("Get mapped OpenGL buffer pointer: ") +
                cudaGetErrorString(status);
        cudaGetLastError();
    } else if (bytes > capacity) {
        error = "Mapped OpenGL buffer is smaller than the CUDA view";
    } else if (bytes != 0) {
        status = cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToDevice);
        if (status != cudaSuccess) {
            error = std::string("Copy CUDA view into OpenGL buffer: ") +
                    cudaGetErrorString(status);
            cudaGetLastError();
        }
    }

    const cudaError_t unmap = cudaGraphicsUnmapResources(1, &resource, nullptr);
    if (unmap != cudaSuccess) {
        const std::string unmapError =
            std::string("Unmap OpenGL buffer after CUDA upload: ") +
            cudaGetErrorString(unmap);
        if (!error.empty())
            error += "; ";
        error += unmapError;
        cudaGetLastError();
    }
    return error.empty();
#else
    (void)buffer;
    (void)source;
    (void)bytes;
    error = impl->reason;
    return false;
#endif
}

bool GpuContext::shutdown(std::string& error) {
    error.clear();
#if defined(WATERFALL_HAS_CUDA) && WATERFALL_HAS_CUDA
    bool success = true;
    for (auto it = impl->buffers.begin(); it != impl->buffers.end();) {
        const cudaError_t status = cudaGraphicsUnregisterResource(it->second);
        if (status != cudaSuccess) {
            if (!error.empty())
                error += "; ";
            error += std::string("Unregister OpenGL buffer during shutdown: ") +
                     cudaGetErrorString(status);
            cudaGetLastError();
            success = false;
            ++it;
        } else {
            it = impl->buffers.erase(it);
        }
    }
    impl->available = false;
    return success;
#else
    (void)error;
    return true;
#endif
}
