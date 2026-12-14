#include "gpu_context/CudaGLBuffer.h"

#include <glad/glad.h>

#include <cstdio>
#include <limits>
#include <utility>

namespace {

bool checkGlError(const char* operation, std::string& error) {
    const GLenum status = glGetError();
    if (status == GL_NO_ERROR)
        return true;
    error = std::string(operation) + " failed with OpenGL error " +
            std::to_string(status);
    return false;
}

} // namespace

CudaGLBuffer::~CudaGLBuffer() {
    std::string error;
    if (!release(error) && !error.empty())
        std::fprintf(stderr, "OpenGL buffer cleanup failed: %s\n",
                     error.c_str());
}

bool CudaGLBuffer::create(GpuContext& gpuContext,
                          std::size_t capacityBytes,
                          std::string& error, bool registerWithCuda) {
    error.clear();
    if (buffer != 0) {
        error = "OpenGL buffer is already created";
        return false;
    }
    if (capacityBytes > static_cast<std::size_t>(
                           std::numeric_limits<GLsizeiptr>::max())) {
        error = "OpenGL buffer size exceeds GLsizeiptr";
        return false;
    }
    context = &gpuContext;
    this->registerWithCuda = registerWithCuda;
    glGenBuffers(1, &buffer);
    if (buffer == 0) {
        error = "OpenGL failed to allocate a buffer object";
        return false;
    }
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(capacityBytes),
                 nullptr, GL_DYNAMIC_DRAW);
    if (!checkGlError("Allocate OpenGL buffer", error)) {
        release(error);
        return false;
    }
    capacity = capacityBytes;
    if (registerWithCuda && context->interopAvailable()) {
        std::string registrationError;
        deviceUpload = context->registerBuffer(buffer, registrationError);
        if (!deviceUpload)
            error = std::move(registrationError);
    }
    return true;
}

bool CudaGLBuffer::ensureCapacity(std::size_t bytes, std::string& error) {
    if (bytes <= capacity)
        return true;
    if (bytes > static_cast<std::size_t>(
                    std::numeric_limits<GLsizeiptr>::max())) {
        error = "OpenGL buffer size exceeds GLsizeiptr";
        return false;
    }
    if (deviceUpload) {
        if (!context->unregisterBuffer(buffer, error)) {
            return false;
        }
        deviceUpload = false;
    }
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes),
                 nullptr, GL_DYNAMIC_DRAW);
    if (!checkGlError("Resize OpenGL buffer", error))
        return false;
    capacity = bytes;
    if (registerWithCuda && context->interopAvailable()) {
        std::string registrationError;
        deviceUpload = context->registerBuffer(buffer, registrationError);
        if (!deviceUpload)
            error = std::move(registrationError);
    }
    return true;
}

bool CudaGLBuffer::upload(const FloatArrayView& view, std::string& error) {
    error.clear();
    if (view.length > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        error = "View size overflows the OpenGL buffer byte count";
        return false;
    }
    const std::size_t bytes = view.length * sizeof(float);
    if (!ensureCapacity(bytes, error))
        return false;

    if (view.memorySpace == MemorySpace::ComputeDevice) {
        if (!deviceUpload) {
            error = "CUDA/OpenGL interop is unavailable for this buffer";
            return false;
        }
        return context->copyDeviceToBuffer(buffer, view.data, bytes, error);
    }
    if (view.memorySpace != MemorySpace::Host) {
        error = "Unsupported view memory space";
        return false;
    }
    if (!view.data && bytes != 0) {
        error = "Host view contains a null source pointer";
        return false;
    }
    if (bytes != 0) {
        glBindBuffer(GL_ARRAY_BUFFER, buffer);
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes),
                        view.data);
        if (!checkGlError("Upload host view to OpenGL buffer", error))
            return false;
    }
    return true;
}

bool CudaGLBuffer::release(std::string& error) {
    error.clear();
    if (buffer == 0) {
        context = nullptr;
        capacity = 0;
        deviceUpload = false;
        registerWithCuda = true;
        return true;
    }
    bool success = true;
    if (deviceUpload && context) {
        success = context->unregisterBuffer(buffer, error);
        if (success)
            deviceUpload = false;
    }
    if (buffer != 0 && success) {
        glDeleteBuffers(1, &buffer);
        buffer = 0;
        capacity = 0;
        context = nullptr;
        registerWithCuda = true;
        success = checkGlError("Delete OpenGL buffer", error);
    }
    return success;
}

unsigned int CudaGLBuffer::handle() const {
    return buffer;
}

bool CudaGLBuffer::supportsDeviceUpload() const {
    return deviceUpload;
}
