#include "gpu_context/CudaGLBuffer.h"

#include <glad/glad.h>

#include <cstdio>
#include <limits>
#include <utility>

namespace {

bool checkGlError(const char* operation, std::string& error) {
    std::string errors;
    for (GLenum status = glGetError(); status != GL_NO_ERROR;
         status = glGetError()) {
        if (!errors.empty())
            errors += ", ";
        errors += std::to_string(status);
    }
    if (errors.empty())
        return true;
    error = std::string(operation) + " failed with OpenGL error(s) " + errors;
    return false;
}

void reportPendingGlErrors(const char* operation) {
    for (GLenum status = glGetError(); status != GL_NO_ERROR;
         status = glGetError()) {
        std::fprintf(stderr, "%s: pre-existing OpenGL error %u\n", operation,
                     static_cast<unsigned int>(status));
    }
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
    reportPendingGlErrors("Before OpenGL buffer creation");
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
    reportPendingGlErrors("Before OpenGL buffer resize");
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
        error = "View size overflows the OpenGL buffer byte count (view length: " +
                std::to_string(view.length) + " floats; buffer capacity: " +
                std::to_string(capacity) + " bytes)";
        return false;
    }
    const std::size_t bytes = view.length * sizeof(float);
    const auto appendViewDetails = [&] {
        error += " (view length: " + std::to_string(view.length) +
                 " floats, " + std::to_string(bytes) +
                 " bytes; buffer capacity: " + std::to_string(capacity) +
                 " bytes)";
    };
    if (!ensureCapacity(bytes, error)) {
        appendViewDetails();
        return false;
    }

    if (view.memorySpace == MemorySpace::ComputeDevice) {
        if (!deviceUpload) {
            error = "CUDA/OpenGL interop is unavailable for this buffer";
            appendViewDetails();
            return false;
        }
        if (!context->copyDeviceToBuffer(buffer, view.data, bytes, error)) {
            appendViewDetails();
            return false;
        }
        return true;
    }
    if (view.memorySpace != MemorySpace::Host) {
        error = "Unsupported view memory space";
        appendViewDetails();
        return false;
    }
    if (!view.data && bytes != 0) {
        error = "Host view contains a null source pointer";
        appendViewDetails();
        return false;
    }
    if (bytes != 0) {
        reportPendingGlErrors("Before host view upload");
        glBindBuffer(GL_ARRAY_BUFFER, buffer);
        if (!checkGlError("Bind OpenGL buffer for host upload", error)) {
            appendViewDetails();
            return false;
        }
        glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes),
                        view.data);
        if (!checkGlError("Upload host view to OpenGL buffer", error)) {
            appendViewDetails();
            return false;
        }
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
        reportPendingGlErrors("Before OpenGL buffer deletion");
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
