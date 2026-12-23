#pragma once

#include "gpu_context/GpuContext.h"
#include "sim/Types.h"

#include <cstddef>
#include <string>

class CudaGLBuffer {
public:
    CudaGLBuffer() = default;
    ~CudaGLBuffer();

    CudaGLBuffer(const CudaGLBuffer&) = delete;
    CudaGLBuffer& operator=(const CudaGLBuffer&) = delete;

    bool create(GpuContext& context, std::size_t capacityBytes,
                std::string& error, bool registerWithCuda = true);
    bool upload(const FloatArrayView& view, std::string& error);
    bool release(std::string& error);

    unsigned int handle() const;
    bool supportsDeviceUpload() const;

private:
    bool ensureCapacity(std::size_t bytes, std::string& error);

    GpuContext* context = nullptr;
    unsigned int buffer = 0;
    std::size_t capacity = 0;
    bool deviceUpload = false;
    bool registerWithCuda = true;
};
