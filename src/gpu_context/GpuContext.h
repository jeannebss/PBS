#pragma once

namespace gpu_context {

// Owns CUDA runtime / OpenGL interop state and a dedicated CUDA stream.
// Public header intentionally avoids <cuda_runtime.h> so C++20/GL translation units stay decoupled.
class GpuContext {
public:
    GpuContext() = default;
    ~GpuContext();

    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    // Must be called after an OpenGL context is current on the calling thread.
    bool initWithCurrentGLContext();
    void shutdown();

    void synchronize() const;
    bool isCudaAvailable() const;
    int deviceId() const;

    // Opaque cudaStream_t handle (nullptr when built without CUDA).
    void* stream() const;

private:
    bool m_initialized = false;
    bool m_cudaAvailable = false;
    int m_deviceId = -1;
    void* m_stream = nullptr;
};

} // namespace gpu_context
