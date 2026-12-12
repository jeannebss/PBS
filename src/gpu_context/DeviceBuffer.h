#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpu_context {

class GpuContext;

// Owns a flat allocation in CUDA device memory (with a host-memory fallback when CUDA is unavailable).
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void allocate(std::size_t byteSize, const GpuContext& ctx);
    void upload(const void* hostPtr, std::size_t byteSize, const GpuContext& ctx);
    void release();

    void* devicePtr();
    const void* devicePtr() const;
    std::size_t sizeBytes() const;

private:
    void* m_devicePtr = nullptr;
    std::size_t m_sizeBytes = 0;
    std::size_t m_capacityBytes = 0;
    bool m_usesCuda = false;
    std::vector<std::uint8_t> m_hostFallback;
};

} // namespace gpu_context
