#pragma once

#include <cstddef>
#include <memory>
#include <string>

class GpuContext {
public:
    GpuContext();
    ~GpuContext();

    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    bool initialize();
    bool interopAvailable() const;
    const std::string& unavailableReason() const;
    bool registerBuffer(unsigned int buffer, std::string& error);
    bool unregisterBuffer(unsigned int buffer, std::string& error);
    bool copyDeviceToBuffer(unsigned int buffer, const void* source,
                            std::size_t bytes, std::string& error);
    bool shutdown(std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
