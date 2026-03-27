#pragma once
#include <d3d12.h>
#include <cstdint>

namespace graphics {
    // Represents an allocated descriptor
    struct descriptorHandle {
        D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle{ 0 };
        D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle{ 0 };
        uint32_t index{ 0 };
        
        bool isValid() const { return cpuHandle.ptr != 0; }
    };

    // =========================================
    // Interface for per-frame / dynamic allocations (Bump Allocator)
    // =========================================
    class iLinearDescriptorAllocator {
    public:
        virtual ~iLinearDescriptorAllocator() = default;
        // Can allocate multiple contiguous descriptors
        virtual descriptorHandle allocate(uint32_t count = 1) = 0;
        virtual void reset() = 0;
    };

    // =========================================
    // Interface for persistent / static allocations (Free-List/Pool Allocator)
    // =========================================
    class iPoolDescriptorAllocator {
    public:
        virtual ~iPoolDescriptorAllocator() = default;
        // Allocates a single descriptor (avoids fragmentation issues)
        virtual descriptorHandle allocate() = 0;
        virtual void free(const descriptorHandle& handle) = 0;
    };
}