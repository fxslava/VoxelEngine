#pragma once
#include <d3d12.h>
#include <cstdint>

namespace rhi {
    struct descriptorHandle {
        D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle{ 0 };
        D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle{ 0 };
        uint32_t index{ 0 };

        bool isValid() const { return cpuHandle.ptr != 0; }
    };

    class iLinearDescriptorAllocator {
    public:
        virtual ~iLinearDescriptorAllocator() = default;

        virtual descriptorHandle allocate(uint32_t count = 1) = 0;
        virtual void reset() = 0;
    };

    class iPoolDescriptorAllocator {
    public:
        virtual ~iPoolDescriptorAllocator() = default;

        virtual descriptorHandle allocate() = 0;
        virtual void free(const descriptorHandle& handle) = 0;
    };
}
