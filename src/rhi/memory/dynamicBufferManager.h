#pragma once
#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl.h>
#include <vector>

namespace rhi {
    struct dynamicAllocation {
        void* cpuAddress{ nullptr };
        D3D12_GPU_VIRTUAL_ADDRESS gpuAddress{ 0 };
        ID3D12Resource* resource{ nullptr }; 
        size_t offset{ 0 };
    };

    class dynamicBufferManager {
    private:
        struct frameBuffer {
            Microsoft::WRL::ComPtr<ID3D12Resource> resource;
            Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation; // Physical memory handle
            uint8_t* mappedCpuAddress{ nullptr };
            D3D12_GPU_VIRTUAL_ADDRESS baseGpuAddress{ 0 };
            size_t currentOffset{ 0 };
        };

        std::vector<frameBuffer> frames;
        size_t capacityPerFrame{ 0 };

    public:
        // Changed to use D3D12MA::Allocator for isolated memory
        bool initialize(D3D12MA::Allocator* allocator, uint32_t frameCount, size_t capacityPerFrame);
        void reset(uint32_t frameIndex);
        dynamicAllocation allocate(uint32_t frameIndex, size_t sizeInBytes, size_t alignment = 256);
        void destroy();
    };
}