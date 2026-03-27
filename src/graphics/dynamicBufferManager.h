#pragma once
#include <d3d12.h>
#include <wrl.h>
#include <vector>
#include <cstdint>

namespace graphics {
    // Represents a chunk of memory handed out to the CPU to write to,
    // and the corresponding GPU address to bind to the pipeline.
    struct dynamicAllocation {
        void* cpuAddress{ nullptr };
        D3D12_GPU_VIRTUAL_ADDRESS gpuAddress{ 0 };
    };

    // =========================================
    // Single Responsibility: Manages UPLOAD memory for streaming dynamic data
    // to the GPU (Constant Buffers, dynamic vertices, etc.)
    // =========================================
    class dynamicBufferManager {
    private:
        struct frameBuffer {
            Microsoft::WRL::ComPtr<ID3D12Resource> resource;
            uint8_t* mappedCpuAddress{ nullptr };
            D3D12_GPU_VIRTUAL_ADDRESS baseGpuAddress{ 0 };
            size_t currentOffset{ 0 };
        };

        std::vector<frameBuffer> frames;
        size_t capacityPerFrame{ 0 };

    public:
        // capacityPerFrame: Total size available per frame (e.g., 2MB is usually enough for simple scenes)
        bool initialize(ID3D12Device* device, uint32_t frameCount, size_t capacityPerFrame);
        
        // Resets the allocation offset for the given frame. Call this at the start of the frame.
        void reset(uint32_t frameIndex);

        // Allocates a chunk of memory. Alignment is 256 by default (required for Constant Buffers).
        dynamicAllocation allocate(uint32_t frameIndex, size_t sizeInBytes, size_t alignment = 256);
        
        void destroy();
    };
}