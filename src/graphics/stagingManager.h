#pragma once
#include "graphics/graphicsDevice.h"
#include "graphics/gpuResource.h"
#include <d3d12.h>
#include <wrl.h>
#include <vector>

namespace graphics {
    class stagingManager {
    private:
        graphicsDevice* device = nullptr;
        
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> commandAllocator;
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commandList;

        gpuBuffer stagingBuffer;
        uint8_t* mappedPtr = nullptr;
        
        size_t capacity = 0;
        size_t currentOffset = 0;

        size_t alignOffset(size_t offset, size_t alignment);

    public:
        bool initialize(graphicsDevice* dev, size_t poolSizeInBytes = 32 * 1024 * 1024);
        void destroy();

        bool uploadBuffer(gpuBuffer* destResource, const void* data, size_t size);
        bool uploadTexture(gpuTexture* destResource, const void* data, uint32_t width, uint32_t height, uint32_t bytesPerPixel);

        void submitAndWait();
    };
}