#pragma once
#include "rhi/device/graphicsDevice.h"
#include "rhi/resources/gpuResource.h"
#include <d3d12.h>
#include <wrl.h>
#include <vector>

namespace rhi {
	class PipelineManager;

	class stagingManager {
    private:
        graphicsDevice* device = nullptr;
        PipelineManager* pManager = nullptr;

        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> commandAllocator;
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commandList;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> mipGenPSO;

        gpuBuffer stagingBuffer;
        uint8_t* mappedPtr = nullptr;

        size_t capacity = 0;
        size_t currentOffset = 0;
        uint64_t lastSubmittedFence = 0;

        size_t alignOffset(size_t offset, size_t alignment);

        bool uploadOversizedTexture(gpuTexture* destResource,
                                    const D3D12_SUBRESOURCE_DATA& source,
                                    uint64_t requiredSize);

    public:
        bool initialize(graphicsDevice* dev, PipelineManager* pm, size_t poolSizeInBytes = 512 * 1024 * 1024);
        void destroy();

        bool uploadBuffer(gpuBuffer* destResource, const void* data, size_t size);
        bool uploadTexture(gpuTexture* destResource, const void* data, uint32_t width, uint32_t height, uint32_t bytesPerPixel);
        void generateMips(gpuTexture* texture);

        uint64_t submit();

        void submitAndWait();
    };
}
