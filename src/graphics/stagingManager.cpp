#include "graphics/stagingManager.h"
#include <stdexcept>
#include <d3dx12/d3dx12.h>

namespace graphics {
    size_t stagingManager::alignOffset(size_t offset, size_t alignment) {
        return (offset + (alignment - 1)) & ~(alignment - 1);
    }

    bool stagingManager::initialize(graphicsDevice* dev, size_t poolSizeInBytes) {
        device = dev;
        capacity = poolSizeInBytes;
        
        auto native = device->getNativeDevice();
        native->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&commandAllocator));
        native->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, commandAllocator.Get(), nullptr, IID_PPV_ARGS(&commandList));
        commandList->Close(); // Start closed

        stagingBuffer.create(device->getAllocator(), capacity, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        mappedPtr = static_cast<uint8_t*>(stagingBuffer.map());
        return true;
    }

    bool stagingManager::uploadBuffer(gpuBuffer* dest, const void* data, size_t size) {
        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        currentOffset = alignOffset(currentOffset, 256);
        memcpy(mappedPtr + currentOffset, data, size);

        // Explicit barriers to prevent data corruption
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = dest->getNative();
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = dest->getState();
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        
        commandList->ResourceBarrier(1, &b);
        commandList->CopyBufferRegion(dest->getNative(), 0, stagingBuffer.getNative(), currentOffset, size);
        
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_GENERIC_READ;
        commandList->ResourceBarrier(1, &b);
        
        dest->setState(D3D12_RESOURCE_STATE_GENERIC_READ);
        currentOffset += size;
        return true;
    }

    bool stagingManager::uploadTexture(gpuTexture* destResource, const void* data, uint32_t width, uint32_t height, uint32_t bytesPerPixel) {
        if (!destResource || !data || width == 0 || height == 0) return false;

        ID3D12Resource* nativeTex = destResource->getNative();

        UINT64 requiredSize = GetRequiredIntermediateSize(nativeTex, 0, 1);

        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        currentOffset = alignOffset(currentOffset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);

        if (currentOffset + requiredSize > capacity) {
            submitAndWait();
            if (requiredSize > capacity) {
                throw std::runtime_error("Texture is too large for the current Staging Buffer pool size!");
            }
        }

        D3D12_SUBRESOURCE_DATA texData = {};
        texData.pData = data;
        texData.RowPitch = static_cast<LONG_PTR>(width * bytesPerPixel); 
        texData.SlicePitch = texData.RowPitch * height;                  

        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = nativeTex;
        barrier.Transition.StateBefore = destResource->getState();
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        if (barrier.Transition.StateBefore != barrier.Transition.StateAfter) {
            commandList->ResourceBarrier(1, &barrier);
            destResource->setState(D3D12_RESOURCE_STATE_COPY_DEST);
        }

        UpdateSubresources(
            commandList.Get(), 
            nativeTex, 
            stagingBuffer.getNative(), 
            currentOffset, 
            0, 1, &texData
        );

        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        commandList->ResourceBarrier(1, &barrier);
        destResource->setState(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        currentOffset += requiredSize;

        return true;
    }

    void stagingManager::submitAndWait() {
        if (currentOffset == 0) return;
        commandList->Close();
        ID3D12CommandList* lists[] = { commandList.Get() };
        device->getMainQueue()->getNativeQueue()->ExecuteCommandLists(1, lists);
        device->flush(); // Block CPU until GPU finishes copying
        currentOffset = 0;
    }

    void stagingManager::destroy() {
        if (mappedPtr) {
            stagingBuffer.unmap();
            mappedPtr = nullptr;
        }
        stagingBuffer.attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        commandList.Reset();
        commandAllocator.Reset();
    }
}