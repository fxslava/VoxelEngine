#include "graphics/dynamicBufferManager.h"
#include <stdexcept>
#include <algorithm>

namespace graphics {
    bool dynamicBufferManager::initialize(ID3D12Device* device, uint32_t frameCount, size_t capacity) {
        capacityPerFrame = capacity;
        frames.resize(frameCount);

        // Standard properties for an UPLOAD heap
        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_UPLOAD;
        heapProps.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        heapProps.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        heapProps.CreationNodeMask = 1;
        heapProps.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC bufferDesc = {};
        bufferDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bufferDesc.Alignment = 0;
        bufferDesc.Width = capacityPerFrame;
        bufferDesc.Height = 1;
        bufferDesc.DepthOrArraySize = 1;
        bufferDesc.MipLevels = 1;
        bufferDesc.Format = DXGI_FORMAT_UNKNOWN;
        bufferDesc.SampleDesc.Count = 1;
        bufferDesc.SampleDesc.Quality = 0;
        bufferDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        bufferDesc.Flags = D3D12_RESOURCE_FLAG_NONE;

        for (uint32_t i = 0; i < frameCount; ++i) {
            if (FAILED(device->CreateCommittedResource(
                &heapProps,
                D3D12_HEAP_FLAG_NONE,
                &bufferDesc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                nullptr,
                IID_PPV_ARGS(&frames[i].resource)))) {
                return false;
            }

            // Persistently map the buffer. In DX12, it is perfectly fine and recommended 
            // to keep UPLOAD buffers mapped for the lifetime of the application.
            D3D12_RANGE readRange = { 0, 0 }; // CPU won't read this
            if (FAILED(frames[i].resource->Map(0, &readRange, reinterpret_cast<void**>(&frames[i].mappedCpuAddress)))) {
                return false;
            }

            frames[i].baseGpuAddress = frames[i].resource->GetGPUVirtualAddress();
            frames[i].currentOffset = 0;
        }

        return true;
    }

    void dynamicBufferManager::reset(uint32_t frameIndex) {
        if (frameIndex < frames.size()) {
            frames[frameIndex].currentOffset = 0;
        }
    }

    dynamicAllocation dynamicBufferManager::allocate(uint32_t frameIndex, size_t sizeInBytes, size_t alignment) {
        if (frameIndex >= frames.size()) {
            throw std::runtime_error("Invalid frame index in dynamic allocator.");
        }

        frameBuffer& frame = frames[frameIndex];

        // Calculate aligned size. 
        // Bitwise magic: (size + (alignment - 1)) & ~(alignment - 1)
        size_t alignedSize = (sizeInBytes + (alignment - 1)) & ~(alignment - 1);

        if (frame.currentOffset + alignedSize > capacityPerFrame) {
            throw std::runtime_error("Dynamic buffer out of memory for this frame! Increase capacity.");
        }

        dynamicAllocation allocation;
        allocation.cpuAddress = frame.mappedCpuAddress + frame.currentOffset;
        allocation.gpuAddress = frame.baseGpuAddress + frame.currentOffset;

        // Advance the offset for the next allocation
        frame.currentOffset += alignedSize;

        return allocation;
    }

    void dynamicBufferManager::destroy() {
        for (auto& frame : frames) {
            if (frame.resource) {
                frame.resource->Unmap(0, nullptr);
                frame.resource.Reset();
            }
        }
        frames.clear();
    }
}