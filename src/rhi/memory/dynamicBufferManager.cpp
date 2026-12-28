#include "rhi/memory/dynamicBufferManager.h"
#include "core/resourceTrace.h"
#include <stdexcept>
#include <string>

namespace rhi {
    bool dynamicBufferManager::initialize(D3D12MA::Allocator* allocator, uint32_t frameCount, size_t capacity) {
        capacityPerFrame = capacity;
        frames.resize(frameCount);

        D3D12_RESOURCE_DESC bufferDesc = {};
        bufferDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bufferDesc.Width = capacityPerFrame;
        bufferDesc.Height = 1;
        bufferDesc.DepthOrArraySize = 1;
        bufferDesc.MipLevels = 1;
        bufferDesc.Format = DXGI_FORMAT_UNKNOWN;
        bufferDesc.SampleDesc.Count = 1;
        bufferDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        D3D12MA::ALLOCATION_DESC allocDesc = {};
        allocDesc.HeapType = D3D12_HEAP_TYPE_UPLOAD;

        for (uint32_t i = 0; i < frameCount; ++i) {
            if (FAILED(allocator->CreateResource(&allocDesc, &bufferDesc, D3D12_RESOURCE_STATE_GENERIC_READ,
                nullptr, &frames[i].allocation, IID_PPV_ARGS(&frames[i].resource)))) {
                return false;
            }

            resourceTrace::track(frames[i].resource.Get(), "Dynamic constants", frames[i].allocation->GetSize());
            D3D12_RANGE readRange = { 0, 0 };
            if (FAILED(frames[i].resource->Map(0, &readRange,
                    reinterpret_cast<void**>(&frames[i].mappedCpuAddress)))) return false;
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
        frameBuffer& frame = frames[frameIndex];

        size_t startOffset = (frame.currentOffset + (alignment - 1)) & ~(alignment - 1);
        size_t alignedSize = (sizeInBytes + (alignment - 1)) & ~(alignment - 1);

        if (startOffset + alignedSize > capacityPerFrame) {
            throw std::runtime_error("Dynamic OOM");
        }

        dynamicAllocation allocation;
        allocation.cpuAddress = frame.mappedCpuAddress + startOffset;
        allocation.gpuAddress = frame.baseGpuAddress + startOffset;
        allocation.resource = frame.resource.Get();
        allocation.offset = startOffset;
        frame.currentOffset = startOffset + alignedSize;

        return allocation;
    }

    void dynamicBufferManager::destroy() {
        for (auto& frame : frames) {
            if (frame.resource) {
                frame.resource->Unmap(0, nullptr);
                frame.resource.Reset();
                frame.allocation.Reset();
            }
        }
        frames.clear();
    }
}
