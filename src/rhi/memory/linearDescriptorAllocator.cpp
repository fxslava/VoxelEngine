#include "rhi/memory/linearDescriptorAllocator.h"
#include <stdexcept>
#include <d3d12.h>

namespace rhi {
    bool linearDescriptorAllocator::initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible) {
        capacity = maxDescriptors;
        allocatedCount = 0;
        isShaderVisible = shaderVisible;

        D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
        heapDesc.NumDescriptors = capacity;
        heapDesc.Type = type;
        heapDesc.Flags = isShaderVisible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

        if (FAILED(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)))) {
            return false;
        }

        descriptorSize = device->GetDescriptorHandleIncrementSize(type);
        return true;
    }

    descriptorHandle linearDescriptorAllocator::allocate(uint32_t count) {
        if (allocatedCount + count > capacity) {
            throw std::runtime_error("Linear descriptor heap out of memory!");
        }

        descriptorHandle handle;
        handle.index = allocatedCount;
        
        handle.cpuHandle = heap->GetCPUDescriptorHandleForHeapStart();
        handle.cpuHandle.ptr += static_cast<SIZE_T>(allocatedCount) * descriptorSize;

        if (isShaderVisible) {
            handle.gpuHandle = heap->GetGPUDescriptorHandleForHeapStart();
            handle.gpuHandle.ptr += static_cast<UINT64>(allocatedCount) * descriptorSize;
        }

        allocatedCount += count;
        return handle;
    }

    void linearDescriptorAllocator::reset() {
        allocatedCount = 0;
    }

    ID3D12DescriptorHeap* linearDescriptorAllocator::getHeap() const {
        return heap.Get();
    }
}