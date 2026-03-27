#include "graphics/poolDescriptorAllocator.h"
#include <stdexcept>

namespace graphics {
    bool poolDescriptorAllocator::initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible) {
        capacity = maxDescriptors;
        isShaderVisible = shaderVisible;

        D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
        heapDesc.NumDescriptors = capacity;
        heapDesc.Type = type;
        heapDesc.Flags = isShaderVisible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

        if (FAILED(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)))) {
            return false;
        }

        descriptorSize = device->GetDescriptorHandleIncrementSize(type);

        // Populate the free list with all available indices
        freeIndices.reserve(capacity);
        for (uint32_t i = capacity; i > 0; --i) {
            freeIndices.push_back(i - 1);
        }

        return true;
    }

    descriptorHandle poolDescriptorAllocator::allocate() {
        if (freeIndices.empty()) {
            throw std::runtime_error("Pool descriptor heap out of memory!");
        }

        // Pop the last available index (O(1) operation)
        uint32_t allocatedIndex = freeIndices.back();
        freeIndices.pop_back();

        descriptorHandle handle;
        handle.index = allocatedIndex;
        
        handle.cpuHandle = heap->GetCPUDescriptorHandleForHeapStart();
        handle.cpuHandle.ptr += static_cast<SIZE_T>(allocatedIndex) * descriptorSize;

        if (isShaderVisible) {
            handle.gpuHandle = heap->GetGPUDescriptorHandleForHeapStart();
            handle.gpuHandle.ptr += static_cast<UINT64>(allocatedIndex) * descriptorSize;
        }

        return handle;
    }

    void poolDescriptorAllocator::free(const descriptorHandle& handle) {
        if (!handle.isValid() || handle.index >= capacity) {
            return; // Ignore invalid handles
        }

        // Return the index to the pool
        freeIndices.push_back(handle.index);
    }

    ID3D12DescriptorHeap* poolDescriptorAllocator::getHeap() const {
        return heap.Get();
    }
}