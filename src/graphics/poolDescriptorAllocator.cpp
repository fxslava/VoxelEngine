#include "graphics/poolDescriptorAllocator.h"
#include <stdexcept>

namespace graphics {
    bool poolDescriptorAllocator::initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible) {
        capacity = maxDescriptors;
        isShaderVisible = shaderVisible;

        D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
        heapDesc.NumDescriptors = capacity;
        heapDesc.Type = type;
        // Flags must be NONE for RTV/DSV heaps
        heapDesc.Flags = isShaderVisible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

        if (FAILED(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)))) {
            return false;
        }

        // Get hardware-specific increment size for this descriptor type
        descriptorSize = device->GetDescriptorHandleIncrementSize(type);

        // Fill free list linearly for predictable allocations (0, 1, 2...)
        freeIndices.clear();
        freeIndices.reserve(capacity);
        for (int i = capacity - 1; i >= 0; --i) {
            freeIndices.push_back(i);
        }

        return true;
    }

    descriptorHandle poolDescriptorAllocator::allocate() {
        if (freeIndices.empty()) {
            throw std::runtime_error("Descriptor Pool Overflow!");
        }

        uint32_t index = freeIndices.back();
        freeIndices.pop_back();

        descriptorHandle handle;
        handle.index = index;
        
        // SECURE CALCULATION: Never modify the handle returned by D3D12 directly
        // We take the base address and add the offset
        SIZE_T cpuPtr = heap->GetCPUDescriptorHandleForHeapStart().ptr;
        handle.cpuHandle.ptr = cpuPtr + (static_cast<SIZE_T>(index) * descriptorSize);

        if (isShaderVisible) {
            UINT64 gpuPtr = heap->GetGPUDescriptorHandleForHeapStart().ptr;
            handle.gpuHandle.ptr = gpuPtr + (static_cast<UINT64>(index) * descriptorSize);
        } else {
            handle.gpuHandle.ptr = 0;
        }

        return handle;
    }

    void poolDescriptorAllocator::free(const descriptorHandle& handle) {
        // Prevent double-free or out-of-bounds corruption
        if (handle.index >= capacity || handle.cpuHandle.ptr == 0) {
            return;
        }

        // Return index to pool
        freeIndices.push_back(handle.index);
    }
}