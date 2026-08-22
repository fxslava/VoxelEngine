#include "rhi/memory/poolDescriptorAllocator.h"
#include "core/logger.h"
#include <stdexcept>

namespace {
    const char* heapTypeName(D3D12_DESCRIPTOR_HEAP_TYPE type) {
        switch (type) {
        case D3D12_DESCRIPTOR_HEAP_TYPE_RTV:         return "RTV";
        case D3D12_DESCRIPTOR_HEAP_TYPE_DSV:         return "DSV";
        case D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: return "CBV_SRV_UAV";
        case D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER:     return "SAMPLER";
        default:                                     return "UNKNOWN";
        }
    }
}

namespace rhi {
    bool poolDescriptorAllocator::initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible) {
        capacity = maxDescriptors;
        isShaderVisible = shaderVisible;
        heapType = type;

        D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
        heapDesc.NumDescriptors = capacity;
        heapDesc.Type = type;

        heapDesc.Flags = isShaderVisible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

        if (FAILED(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)))) {
            return false;
        }

        descriptorSize = device->GetDescriptorHandleIncrementSize(type);

        freeIndices.clear();
        freeIndices.reserve(capacity);
        for (int i = static_cast<int>(capacity) - 1; i >= 0; --i) {
            freeIndices.push_back(static_cast<uint32_t>(i));
        }

        allocatedFlags.assign(capacity, false);
        liveCount = 0;
        peakLiveCount = 0;

        return true;
    }

    descriptorHandle poolDescriptorAllocator::allocate() {
        if (freeIndices.empty()) {
            LOG_ERROR("[Descriptors] {} heap exhausted: all {} slots are live (peak {}). "
                      "Either a view is being leaked or the heap is undersized.",
                      heapTypeName(heapType), capacity, peakLiveCount);
            throw std::runtime_error("Descriptor Pool Overflow!");
        }

        uint32_t index = freeIndices.back();
        freeIndices.pop_back();
        allocatedFlags[index] = true;

        ++liveCount;
        if (liveCount > peakLiveCount) peakLiveCount = liveCount;

        descriptorHandle handle;
        handle.index = index;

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
        if (handle.index >= capacity || handle.cpuHandle.ptr == 0) {
            return;
        }

        if (!allocatedFlags[handle.index]) {
            LOG_WARN("[Descriptors] Ignoring a double free of {} slot {}.",
                     heapTypeName(heapType), handle.index);
            return;
        }

        allocatedFlags[handle.index] = false;
        if (liveCount > 0) --liveCount;

        freeIndices.push_back(handle.index);
    }
}
