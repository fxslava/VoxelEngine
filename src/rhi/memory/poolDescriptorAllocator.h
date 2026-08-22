#pragma once
#include "descriptorInterfaces.h"
#include <wrl.h>
#include <vector>
#include <d3d12.h>

namespace rhi {
    class poolDescriptorAllocator : public iPoolDescriptorAllocator {
    private:
        Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
        std::vector<uint32_t> freeIndices;

        std::vector<bool> allocatedFlags;

        uint32_t capacity{ 0 };
        uint32_t descriptorSize{ 0 };
        uint32_t liveCount{ 0 };
        uint32_t peakLiveCount{ 0 };
        bool isShaderVisible{ false };

        D3D12_DESCRIPTOR_HEAP_TYPE heapType{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV };

        D3D12_CPU_DESCRIPTOR_HANDLE getCpuStart() const { return heap->GetCPUDescriptorHandleForHeapStart(); }
        D3D12_GPU_DESCRIPTOR_HANDLE getGpuStart() const { return heap->GetGPUDescriptorHandleForHeapStart(); }

    public:
        bool initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible);

        descriptorHandle allocate() override;
        void free(const descriptorHandle& handle) override;

        ID3D12DescriptorHeap* getHeap() const { return heap.Get(); }

        uint32_t getCapacity() const { return capacity; }
        uint32_t getLiveCount() const { return liveCount; }
        uint32_t getFreeCount() const { return static_cast<uint32_t>(freeIndices.size()); }

        uint32_t getPeakLiveCount() const { return peakLiveCount; }
    };
}
