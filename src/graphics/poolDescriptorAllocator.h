#pragma once
#include "graphics/descriptorInterfaces.h"
#include <wrl.h>
#include <vector>
#include <d3d12.h>

namespace graphics {
    class poolDescriptorAllocator : public iPoolDescriptorAllocator {
    private:
        Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
        std::vector<uint32_t> freeIndices;
        
        uint32_t capacity{ 0 };
        uint32_t descriptorSize{ 0 };
        bool isShaderVisible{ false };

        // Helper to get the base address safely
        D3D12_CPU_DESCRIPTOR_HANDLE getCpuStart() const { return heap->GetCPUDescriptorHandleForHeapStart(); }
        D3D12_GPU_DESCRIPTOR_HANDLE getGpuStart() const { return heap->GetGPUDescriptorHandleForHeapStart(); }

    public:
        bool initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible);
        
        descriptorHandle allocate() override;
        void free(const descriptorHandle& handle) override;

        ID3D12DescriptorHeap* getHeap() const { return heap.Get(); }
    };
}