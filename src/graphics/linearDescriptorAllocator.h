#pragma once
#include "graphics/descriptorInterfaces.h"
#include <wrl.h>

namespace graphics {
    class linearDescriptorAllocator : public iLinearDescriptorAllocator {
    private:
        Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
        uint32_t capacity{ 0 };
        uint32_t allocatedCount{ 0 };
        uint32_t descriptorSize{ 0 };
        bool isShaderVisible{ false };

    public:
        bool initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible);
        
        descriptorHandle allocate(uint32_t count = 1) override;
        void reset() override;

        ID3D12DescriptorHeap* getHeap() const;
    };
}