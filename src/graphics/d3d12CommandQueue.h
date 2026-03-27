#pragma once
#include "graphics/commandInterfaces.h"
#include <d3d12.h>
#include <wrl.h>

namespace graphics {
    class d3d12CommandQueue : public iCommandQueue {
    private:
        Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
        Microsoft::WRL::ComPtr<ID3D12Fence> fence;
        
        HANDLE fenceEvent{ nullptr };
        uint64_t currentFenceValue{ 0 };

    public:
        ~d3d12CommandQueue();

        bool initialize(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type);

        void executeCommandList(iCommandList* commandList) override;
        uint64_t signal() override;
        void waitForFenceValue(uint64_t fenceValue) override;
        void flush() override;

        ID3D12CommandQueue* getNativeQueue() const;
    };
}