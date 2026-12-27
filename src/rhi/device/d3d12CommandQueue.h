#pragma once
#include "d3d12CommandList.h"
#include "rhi/dxHelper.h"
#include <mutex>

namespace rhi {
    class d3d12CommandQueue {
    private:
        Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
        Microsoft::WRL::ComPtr<ID3D12Fence> fence;

        std::mutex signalMutex;
        uint64_t currentFenceValue{ 0 };

    public:
        ~d3d12CommandQueue();

        bool initialize(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type);

        void executeCommandList(d3d12CommandList* commandList);

        uint64_t signal();
        bool isFenceComplete(uint64_t fenceValue);
        void waitForFence(uint64_t fenceValue);

        void flush();

        ID3D12CommandQueue* getNativeQueue() const;
    };
}
