#include "rhi/device/d3d12CommandQueue.h"
#include <stdexcept>

namespace rhi {
    d3d12CommandQueue::~d3d12CommandQueue() {
        flush();
        if (fenceEvent) {
            CloseHandle(fenceEvent);
            fenceEvent = nullptr;
        }
    }

    bool d3d12CommandQueue::initialize(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type) {
        D3D12_COMMAND_QUEUE_DESC queueDesc = {};
        queueDesc.Type = type;
        queueDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;

        if (FAILED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)))) {
            return false;
        }

        if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
            return false;
        }

        fenceEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        if (!fenceEvent) {
            return false;
        }

        currentFenceValue = 0;
        return true;
    }

    void d3d12CommandQueue::executeCommandList(d3d12CommandList* commandList) {
        ID3D12CommandList* const nativeLists[] = { commandList->getNativeList() };
        queue->ExecuteCommandLists(1, nativeLists);
    }

    uint64_t d3d12CommandQueue::signal() {
        currentFenceValue++;
        queue->Signal(fence.Get(), currentFenceValue);
        return currentFenceValue;
    }

    void d3d12CommandQueue::waitForFenceValue(uint64_t fenceValue) {
        if (fence->GetCompletedValue() < fenceValue) {
            fence->SetEventOnCompletion(fenceValue, fenceEvent);
            WaitForSingleObject(fenceEvent, INFINITE);
        }
    }

    void d3d12CommandQueue::flush() {
        uint64_t fenceValueToWaitFor = signal();
        waitForFenceValue(fenceValueToWaitFor);
    }

    ID3D12CommandQueue* d3d12CommandQueue::getNativeQueue() const {
        return queue.Get();
    }
}