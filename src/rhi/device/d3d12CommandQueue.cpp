#include "compute/svo/wave41Trace.h"
#include "rhi/device/d3d12CommandQueue.h"
#include <stdexcept>

namespace rhi {
    d3d12CommandQueue::~d3d12CommandQueue() {
        if (queue && fence && fenceEvent) flush();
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

    bool d3d12CommandQueue::isFenceComplete(uint64_t fenceValue) {
        return fence->GetCompletedValue() >= fenceValue;
    }

    void d3d12CommandQueue::waitForFence(uint64_t fenceValue) {
        if (!isFenceComplete(fenceValue)) {
            const auto start = compute::svo::wave41Tracing() ? compute::svo::wave41Micros() : 0;
            fence->SetEventOnCompletion(fenceValue, fenceEvent);
            WaitForSingleObject(fenceEvent, INFINITE);
            if (start) compute::svo::tracePage("fenceWait", {}, 0, compute::svo::wave41Micros()-start);
        }
    }

    void d3d12CommandQueue::flush() {
        waitForFence(signal());
    }

    ID3D12CommandQueue* d3d12CommandQueue::getNativeQueue() const {
        return queue.Get();
    }
}
