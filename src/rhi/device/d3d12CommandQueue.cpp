#include "compute/svo/wave41Trace.h"
#include "rhi/device/d3d12CommandQueue.h"
#include <stdexcept>
#include <atomic>

namespace rhi {
    namespace presentationProbe {
        // Only the editor's graphics queue is enrolled. An asset upload may
        // signal it on another thread. Mirror successful signals while the
        // existing lock still orders them, never poll currentFenceValue.
        static std::atomic<d3d12CommandQueue*> monitored{nullptr};
        static std::atomic<uint64_t> lastSignal{0};
        static ID3D12Fence* trackedFence = nullptr; // borrowed on the device owner thread

        void watch(d3d12CommandQueue* queue) noexcept {
            trackedFence = nullptr;
            lastSignal.store(0, std::memory_order_relaxed);
            monitored.store(queue, std::memory_order_release);
        }

        bool watching(d3d12CommandQueue* queue) noexcept {
            return monitored.load(std::memory_order_acquire) == queue;
        }

        void snapshot(uint64_t& issued, uint64_t& completed) noexcept {
            completed = trackedFence ? trackedFence->GetCompletedValue() : 0;
            issued = lastSignal.load(std::memory_order_acquire);
        }
    }

    d3d12CommandQueue::~d3d12CommandQueue() {
        if (queue && fence) flush();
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

        currentFenceValue = 0;
        if (presentationProbe::watching(this)) presentationProbe::trackedFence = fence.Get();
        return true;
    }

    void d3d12CommandQueue::executeCommandList(d3d12CommandList* commandList) {
        ID3D12CommandList* const nativeLists[] = { commandList->getNativeList() };
        queue->ExecuteCommandLists(1, nativeLists);
    }

    uint64_t d3d12CommandQueue::signal() {
        // Asset uploads and presentation can signal the same queue. Reserve
        // and submit as one operation so the queue never sees a lower value.
        std::lock_guard lock(signalMutex);
        const auto next = currentFenceValue + 1;
        DX_CHECK(queue->Signal(fence.Get(), next));
        if (presentationProbe::watching(this))
            presentationProbe::lastSignal.store(next, std::memory_order_release);
        return currentFenceValue = next;
    }

    bool d3d12CommandQueue::isFenceComplete(uint64_t fenceValue) {
        const auto completed = fence->GetCompletedValue();
        return completed != UINT64_MAX && completed >= fenceValue;
    }

    void d3d12CommandQueue::waitForFence(uint64_t fenceValue) {
        if (!isFenceComplete(fenceValue)) {
            const auto start = compute::svo::wave41Tracing() ? compute::svo::wave41Micros() : 0;
            // The synchronous form cannot consume another waiter's wakeup.
            DX_CHECK(fence->SetEventOnCompletion(fenceValue, nullptr));
            if (!isFenceComplete(fenceValue))
                throw std::runtime_error("D3D12 fence invalidated while waiting");
            if (start) compute::svo::tracePage("fenceWait", {}, 0, compute::svo::wave41Micros()-start);
        }
    }

    void d3d12CommandQueue::flush() {
        // Destructors also drain queues. A removed device has no work
        // left to drain and pending writes must not be used as readbacks.
        if (fence->GetCompletedValue() == UINT64_MAX) return;
        try {
            waitForFence(signal());
        } catch (const std::exception&) {
            if (fence->GetCompletedValue() != UINT64_MAX) throw;
        }
    }

    ID3D12CommandQueue* d3d12CommandQueue::getNativeQueue() const {
        return queue.Get();
    }
}
