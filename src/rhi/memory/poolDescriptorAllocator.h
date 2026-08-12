#pragma once
#include "descriptorInterfaces.h"
#include <wrl.h>
#include <vector>
#include <d3d12.h>

namespace rhi {
    // ==========================================================================
    // POOL DESCRIPTOR ALLOCATOR
    //
    // A free list over one non-shader-visible descriptor heap (RTV or DSV).
    // Every slot is either allocated to exactly one view or on the free list --
    // an invariant this class now enforces rather than assumes, because the two
    // ways of breaking it are both silent:
    //
    //   * A double free pushes the same index twice, so a later pair of
    //     allocate() calls hands the same slot to two resources. The second
    //     CreateRenderTargetView overwrites the first, and the first resource
    //     starts drawing into the second one's memory. Nothing reports an error;
    //     the frame is simply wrong.
    //   * A leak is invisible until the heap runs dry, at which point the
    //     allocation throws from inside a render pass and takes the process with
    //     it. See renderTargetManager, which is where the leak that motivated
    //     the counters below actually lived.
    //
    // Hence allocatedFlags, and hence the introspection accessors: a pool whose
    // occupancy cannot be observed cannot be tested for leaks.
    // ==========================================================================
    class poolDescriptorAllocator : public iPoolDescriptorAllocator {
    private:
        Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
        std::vector<uint32_t> freeIndices;

        // One entry per slot: true while the slot is handed out. The free list
        // alone cannot answer "is this handle live?", which is what a double
        // free has to be tested against.
        std::vector<bool> allocatedFlags;

        uint32_t capacity{ 0 };
        uint32_t descriptorSize{ 0 };
        uint32_t liveCount{ 0 };
        uint32_t peakLiveCount{ 0 };
        bool isShaderVisible{ false };

        D3D12_DESCRIPTOR_HEAP_TYPE heapType{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV };

        // Helper to get the base address safely
        D3D12_CPU_DESCRIPTOR_HANDLE getCpuStart() const { return heap->GetCPUDescriptorHandleForHeapStart(); }
        D3D12_GPU_DESCRIPTOR_HANDLE getGpuStart() const { return heap->GetGPUDescriptorHandleForHeapStart(); }

    public:
        bool initialize(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32_t maxDescriptors, bool shaderVisible);

        descriptorHandle allocate() override;
        void free(const descriptorHandle& handle) override;

        ID3D12DescriptorHeap* getHeap() const { return heap.Get(); }

        // --- introspection ----------------------------------------------------
        // The pool's occupancy, which is what a leak test asserts on and what
        // renderTargetManager consults before it decides whether it can afford
        // to mint another target.
        uint32_t getCapacity() const { return capacity; }
        uint32_t getLiveCount() const { return liveCount; }
        uint32_t getFreeCount() const { return static_cast<uint32_t>(freeIndices.size()); }

        // High-water mark since initialize(). Reported when the heap runs dry,
        // where "how close were we ever to this" is the only useful diagnostic.
        uint32_t getPeakLiveCount() const { return peakLiveCount; }
    };
}
