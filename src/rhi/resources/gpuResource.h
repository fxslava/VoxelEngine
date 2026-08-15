#pragma once
#include "rhi/memory/bindlessRegistry.h"           // [NEW]
#include "rhi/memory/poolDescriptorAllocator.h"    // [NEW]
#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl.h>
#include <string>

namespace rhi {
    // =========================================
    // Base class for all GPU memory objects.
    // Tracks resource state for automatic barriers.
    // =========================================
    class gpuResource {
    protected:
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        D3D12_RESOURCE_STATES currentState;
        std::string resourceName;

        bindlessRegistry* registry = nullptr;

        HANDLE sharedHandle = nullptr;
        bool isShared = false;

    public:
        gpuResource() : currentState(D3D12_RESOURCE_STATE_COMMON) {}
        virtual ~gpuResource() { destroy(); }

        virtual void destroy();

        // Used for swapchain buffers which are created by the OS
        void attach(Microsoft::WRL::ComPtr<ID3D12Resource> externalResource, D3D12_RESOURCE_STATES initialState);

        ID3D12Resource* getNative() const;
        D3D12_GPU_VIRTUAL_ADDRESS getGpuAddress() const;
        
        D3D12_RESOURCE_STATES getState() const;
        void setState(D3D12_RESOURCE_STATES newState);
        
        bool isValid() const;
        void setName(const std::string& name);
        std::string getName() const { return resourceName; }

        HANDLE getSharedHandle() const { return sharedHandle; }
        bool getIsShared() const { return isShared; }
    };

    // =========================================
    // Specialized class for linear buffers (Vertex, Index, etc.)
    // =========================================
    class gpuBuffer : public gpuResource {
    private:
        size_t bufferSize = 0;
        
        bindlessIndex srvIndex{};
        bindlessIndex uavIndex{};

    public:
        ~gpuBuffer() override { destroy(); }

        bool create(D3D12MA::Allocator* allocator, size_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES initialState, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE, bool createShared = false);
        
        bool createWithViews(
            ID3D12Device* device,
            D3D12MA::Allocator* allocator, 
            bindlessRegistry* bindlessReg,
            size_t size, 
            uint32_t elementStride,
            bool createUAV,
            D3D12_HEAP_TYPE heapType, 
            D3D12_RESOURCE_STATES initialState, 
            D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
            bool createShared = false
        );

        void destroy() override;

        void* map();
        void unmap();

        /**
         * @brief Maps a READBACK buffer for reading @p bytes from offset 0.
         *
         * Distinct from map() because the range arguments mean the opposite
         * thing and both are load-bearing on a discrete GPU. map() declares a
         * read range of {0,0} -- "I will not read this" -- which is right for an
         * UPLOAD buffer and tells the runtime it may skip making the device's
         * writes visible to the CPU. Using it on a readback resource is the kind
         * of bug that works on one vendor's driver and returns stale bytes on
         * another's, with nothing in between to suggest the map was the problem.
         *
         * unmapAfterRead() is the matching half: it declares an EMPTY written
         * range, because unmap(0, nullptr) claims the CPU wrote the whole
         * buffer and would have the runtime flush it back.
         */
        const void* mapForRead(size_t bytes);
        void unmapAfterRead();
        
        size_t getSize() const;
        
        bindlessIndex getSrv() const { return srvIndex; }
        bindlessIndex getUav() const { return uavIndex; }
    };
}