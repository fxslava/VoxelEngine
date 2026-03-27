#pragma once
#include <d3d12.h>
#include <wrl.h>

namespace graphics {
    // =========================================
    // Base class for all GPU memory objects.
    // Tracks resource state for automatic barriers.
    // =========================================
    class gpuResource {
    protected:
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        D3D12_RESOURCE_STATES currentState;

    public:
        gpuResource() : currentState(D3D12_RESOURCE_STATE_COMMON) {}
        virtual ~gpuResource() = default;

        // Used for swapchain buffers which are created by the OS
        void attach(Microsoft::WRL::ComPtr<ID3D12Resource> externalResource, D3D12_RESOURCE_STATES initialState);

        ID3D12Resource* getNative() const;
        D3D12_GPU_VIRTUAL_ADDRESS getGpuAddress() const;
        
        D3D12_RESOURCE_STATES getState() const;
        void setState(D3D12_RESOURCE_STATES newState);
        
        bool isValid() const;
    };

    // =========================================
    // Specialized class for linear buffers (Vertex, Index, etc.)
    // =========================================
    class gpuBuffer : public gpuResource {
    private:
        size_t bufferSize = 0;

    public:
        // Encapsulates the messy CreateCommittedResource logic
        bool create(ID3D12Device* device, size_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES initialState);
        
        void* map();
        void unmap();
        
        size_t getSize() const;
    };
}