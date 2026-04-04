#pragma once
#include <d3d12.h>
#include <wrl.h>
#include <vector>
#include <queue>
#include <mutex>
#include <stdexcept>

namespace rhi {

    struct bindlessIndex {
        static constexpr uint32_t InvalidIndex = ~0u;
        uint32_t index = InvalidIndex;

        bindlessIndex() = default;

        explicit bindlessIndex(uint32_t i) : index(i) {}

        bindlessIndex(const bindlessIndex& other) = default;
        bindlessIndex& operator=(const bindlessIndex& other) = default;

        bool isValid() const { return index != InvalidIndex; }
        void invalidate() { index = InvalidIndex; }

        bool operator==(const bindlessIndex& other) const { return index == other.index; }
        bool operator!=(const bindlessIndex& other) const { return index != other.index; }
    };

    class bindlessRegistry {
    private:
        Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> globalHeap;
        uint32_t descriptorSize = 0;
        uint32_t maxDescriptors = 0;
        
        uint32_t currentIndex = 0; 
        
        std::queue<uint32_t> freeIndices; 
        
        std::mutex registryMutex; 

    public:
        void initialize(ID3D12Device* device, uint32_t maxItems = 100000);
        void destroy();

        ID3D12DescriptorHeap* getHeap() const { return globalHeap.Get(); }

        bindlessIndex allocate();
        
        void free(bindlessIndex handle);

        void createSrvTexture2D(ID3D12Device* device, ID3D12Resource* resource, DXGI_FORMAT format, bindlessIndex index);
        void createUavTexture2D(ID3D12Device* device, ID3D12Resource* resource, DXGI_FORMAT format, bindlessIndex index, uint32_t mipSlice = 0);
        void createSrvBuffer(ID3D12Device* device, ID3D12Resource* resource, uint32_t numElements, uint32_t stride, bindlessIndex index, uint32_t firstElement = 0);
        void createUavBuffer(ID3D12Device* device, ID3D12Resource* resource, uint32_t numElements, uint32_t stride, bindlessIndex index);

        D3D12_CPU_DESCRIPTOR_HANDLE getCpuHandle(bindlessIndex index) const;
        D3D12_GPU_DESCRIPTOR_HANDLE getGpuHandle(bindlessIndex index) const;
    };

}