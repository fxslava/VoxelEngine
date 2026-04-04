#include "rhi/memory/bindlessRegistry.h"

namespace rhi {

    void bindlessRegistry::initialize(ID3D12Device* device, uint32_t maxItems) {
        maxDescriptors = maxItems;
        currentIndex = 0;
        
        while(!freeIndices.empty()) freeIndices.pop();

        D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
        heapDesc.NumDescriptors = maxDescriptors;
        heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        heapDesc.NodeMask = 0;

        if (FAILED(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&globalHeap)))) {
            throw std::runtime_error("Failed to create Global Bindless Descriptor Heap");
        }

        descriptorSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    void bindlessRegistry::destroy() {
        globalHeap.Reset();
    }

    bindlessIndex bindlessRegistry::allocate() {
        std::lock_guard<std::mutex> lock(registryMutex);

        bindlessIndex result;

        if (!freeIndices.empty()) {
            result.index = freeIndices.front();
            freeIndices.pop();
            return result;
        }

        if (currentIndex >= maxDescriptors) {
            throw std::runtime_error("Bindless Registry: Out of descriptors!");
        }

        result.index = currentIndex++;
        return result;
    }

    void bindlessRegistry::free(bindlessIndex handle) {
        if (!handle.isValid()) return;

        std::lock_guard<std::mutex> lock(registryMutex);
        freeIndices.push(handle.index); 
    }

    void bindlessRegistry::createSrvTexture2D(ID3D12Device* device, ID3D12Resource* resource, DXGI_FORMAT format, bindlessIndex index) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format = format;
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvDesc.Texture2D.MostDetailedMip = 0;
        srvDesc.Texture2D.MipLevels = (UINT)-1; 
        
        device->CreateShaderResourceView(resource, &srvDesc, getCpuHandle(index));
    }

    void bindlessRegistry::createUavTexture2D(ID3D12Device* device, ID3D12Resource* resource, DXGI_FORMAT format, bindlessIndex index, uint32_t mipSlice/* = 0*/) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
        uavDesc.Format = format;
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        uavDesc.Texture2D.MipSlice = 0;
        uavDesc.Texture2D.PlaneSlice = 0;
        uavDesc.Texture2D.MipSlice = mipSlice;
        device->CreateUnorderedAccessView(resource, nullptr, &uavDesc, getCpuHandle(index));
    }

    void bindlessRegistry::createSrvBuffer(ID3D12Device* device, ID3D12Resource* resource, uint32_t numElements, uint32_t stride, bindlessIndex index, uint32_t firstElement /* = 0 */) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format = DXGI_FORMAT_UNKNOWN;
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        
        srvDesc.Buffer.FirstElement = firstElement; 
        
        srvDesc.Buffer.NumElements = numElements;
        srvDesc.Buffer.StructureByteStride = stride;
        srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;

        device->CreateShaderResourceView(resource, &srvDesc, getCpuHandle(index));
    }

    void bindlessRegistry::createUavBuffer(ID3D12Device* device, ID3D12Resource* resource, uint32_t numElements, uint32_t stride, bindlessIndex index) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
        uavDesc.Format = DXGI_FORMAT_UNKNOWN;
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uavDesc.Buffer.FirstElement = 0;
        uavDesc.Buffer.NumElements = numElements;
        uavDesc.Buffer.StructureByteStride = stride;
        uavDesc.Buffer.CounterOffsetInBytes = 0;
        uavDesc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_NONE;

        device->CreateUnorderedAccessView(resource, nullptr, &uavDesc, getCpuHandle(index));
    }

    D3D12_CPU_DESCRIPTOR_HANDLE bindlessRegistry::getCpuHandle(bindlessIndex index) const {
        if (!index.isValid()) throw std::runtime_error("BindlessRegistry: Attempting to get CPU handle for invalid index!");
        
        D3D12_CPU_DESCRIPTOR_HANDLE handle = globalHeap->GetCPUDescriptorHandleForHeapStart();
        handle.ptr += static_cast<SIZE_T>(index.index) * descriptorSize;
        return handle;
    }

    D3D12_GPU_DESCRIPTOR_HANDLE bindlessRegistry::getGpuHandle(bindlessIndex index) const {
        if (!index.isValid()) throw std::runtime_error("BindlessRegistry: Attempting to get GPU handle for invalid index!");
        
        D3D12_GPU_DESCRIPTOR_HANDLE handle = globalHeap->GetGPUDescriptorHandleForHeapStart();
        handle.ptr += static_cast<UINT64>(index.index) * descriptorSize;
        return handle;
    }
}