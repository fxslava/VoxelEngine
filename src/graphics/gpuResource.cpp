#include "graphics/gpuResource.h"

namespace graphics {
    // --- gpuResource ---
    void gpuResource::attach(Microsoft::WRL::ComPtr<ID3D12Resource> externalResource, D3D12_RESOURCE_STATES initialState) {
        resource = externalResource;
        currentState = initialState;
    }

    ID3D12Resource* gpuResource::getNative() const { return resource.Get(); }
    D3D12_GPU_VIRTUAL_ADDRESS gpuResource::getGpuAddress() const { return resource ? resource->GetGPUVirtualAddress() : 0; }
    D3D12_RESOURCE_STATES gpuResource::getState() const { return currentState; }
    void gpuResource::setState(D3D12_RESOURCE_STATES newState) { currentState = newState; }
    bool gpuResource::isValid() const { return resource != nullptr; }

    // --- gpuBuffer ---
    bool gpuBuffer::create(ID3D12Device* device, size_t size, D3D12_HEAP_TYPE heapType, D3D12_RESOURCE_STATES initialState) {
        bufferSize = size;
        
        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = heapType;

        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = size;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;

        HRESULT hr = device->CreateCommittedResource(
            &heapProps,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initialState,
            nullptr,
            IID_PPV_ARGS(&resource)
        );

        if (SUCCEEDED(hr)) {
            currentState = initialState;
            return true;
        }
        return false;
    }

    void* gpuBuffer::map() {
        if (!resource) return nullptr;
        void* mappedData = nullptr;
        D3D12_RANGE readRange = { 0, 0 }; // We only write
        resource->Map(0, &readRange, &mappedData);
        return mappedData;
    }

    void gpuBuffer::unmap() {
        if (resource) {
            resource->Unmap(0, nullptr);
        }
    }

    size_t gpuBuffer::getSize() const { return bufferSize; }
}