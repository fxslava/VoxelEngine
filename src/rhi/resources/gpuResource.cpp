#include "rhi/resources/gpuResource.h"
#include "core/resourceTrace.h"
#include "rhi/dxHelper.h"

#include <algorithm>

namespace rhi {
    void gpuResource::destroy() {
        if (sharedHandle) {
            CloseHandle(sharedHandle);
            sharedHandle = nullptr;
        }
        isShared = false;

        // Release our reference before D3D12MA can recycle the placed allocation.
        resource.Reset();
        allocation.Reset();
        currentState = D3D12_RESOURCE_STATE_COMMON;
    }

    void gpuResource::attach(Microsoft::WRL::ComPtr<ID3D12Resource> externalResource, D3D12_RESOURCE_STATES initialState) {
        resource = externalResource;
        resourceTrace::track(resource.Get(), "Swap chain");
        allocation.Reset();
        currentState = initialState;
    }

    ID3D12Resource* gpuResource::getNative() const { return resource.Get(); }
    D3D12_GPU_VIRTUAL_ADDRESS gpuResource::getGpuAddress() const { return resource ? resource->GetGPUVirtualAddress() : 0; }
    D3D12_RESOURCE_STATES gpuResource::getState() const { return currentState; }
    void gpuResource::setState(D3D12_RESOURCE_STATES newState) { currentState = newState; }
    bool gpuResource::isValid() const { return resource != nullptr; }

    void gpuResource::setName(const std::string& name) {
        resourceName = name;
        resourceTrace::name(resource.Get(), name);

        if (resource) {
            std::wstring wName = core::stringToWstring(name);
            resource->SetName(wName.c_str());
        }
        if (allocation) {
            std::wstring wName = core::stringToWstring(name);
            allocation->SetName(wName.c_str());
        }
    }

    bool gpuBuffer::create(D3D12MA::Allocator* allocator, size_t size, D3D12_HEAP_TYPE heapType,
                           D3D12_RESOURCE_STATES initialState, D3D12_RESOURCE_FLAGS flags,
                           bool createShared, HRESULT* result) {
        D3D12_RESOURCE_FLAGS finalFlags = flags;

        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = size;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = finalFlags;

        D3D12MA::ALLOCATION_DESC allocDesc = {};
        allocDesc.HeapType = heapType;

        if (createShared) {
            allocDesc.ExtraHeapFlags = D3D12_HEAP_FLAG_SHARED;
        }

        HRESULT hr = allocator->CreateResource(
            &allocDesc,
            &desc,
            initialState,
            nullptr,
            &allocation,
            IID_PPV_ARGS(&resource)
        );

        if (SUCCEEDED(hr) && createShared) {
            Microsoft::WRL::ComPtr<ID3D12Device> device;
            hr = resource->GetDevice(IID_PPV_ARGS(&device));
            if (SUCCEEDED(hr)) {
                hr = device->CreateSharedHandle(
                    resource.Get(),
                    nullptr,
                    GENERIC_ALL,
                    nullptr,
                    &sharedHandle
                );

            }
        }
        if (result) *result = hr;
        if (FAILED(hr)) {
            destroy();
            return false;
        }
        resourceTrace::track(resource.Get(), "Buffer", allocation->GetSize());
        bufferSize = size;
        isShared = createShared;
        currentState = initialState;
        return true;
    }

    bool gpuBuffer::createWithViews(
        ID3D12Device* device,
        D3D12MA::Allocator* allocator,
        bindlessRegistry* bindlessReg,
        size_t size,
        uint32_t elementStride,
        bool createUAV,
        D3D12_HEAP_TYPE heapType,
        D3D12_RESOURCE_STATES initialState,
        D3D12_RESOURCE_FLAGS flags,
        bool createShared
    ) {
        registry = bindlessReg;
        uint32_t numElements = static_cast<uint32_t>(size / elementStride);

        D3D12_RESOURCE_FLAGS finalFlags = flags;
        if (createUAV) finalFlags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (!create(allocator, size, heapType, initialState, finalFlags, createShared)) return false;

        if (registry) {
            srvIndex = registry->allocate();
            registry->createSrvBuffer(device, resource.Get(), numElements, elementStride, srvIndex);

            if (createUAV) {
                uavIndex = registry->allocate();
                registry->createUavBuffer(device, resource.Get(), numElements, elementStride, uavIndex);
            }
        }
        return true;
    }

    void gpuBuffer::destroy() {
        if (registry) {
            if (srvIndex.isValid()) registry->free(srvIndex);
            if (uavIndex.isValid()) registry->free(uavIndex);
        }
        srvIndex.invalidate();
        uavIndex.invalidate();
        registry = nullptr;
        bufferSize = 0;

        gpuResource::destroy();
    }

    void* gpuBuffer::map() {
        if (!resource) return nullptr;
        void* mappedData = nullptr;
        D3D12_RANGE readRange = { 0, 0 };
        DX_CHECK(resource->Map(0, &readRange, &mappedData));
        return mappedData;
    }

    void gpuBuffer::unmap() {
        if (resource) {
            resource->Unmap(0, nullptr);
        }
    }

    const void* gpuBuffer::mapForRead(size_t bytes) {
        if (!resource) return nullptr;

        const D3D12_RANGE readRange = { 0, std::min(bytes, bufferSize) };
        void* mappedData = nullptr;
        if (FAILED(resource->Map(0, &readRange, &mappedData))) return nullptr;
        return mappedData;
    }

    void gpuBuffer::unmapAfterRead() {
        if (!resource) return;

        const D3D12_RANGE written = { 0, 0 };
        resource->Unmap(0, &written);
    }

    size_t gpuBuffer::getSize() const { return bufferSize; }
}
