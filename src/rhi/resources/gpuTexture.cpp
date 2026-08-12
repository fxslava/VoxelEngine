#include "rhi/resources/gpuTexture.h"
#include <stdexcept>

namespace rhi {

    // ==========================================================================
    // DEPTH FORMATS
    //
    // A depth buffer that anything wants to *sample* cannot be allocated with a
    // typed D* format: D3D12 refuses to create a shader resource view on one.
    // So the resource is always allocated typeless and the views name the
    // concrete formats instead -- the DSV the D* variant, the SRV the matching
    // R* one.
    //
    // Doing this unconditionally, rather than only when an SRV was asked for,
    // keeps one allocation path. It costs nothing: both view descriptors were
    // already explicit about their format, the optimised clear value still
    // carries the typed D* format D3D12 requires there, and getFormat() still
    // reports the D* format the caller asked for -- so nothing downstream can
    // tell the difference.
    // ==========================================================================
    static DXGI_FORMAT depthResourceFormat(DXGI_FORMAT depthFormat) {
        switch (depthFormat) {
        case DXGI_FORMAT_D16_UNORM:            return DXGI_FORMAT_R16_TYPELESS;
        case DXGI_FORMAT_D24_UNORM_S8_UINT:    return DXGI_FORMAT_R24G8_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT:            return DXGI_FORMAT_R32_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32G8X24_TYPELESS;
        default:                               return depthFormat;
        }
    }

    // The format an SRV over that resource has to name. For the packed
    // depth-stencil formats this selects the depth half and masks the stencil
    // bits away, which is what a depth visualiser wants to read.
    static DXGI_FORMAT depthShaderFormat(DXGI_FORMAT depthFormat) {
        switch (depthFormat) {
        case DXGI_FORMAT_D16_UNORM:            return DXGI_FORMAT_R16_UNORM;
        case DXGI_FORMAT_D24_UNORM_S8_UINT:    return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT:            return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        default:                               return depthFormat;
        }
    }

    void gpuTexture::attachExternalRenderTarget(
        ID3D12Device* device,
        Microsoft::WRL::ComPtr<ID3D12Resource> externalResource,
        poolDescriptorAllocator* rtvAllocator,
        DXGI_FORMAT format
    ) {
        destroy();

        gpuResource::attach(externalResource, D3D12_RESOURCE_STATE_PRESENT);

        textureFormat = format;
        
        auto desc = externalResource->GetDesc();
        width = static_cast<uint32_t>(desc.Width);
        height = desc.Height;
        mipLevels = desc.MipLevels;

        rtvHeap = rtvAllocator;
        if (rtvHeap && device) {
            D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
            rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            rtvDesc.Format = format;
            
            rtvHandle = rtvHeap->allocate();
            device->CreateRenderTargetView(resource.Get(), &rtvDesc, rtvHandle.cpuHandle);
        }
    }

    bool gpuTexture::createDepth(D3D12MA::Allocator* allocator, uint32_t texWidth, uint32_t texHeight, DXGI_FORMAT format) {
        width = texWidth;
        height = texHeight;
        mipLevels = 1;
        textureFormat = format;

        D3D12_CLEAR_VALUE clearValue = {};
        clearValue.Format = format;
        clearValue.DepthStencil.Depth = 1.0f;
        clearValue.DepthStencil.Stencil = 0;

        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = depthResourceFormat(format);
        desc.SampleDesc.Count = 1;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

        D3D12MA::ALLOCATION_DESC allocDesc = {};
        allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

        HRESULT hr = allocator->CreateResource(
            &allocDesc,
            &desc,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            &clearValue,
            &allocation,
            IID_PPV_ARGS(&resource)
        );

        if (SUCCEEDED(hr)) {
            currentState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
            return true;
        }
        return false;
    }

    bool gpuTexture::createTexture2D(
        D3D12MA::Allocator* allocator, 
        uint32_t texWidth, uint32_t texHeight, 
        DXGI_FORMAT format, 
        D3D12_RESOURCE_STATES initialState, 
        D3D12_RESOURCE_FLAGS flags,
        const D3D12_CLEAR_VALUE* clearValue,
        uint16_t inMipLevels /*=1*/,
        bool createShared /*=false*/
    ) {
        width = texWidth;
        height = texHeight;
        textureFormat = format;
        this->mipLevels = inMipLevels;
        this->isShared = createShared;

        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = inMipLevels;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Flags = flags;

        D3D12MA::ALLOCATION_DESC allocDesc = {};
        allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

        if (createShared) {
            allocDesc.ExtraHeapFlags = D3D12_HEAP_FLAG_SHARED;
        }

        HRESULT hr = allocator->CreateResource(
            &allocDesc,
            &desc,
            initialState,
            clearValue,
            &allocation,
            IID_PPV_ARGS(&resource)
        );

        if (SUCCEEDED(hr)) {
            currentState = initialState;

            if (createShared) {
                Microsoft::WRL::ComPtr<ID3D12Device> device;
                resource->GetDevice(IID_PPV_ARGS(&device));
                
                hr = device->CreateSharedHandle(
                    resource.Get(), 
                    nullptr, 
                    GENERIC_ALL, 
                    nullptr, 
                    &sharedHandle
                );
                
                if (FAILED(hr)) return false;
            }
            return true;
        }
        return false;
    }

    bool gpuTexture::createDepthWithViews(
        ID3D12Device* device,
        D3D12MA::Allocator* allocator,
        poolDescriptorAllocator* dsvAllocator,
        uint32_t texWidth, uint32_t texHeight, DXGI_FORMAT format,
        bindlessRegistry* bindlessReg
    ) {
        dsvHeap = dsvAllocator;

        if (!createDepth(allocator, texWidth, texHeight, format)) return false;

        if (dsvHeap) {
            D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc = {};
            dsvDesc.Format = format;
            dsvDesc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
            dsvDesc.Flags = D3D12_DSV_FLAG_NONE;

            dsvHandle = dsvHeap->allocate();
            device->CreateDepthStencilView(resource.Get(), &dsvDesc, dsvHandle.cpuHandle);
        }

        // Optional, and only the depth buffers something actually samples pass a
        // registry -- an SRV costs a descriptor slot, and most depth targets
        // (the thumbnail cache's, the graph's own) are never read as a texture.
        // The viewport's is, by the debug view pass.
        if (bindlessReg) {
            registry = bindlessReg;
            srvIndex = registry->allocate();
            registry->createSrvTexture2D(device, resource.Get(), depthShaderFormat(format), srvIndex);
        }

        return true;
    }

    bool gpuTexture::createTexture2DWithViews(
        ID3D12Device* device,
        D3D12MA::Allocator* allocator, 
        bindlessRegistry* bindlessReg,
        poolDescriptorAllocator* rtvAllocator,
        uint32_t texWidth, uint32_t texHeight, 
        DXGI_FORMAT format, 
        bool createUAV,
        D3D12_RESOURCE_STATES initialState, 
        D3D12_RESOURCE_FLAGS flags,
        const D3D12_CLEAR_VALUE* clearValue,
        uint16_t inMipLevels /*=1*/,
        bool createShared /*= false*/
    ) {
        registry = bindlessReg;
        rtvHeap = rtvAllocator;

        D3D12_RESOURCE_FLAGS finalFlags = flags;
        if (rtvHeap) finalFlags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (createUAV) finalFlags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (!createTexture2D(allocator, texWidth, texHeight, format, initialState, finalFlags, clearValue, inMipLevels, createShared)) return false;

        if (rtvHeap) {
            D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
            rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            rtvDesc.Format = format;
            rtvHandle = rtvHeap->allocate();
            device->CreateRenderTargetView(resource.Get(), &rtvDesc, rtvHandle.cpuHandle);
        }

        if (registry) {
            srvIndex = registry->allocate();
            registry->createSrvTexture2D(device, resource.Get(), format, srvIndex);

            if (createUAV) {
               mipUavs.resize(mipLevels);
                for (uint32_t i = 0; i < mipLevels; ++i) {
                    mipUavs[i] = registry->allocate();
                    registry->createUavTexture2D(device, resource.Get(), format, mipUavs[i], i);
                }
            }
        }
        return true;
    }

    void gpuTexture::destroy() {
        if (rtvHeap && rtvHandle.isValid()) rtvHeap->free(rtvHandle);
        if (dsvHeap && dsvHandle.isValid()) dsvHeap->free(dsvHandle);
        
        if (registry) {
            if (srvIndex.isValid()) registry->free(srvIndex);
            for (auto& uav : mipUavs) {
                if (uav.isValid()) registry->free(uav);
            }
        }

        rtvHandle = {};
        dsvHandle = {};
        srvIndex.invalidate();
        mipUavs.clear();

        gpuResource::destroy();
    }
}