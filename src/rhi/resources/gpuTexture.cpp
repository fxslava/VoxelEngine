#include "rhi/resources/gpuTexture.h"
#include <stdexcept>

namespace rhi {
    bool gpuTexture::createDepth(D3D12MA::Allocator* allocator, uint32_t texWidth, uint32_t texHeight, DXGI_FORMAT format) {
        width = texWidth;
        height = texHeight;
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
        desc.Format = format;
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
        const D3D12_CLEAR_VALUE* clearValue
    ) {
        width = texWidth;
        height = texHeight;
        textureFormat = format;

        D3D12_RESOURCE_DESC desc = {};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = width;
        desc.Height = height;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = format;
        desc.SampleDesc.Count = 1;
        desc.Flags = flags;

        D3D12MA::ALLOCATION_DESC allocDesc = {};
        allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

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
            return true;
        }
        return false;
    }
}