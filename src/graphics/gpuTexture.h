#pragma once
#include "graphics/gpuResource.h"
#include <D3D12MemAlloc.h>

namespace graphics {
    class gpuTexture : public gpuResource {
    private:
        uint32_t width{ 0 };
        uint32_t height{ 0 };
        DXGI_FORMAT textureFormat{ DXGI_FORMAT_UNKNOWN };

    public:
        bool createDepth(D3D12MA::Allocator* allocator, uint32_t texWidth, uint32_t texHeight, DXGI_FORMAT format);
        
        bool createTexture2D(
            D3D12MA::Allocator* allocator, 
            uint32_t texWidth, uint32_t texHeight, 
            DXGI_FORMAT format, 
            D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON, 
            D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
            const D3D12_CLEAR_VALUE* clearValue = nullptr
        );

        uint32_t getWidth() const { return width; }
        uint32_t getHeight() const { return height; }
        DXGI_FORMAT getFormat() const { return textureFormat; }
    };
}