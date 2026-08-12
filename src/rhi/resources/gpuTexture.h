#pragma once
#include "rhi/resources/gpuResource.h"

namespace rhi {
    class gpuTexture : public gpuResource {
    private:
        uint32_t width{ 0 };
        uint32_t height{ 0 };
        uint16_t mipLevels{ 1 };
        DXGI_FORMAT textureFormat{ DXGI_FORMAT_UNKNOWN };

        descriptorHandle rtvHandle{};
        descriptorHandle dsvHandle{};
        bindlessIndex srvIndex{};
        std::vector<bindlessIndex> mipUavs;

        poolDescriptorAllocator* rtvHeap = nullptr;
        poolDescriptorAllocator* dsvHeap = nullptr;

    public:
        ~gpuTexture() override { destroy(); }

        void attachExternalRenderTarget(
            ID3D12Device* device,
            Microsoft::WRL::ComPtr<ID3D12Resource> externalResource,
            poolDescriptorAllocator* rtvAllocator,
            DXGI_FORMAT format
        );

        bool createDepth(D3D12MA::Allocator* allocator, uint32_t texWidth, uint32_t texHeight, DXGI_FORMAT format);
        
        bool createTexture2D(
            D3D12MA::Allocator* allocator, 
            uint32_t texWidth, uint32_t texHeight, 
            DXGI_FORMAT format, 
            D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON, 
            D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
            const D3D12_CLEAR_VALUE* clearValue = nullptr,
            uint16_t inMipLevels = 1,
            bool createShared = false
        );

        /// `bindlessReg` is optional: pass one only for a depth buffer that will
        /// also be *sampled*, and it gains an SRV over the depth half. The
        /// resource is allocated typeless either way -- see gpuTexture.cpp.
        bool createDepthWithViews(
            ID3D12Device* device,
            D3D12MA::Allocator* allocator,
            poolDescriptorAllocator* dsvAllocator,
            uint32_t texWidth, uint32_t texHeight, DXGI_FORMAT format,
            bindlessRegistry* bindlessReg = nullptr
        );

        bool createTexture2DWithViews(
            ID3D12Device* device,
            D3D12MA::Allocator* allocator, 
            bindlessRegistry* bindlessReg,
            poolDescriptorAllocator* rtvAllocator,
            uint32_t texWidth, uint32_t texHeight, 
            DXGI_FORMAT format, 
            bool createUAV,
            D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON, 
            D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
            const D3D12_CLEAR_VALUE* clearValue = nullptr,
            uint16_t inMipLevels = 1,
            bool createShared = false
        );

        void destroy() override;

        uint32_t getWidth() const { return width; }
        uint32_t getHeight() const { return height; }
        uint16_t getMipLevels() const { return mipLevels; }
        DXGI_FORMAT getFormat() const { return textureFormat; }
        size_t getAllocationSize() const {
            return allocation ? allocation->GetSize() : 0;
        }
        
        descriptorHandle getRtv() const { return rtvHandle; }
        descriptorHandle getDsv() const { return dsvHandle; }
        bindlessIndex getSrv() const { return srvIndex; }
        bindlessIndex getUav() const { return mipUavs[0]; }
        bindlessIndex getMipUav(uint32_t mip) const { 
            return (mip < mipUavs.size()) ? mipUavs[mip] : bindlessIndex{}; 
        }
    };
}