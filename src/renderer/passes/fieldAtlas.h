#pragma once
#include "core/fieldCodec.h"
#include "renderer/passes/iRenderPass.h"
#include <algorithm>
#include <cstring>

namespace renderer {
// One 4x16 texel tile per explicit page. Placing Y slices vertically
// preserves XZ order for both linear texels and 4x4 hardware BC blocks.
class FieldAtlas {
    using U=uint32_t;
    using Format=core::fields::Format;
    static constexpr U uploadColumns=64; // minimum pitch 64 * 4 = 256 bytes
    rhi::bindlessRegistry* registry;
    Microsoft::WRL::ComPtr<ID3D12Resource> texture;
    rhi::bindlessIndex textureView, directoryView;
    D3D12_RESOURCE_STATES state=D3D12_RESOURCE_STATE_COPY_DEST;
    rhi::gpuBuffer directory;
    std::vector<std::unique_ptr<rhi::gpuBuffer>> uploads;
    D3D12_TEXTURE_COPY_LOCATION src{},dst{};
    U tableBytes,rowBytes,rows;
    void transition(ID3D12GraphicsCommandList* cmd,D3D12_RESOURCE_STATES target) {
        if(!texture || target==state) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Transition={texture.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,state,target};
        cmd->ResourceBarrier(1,&b);
        state=target;
    }
    static DXGI_FORMAT nativeFormat(const core::fields::Desc& desc) {
        switch(desc.format) {
            case Format::R8:    return DXGI_FORMAT_R8_UNORM;
            case Format::R16:   return DXGI_FORMAT_R16_UNORM;
            case Format::RGBA8: return desc.srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
            case Format::BC1:   return desc.srgb ? DXGI_FORMAT_BC1_UNORM_SRGB : DXGI_FORMAT_BC1_UNORM;
            case Format::BC4:   return DXGI_FORMAT_BC4_UNORM;
            case Format::BC5:   return DXGI_FORMAT_BC5_UNORM;
            case Format::BC7:   return desc.srgb ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
        }
        throw std::invalid_argument("Invalid field texture format");
    }
public:
    static constexpr U batchSize=256;
    static constexpr U columns=256;
    static constexpr U empty=0xffffffffu, constant=0xfffffffeu;
    struct Bucket {
        core::fields::Key key;
        U slot=empty;
        core::fields::Value value{};
    };
    static_assert(sizeof(Bucket)==32);
    struct Tile {
        U slot;
        std::array<uint8_t,256> encoded;
    };
    const U capacity, buckets;
    uint64_t gpuBytes=0,stagingBytes=0;

    FieldAtlas(graphicsDevice* device,const core::fields::Desc& desc,U slots,U hashSize)
        : registry(device->getRegistry()), tableBytes(hashSize*sizeof(Bucket)),
          rows(desc.format<=Format::RGBA8 ? 16u : 4u),capacity(slots),buckets(hashSize) {
        rowBytes=core::fields::pageBytes(desc.format)/rows;
        auto* native=device->getNativeDevice();
        auto allocation=[native](ID3D12Resource* resource) {
            const auto rd=resource->GetDesc();
            return native->GetResourceAllocationInfo(0,1,&rd).SizeInBytes;
        };
        if(!directory.create(device->getAllocator(),tableBytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON))
            throw std::runtime_error("Field directory allocation failed");
        directory.setName("Field directory and constant values");
        gpuBytes=allocation(directory.getNative());
        U stageBytes=tableBytes;
        if(capacity) {
            const auto format=nativeFormat(desc);
            D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
            constexpr U required=D3D12_FORMAT_SUPPORT1_TEXTURE2D|D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
            if(FAILED(native->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,&support,sizeof(support))) ||
               (support.Support1&required)!=required) throw std::runtime_error("Field texture load unsupported");
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type=D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC rd{};
            rd.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            rd.Width=4*std::min(columns,capacity);
            rd.Height=16*((capacity+columns-1)/columns);
            rd.Format=format;
            rd.DepthOrArraySize=rd.MipLevels=1;
            rd.SampleDesc.Count=1;
            if(FAILED(native->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&rd,state,nullptr,
                                                      IID_PPV_ARGS(&texture))))
                throw std::runtime_error("Field atlas allocation failed");
            texture->SetName(L"Field physical pages");
            gpuBytes+=allocation(texture.Get());
            dst.pResource=texture.Get();
            dst.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            src.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            const U height=16*((std::min(capacity,batchSize)+uploadColumns-1)/uploadColumns);
            const U offset=(tableBytes+511u)&~511u;
            src.PlacedFootprint={offset,{format,4*uploadColumns,height,1,uploadColumns*rowBytes}};
            stageBytes=offset+height/16*rows*uploadColumns*rowBytes;
        }
        for(U i=0;i<device->getSettings().frameCount;++i) {
            auto& stage=*uploads.emplace_back(std::make_unique<rhi::gpuBuffer>());
            if(!stage.create(device->getAllocator(),stageBytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ))
                throw std::runtime_error("Field staging allocation failed");
            stage.setName("Field frame upload");
            stagingBytes+=allocation(stage.getNative());
        }
        directoryView=registry->allocate();
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
        view.Format=DXGI_FORMAT_R32_TYPELESS;
        view.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        view.Buffer.NumElements=tableBytes/4;
        view.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
        native->CreateShaderResourceView(directory.getNative(),&view,registry->getCpuHandle(directoryView));
        if(texture) {
            textureView=registry->allocate();
            registry->createSrvTexture2D(native,texture.Get(),texture->GetDesc().Format,textureView);
        }
    }
    ~FieldAtlas() {
        registry->free(directoryView);
        registry->free(textureView);
    }
    U tableIndex() const { return directoryView.index; }
    U textureIndex(U fallback) const { return texture ? textureView.index : fallback; }

    // Same-format growth only. Preserve every physical address across the
    // resize. The frame fence retains the old allocation through the copy.
    void inherit(ID3D12GraphicsCommandList* cmd,FieldAtlas& old) {
        if(!old.capacity) return;
        old.transition(cmd,D3D12_RESOURCE_STATE_COPY_SOURCE);
        const auto shape=old.texture->GetDesc();
        const D3D12_BOX box{0,0,0,UINT(shape.Width),shape.Height,1};
        cmd->CopyTextureRegion(&dst,0,0,0,&old.dst,&box);
    }

    void publish(ID3D12GraphicsCommandList* cmd,U frame,const std::vector<Bucket>& table,
                 const std::vector<Tile>& tiles) {
        rhi::GraphicsDetail time(cmd,"Field publication");
        auto& stage=*uploads[frame];
        auto* data=static_cast<uint8_t*>(stage.map());
        std::memcpy(data,table.data(),tableBytes);
        for(U i=0;i<tiles.size();++i) {
            const U start=rows*(i/uploadColumns)*uploadColumns + i%uploadColumns;
            auto* target=data+src.PlacedFootprint.Offset+start*rowBytes;
            for(U row=0;row<rows;++row)
                std::memcpy(target+row*uploadColumns*rowBytes,tiles[i].encoded.data()+row*rowBytes,rowBytes);
        }
        stage.unmap();
        // Direct queue owns both resources. The buffer decays to COMMON
        // between submissions. The non-simultaneous texture stays in SRV.
        cmd->CopyBufferRegion(directory.getNative(),0,stage.getNative(),0,tableBytes);
        if(!tiles.empty()) {
            transition(cmd,D3D12_RESOURCE_STATE_COPY_DEST);
            src.pResource=stage.getNative();
            for(U i=0;i<tiles.size();) {
                const U slot=tiles[i].slot, x=i%uploadColumns, y=i/uploadColumns;
                U n=1;
                while(i+n<tiles.size() && x+n<uploadColumns && slot%columns+n<columns &&
                      tiles[i+n].slot==slot+n) ++n;
                const D3D12_BOX box{4*x,16*y,0,4*(x+n),16*y+16,1};
                cmd->CopyTextureRegion(&dst,4*(slot%columns),16*(slot/columns),0,&src,&box);
                i+=n;
            }
        }
        transition(cmd,D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        D3D12_RESOURCE_BARRIER b{};
        b.Transition={directory.getNative(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                      D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE};
        cmd->ResourceBarrier(1,&b);
    }
};
}
