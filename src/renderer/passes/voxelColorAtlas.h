#pragma once
#include "rhi/memory/bindlessRegistry.h"

namespace renderer {
// Four 4x4 XZ planes form one 16x4 BC7 tile. A row is exactly 64 KiB.
// 1024 tiles per row covers the full 2^22 page budget in a 16384^2 SRV.
class VoxelColorAtlas {
    using U=uint32_t;
    static constexpr U columns=1024, tileBytes=64, pitch=columns*tileBytes;
    rhi::bindlessRegistry* registry=nullptr;
    Microsoft::WRL::ComPtr<ID3D12Resource> texture;
    D3D12_RESOURCE_STATES state=D3D12_RESOURCE_STATE_COPY_DEST;
    D3D12_TEXTURE_COPY_LOCATION src{},dst{};
    void transition(ID3D12GraphicsCommandList* cmd,D3D12_RESOURCE_STATES target) {
        if(state==target) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Transition={texture.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,state,target};
        cmd->ResourceBarrier(1,&b);
        state=target;
    }
public:
    rhi::bindlessIndex srv;
    U uploadOffset=0,uploadBytes=0,textureBytes=0;
    uint64_t allocationBytes=0;
    ~VoxelColorAtlas() { if(srv.isValid()) registry->free(srv); }

    bool create(ID3D12Device* device,rhi::bindlessRegistry* heap,U capacity,U batch,U headerSize) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{DXGI_FORMAT_BC7_UNORM};
        constexpr U required=D3D12_FORMAT_SUPPORT1_TEXTURE2D|D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
        if(FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,&support,sizeof(support))) ||
           (support.Support1&required)!=required) return false;
        D3D12_HEAP_PROPERTIES props{};
        props.Type=D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width=columns*16;
        desc.Height=((capacity+columns-1)/columns)*4;
        desc.Format=DXGI_FORMAT_BC7_UNORM;
        desc.DepthOrArraySize=desc.MipLevels=desc.SampleDesc.Count=1;
        if(FAILED(device->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&desc,state,nullptr,
                                                 IID_PPV_ARGS(&texture))))
            throw std::runtime_error("BC7 voxel colormap allocation failed");
        texture->SetName(L"Voxel colormap BC7 physical pages");
        registry=heap;
        srv=registry->allocate();
        registry->createSrvTexture2D(device,texture.Get(),desc.Format,srv);
        allocationBytes=device->GetResourceAllocationInfo(0,1,&desc).SizeInBytes;
        textureBytes=pitch*(desc.Height/4);
        uploadOffset=(headerSize+511u)&~511u;
        uploadBytes=((batch+columns-1)/columns)*pitch;
        src.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint={uploadOffset,{desc.Format,columns*16,uploadBytes/pitch*4,1,pitch}};
        dst.pResource=texture.Get();
        dst.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        return true;
    }
    void copy(ID3D12GraphicsCommandList* cmd,ID3D12Resource* stage,U source,U slot,U count) {
        transition(cmd,D3D12_RESOURCE_STATE_COPY_DEST);
        src.pResource=stage;
        while(count) {
            U x=source%columns,y=source/columns;
            U n=std::min(count,columns-std::max(x,slot%columns));
            const D3D12_BOX box{x*16,y*4,0,(x+n)*16,y*4+4,1};
            cmd->CopyTextureRegion(&dst,(slot%columns)*16,(slot/columns)*4,0,&src,&box);
            slot+=n;
            source+=n;
            count-=n;
        }
    }
    void finish(ID3D12GraphicsCommandList* cmd) {
        transition(cmd,D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    }
};
}
