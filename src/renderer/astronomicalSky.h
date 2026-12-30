#pragma once
#include "core/assetInput.h"
#include "core/lightingSettings.h"
#include "renderer/passes/renderContext.h"
#include "rhi/device/gpuTimestampProfiler.h"
#include "rhi/dxHelper.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuTexture.h"
#include <fstream>

namespace renderer {
// Uploaded once on first night use. The catalog and texture are immutable.
// The transient list is written and consumed in order on the graphics queue.
class AstronomicalSky {
    using U=uint32_t;
    rhi::gpuBuffer staging,catalog,bins;
    rhi::gpuTexture galaxy;
    rhi::bindlessRegistry* registry=nullptr;
    rhi::bindlessIndex catalogSrv,binsSrv,binsUav,galaxySrv;
    ID3D12PipelineState *clear=nullptr,*project=nullptr;
    ID3D12RootSignature* signature;
    U width=0,count=0,mips=0,stagingFrame=~0u;
    bool attempted=false,loaded=false;

    rhi::bindlessIndex rawSrv(ID3D12Device* device,rhi::gpuBuffer& buf) {
        const auto index=registry->allocate();
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
        d.Format=DXGI_FORMAT_R32_TYPELESS;
        d.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements=U(buf.getSize()/4);
        d.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(buf.getNative(),&d,registry->getCpuHandle(index));
        return index;
    }

    bool upload(const RenderContext& ctx,rhi::d3d12CommandList& cmd,const std::filesystem::path& path) {
        // Little endian AST1. All mip rows are tightly packed, including 2x1 and 1x1.
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        if(!file) return false;
        const auto size=file.tellg();
        file.seekg(0);
        U header[4]{};
        if(!file.read(reinterpret_cast<char*>(header),sizeof(header)) || std::memcmp(header,"AST1",4))
            return false;
        count=header[1];
        width=header[2];
        if(!count || count>1048576 || width<4 || width>8192 || (width&(width-1)) || header[3]!=width/2)
            return false;
        const U starBytes=count*32;
        std::streamoff expected=sizeof(header)+starBytes;
        for(U w=width;w;w>>=1) {
            ++mips;
            expected+=8*w*std::max(1u,w/2);
        }
        if(std::streamoff(size)!=expected) return false;

        auto* allocator=ctx.device->getAllocator();
        auto* device=ctx.device->getNativeDevice();
        registry=ctx.device->getRegistry();
        constexpr auto format=DXGI_FORMAT_R16G16B16A16_FLOAT;
        if(!galaxy.createTexture2D(allocator,width,width/2,format,D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_FLAG_NONE,nullptr,uint16_t(mips))) return false;
        const auto desc=galaxy.getNative()->GetDesc();
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> layouts(mips);
        UINT64 bytes=0;
        device->GetCopyableFootprints(&desc,0,mips,0,layouts.data(),nullptr,nullptr,&bytes);
        // Reserve one head per possible 16x16 tile up to the DX12 texture limit.
        // Each projected source overlaps at most four tiles and owns one 64-byte record.
        constexpr U heads=4*1024*1024;
        if(!staging.create(allocator,bytes+starBytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ) ||
           !catalog.create(allocator,starBytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST) ||
           !bins.create(allocator,heads+64*count,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) return false;
        auto* data=static_cast<char*>(staging.map());
        file.read(data+bytes,starBytes);
        for(const auto& l:layouts)
            for(U y=0;y<l.Footprint.Height;++y)
                file.read(data+l.Offset+y*l.Footprint.RowPitch,8*l.Footprint.Width);
        staging.unmap();
        if(!file) return false;

        galaxySrv=registry->allocate();
        registry->createSrvTexture2D(device,galaxy.getNative(),format,galaxySrv);
        catalogSrv=rawSrv(device,catalog);
        binsSrv=rawSrv(device,bins);
        binsUav=registry->allocate();
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
        view.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;
        view.Format=DXGI_FORMAT_R32_TYPELESS;
        view.Buffer.NumElements=U(bins.getSize()/4);
        view.Buffer.Flags=D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(bins.getNative(),nullptr,&view,registry->getCpuHandle(binsUav));

        auto* list=cmd.getGraphicsCommandList();
        list->CopyBufferRegion(catalog.getNative(),0,staging.getNative(),bytes,starBytes);
        for(U i=0;i<mips;++i) {
            D3D12_TEXTURE_COPY_LOCATION src{},dst{};
            src.pResource=staging.getNative();
            src.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint=layouts[i];
            dst.pResource=galaxy.getNative();
            dst.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.SubresourceIndex=i;
            list->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        }
        stagingFrame=ctx.frameIndex;
        cmd.transitionBarrier(&catalog,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmd.transitionBarrier(&galaxy,D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        LOG_INFO("[Sky] {} catalog stars, {}x{} HDR, {} mip levels",count,width,width/2,mips);
        return true;
    }

public:
    AstronomicalSky(ID3D12RootSignature* rs,rhi::PipelineManager* pm):signature(rs) {
        const auto path=core::getAssetFullPath(L"shaders/starBins.hlsl");
        clear=pm->getComputePSO("StarClear",{path,L"Clear",L"cs_6_2",{}});
        project=pm->getComputePSO("StarProject",{path,L"Project",L"cs_6_2",{}});
    }
    ~AstronomicalSky() {
        for(auto index:{catalogSrv,binsSrv,binsUav,galaxySrv})
            if(index.isValid()) registry->free(index);
    }
    void record(const RenderContext& ctx,rhi::d3d12CommandList& cmd,LightingData& d) {
        if(stagingFrame==ctx.frameIndex) {
            staging.destroy(); // The frame slot's fence has completed.
            stagingFrame=~0u;
        }
        const auto& e=gLightingSettings.environment;
        if(!e.enabled || d.environment[5].w<=0 || (e.stars<=0 && e.milkyWay<=0)) return;
        if(!attempted) {
            attempted=true;
            const char* overridePath=std::getenv("ISOLITH_ASTRONOMY");
            const auto path=overridePath ? std::filesystem::path(overridePath) : core::assetInput("assets/sky/astronomy.bin");
            loaded=upload(ctx,cmd,path);
            if(!loaded) LOG_WARN("[Sky] Cannot load AST1 sky data at {}",path.string());
        }
        if(!loaded) return;
        const U w=ctx.renderWidth,h=ctx.renderHeight,tilesX=(w+15)/16,tiles=tilesX*((h+15)/16);
        if(!tiles || tiles>1024*1024) return;
        const float a=DirectX::XMConvertToRadians(e.skyRotation+15*e.siderealTime);
        const float t=DirectX::XMConvertToRadians(e.skyTilt);
        d.astroView={binsSrv.index,galaxySrv.index,w,h};
        d.astroMeta={width,count,tiles,mips};
        d.astroAxis={std::cos(a),std::sin(a),std::cos(t),std::sin(t)};
        d.astroGain={16*e.stars*std::exp2(e.stellarExposure),e.milkyWay*std::exp2(e.galaxyExposure),
                     e.stellarSaturation,e.galaxySaturation};
        d.astroOptics={e.starHalo,e.starSpikes,e.scintillation,e.skyExtinction};
        if(!clear || !project) d.astroGain.x=0;
        if(d.astroGain.x<=0) return;

        rhi::GraphicsDetail timer(cmd.getGraphicsCommandList(),"Catalog star bins");
        cmd.transitionBarrier(&bins,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd.setComputeRootSignature(signature);
        cmd.bindComputeBindlessHeaps(registry->getHeap());
        cmd.setPipelineState(clear);
        auto cb=ctx.dynamicBuffers->allocate(ctx.frameIndex,sizeof(d),256);
        std::memcpy(cb.cpuAddress,&d,sizeof(d));
        cmd.setComputeRootConstantBufferView(UINT(rhi::GlobalRootSignatureSlot::LightingDataCBV),cb.gpuAddress);
        cmd.pushComputeConstants(std::array<U,4>{catalogSrv.index,binsUav.index,tilesX,0});
        cmd.dispatch((tiles+127)/128,1,1);
        D3D12_RESOURCE_BARRIER b{};
        b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource=bins.getNative();
        vgtrace::barriers(cmd.getGraphicsCommandList(),1,&b);
        cmd.setPipelineState(project);
        cmd.dispatch((count+127)/128,1,1);
        cmd.transitionBarrier(&bins,D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
};
}
