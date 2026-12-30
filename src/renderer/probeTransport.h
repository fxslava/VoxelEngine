#pragma once
#include "rhi/device/gpuTimestampProfiler.h"
#include "renderer/probeScheduler.h"
#include "renderer/passes/renderContext.h"
#include "core/lightingSettings.h"
#include "core/graphicsOptions.h"

namespace renderer {
// GPU jobs consume an immutable frame-local address table. The atlas and
// capture volume never leave the graphics queue. No CUDA ownership transfer.
inline bool probeLookup(bool integrated) {
    static const bool enabled=core::renderingOption("ISOLITH_PROBE_LOOKUP", integrated)!=0;
    return enabled;
}

class ProbeTransport {
    using U=uint32_t;
    static constexpr U stride=256;
    struct Buffer {
        rhi::gpuBuffer data;
        rhi::bindlessRegistry* registry=nullptr;
        rhi::bindlessIndex srv,uav;
        ~Buffer() {
            if (srv.isValid()) registry->free(srv);
            if (uav.isValid()) registry->free(uav);
        }
        void create(rhi::graphicsDevice* device,U bytes,bool writable) {
            registry=device->getRegistry();
            if(!data.create(device->getAllocator(),bytes,
                            writable?D3D12_HEAP_TYPE_DEFAULT:D3D12_HEAP_TYPE_UPLOAD,
                            writable?D3D12_RESOURCE_STATE_UNORDERED_ACCESS:D3D12_RESOURCE_STATE_GENERIC_READ,
                            writable?D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS:D3D12_RESOURCE_FLAG_NONE))
                throw std::runtime_error("Probe allocation failed");
            auto* native=device->getNativeDevice();
            srv=registry->allocate();
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
            d.Format=DXGI_FORMAT_R32_TYPELESS;
            d.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Buffer.NumElements=bytes/4;
            d.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
            native->CreateShaderResourceView(data.getNative(),&d,registry->getCpuHandle(srv));
            if(writable) {
                uav=registry->allocate();
                D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
                v.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;
                v.Format=DXGI_FORMAT_R32_TYPELESS;
                v.Buffer.NumElements=bytes/4;
                v.Buffer.Flags=D3D12_BUFFER_UAV_FLAG_RAW;
                native->CreateUnorderedAccessView(data.getNative(),nullptr,&v,registry->getCpuHandle(uav));
            }
        }
        void upload(const void* src,size_t size) {
            if(size) {
                std::memcpy(data.map(),src,size);
                data.unmap();
            }
        }
    };
    struct Ring {
        Buffer table,jobs,counts;
        rhi::gpuBuffer readback;
        bool counted=false;
        std::unique_ptr<Buffer> oldAtlas,oldCells;
    };
    std::vector<std::unique_ptr<Ring>> ring;
    std::unique_ptr<Buffer> atlas,cells;
    ProbeScheduler scheduler;
    bool surfaceReady=false;
    DirectX::XMFLOAT4 previousVolume{};
    ID3D12PipelineState *voxelize=nullptr,*clear=nullptr,*trace=nullptr,*classify=nullptr;
    ID3D12RootSignature* signature=nullptr;
    static void bind(const RenderContext& ctx,rhi::d3d12CommandList& cmd,const LightingData& d) {
        auto cb=ctx.dynamicBuffers->allocate(ctx.frameIndex,sizeof(d),256);
        std::memcpy(cb.cpuAddress,&d,sizeof(d));
        cmd.setComputeRootConstantBufferView(UINT(rhi::GlobalRootSignatureSlot::LightingDataCBV),cb.gpuAddress);
    }
public:
    void initialize(rhi::graphicsDevice* device, rhi::PipelineManager* pm,
                    const std::vector<D3D12_INPUT_ELEMENT_DESC>& layout, ID3D12RootSignature* rs,
                    const std::vector<rhi::ShaderMacro>& vertexDefines) {
        signature=rs;
        for(U i=0;i<device->getSettings().frameCount;++i)
            ring.push_back(std::make_unique<Ring>());
        auto path=core::getAssetFullPath(L"shaders/probeCapture.hlsl");
        auto state=rhi::RenderStateDesc::NoDepth();
        state.rasterizer.CullMode=D3D12_CULL_MODE_NONE;
        voxelize=pm->getGraphicsPSO("CaptureSurfaces",{path,L"VS",L"vs_6_2",vertexDefines},{path,L"PS",L"ps_6_2",{}},
                                   layout,{},DXGI_FORMAT_UNKNOWN,state);
        clear=pm->getComputePSO("ClearSurfaces",{path,L"Clear",L"cs_6_2",{}});
        path=core::getAssetFullPath(L"shaders/probeTrace.hlsl");
        std::vector<rhi::ShaderMacro> defines;
        if(probeLookup(device->integratedProfile())) defines.push_back({L"PROBE_LOOKUP",L"1"});
        classify=pm->getComputePSO("CountProbes",{path,L"Count",L"cs_6_2",defines});
        trace=pm->getComputePSO("TraceProbes",{path,L"Trace",L"cs_6_2",{}});
    }
    template<class Draw> void capture(const RenderContext& ctx,rhi::d3d12CommandList& cmd,
                                     LightingData& d,bool sameCover,Draw draw) {
        const bool previousReady=surfaceReady;
        surfaceReady=false;
        auto& f=*ring[ctx.frameIndex];
        auto& s=gLightingSettings;
        auto& stats=gLightingStats;
        // The frame allocator fence already retired this ring element.
        if(f.counted) {
            auto values=static_cast<const U*>(f.readback.mapForRead(2048*4));
            if(values) {
                U good=0,bad=0;
                for(U i=0;i<2048;++i) {
                    good+=values[i]&65535;
                    bad+=values[i]>>16;
                }
                stats.classifiedActive=good;
                stats.classifiedInvalid=bad;
                f.readback.unmapAfterRead();
            }
            f.counted=false;
        }
        f.oldAtlas.reset();
        f.oldCells.reset();
        U bytes=s.gi ? U(s.probeMemoryMB)<<20 : 0;
        if(atlas && atlas->data.getSize()!=bytes) {
            f.oldAtlas=std::move(atlas);
            scheduler.clear();
        }
        stats.atlasBytes=bytes;
        if(!s.gi) {
            f.oldCells=std::move(cells);
            stats.updates=stats.activeProbes=stats.invalidProbes=stats.residentPages=0;
            stats.classifiedActive=stats.classifiedInvalid=0;
            stats.convergenceMs=-1;
            return;
        }
        const U grid=s.captureGrid;
        const U cellBytes=grid*grid*(grid+1)*4;
        if(cells && cells->data.getSize()!=cellBytes) {
            // Previous submissions may still read the old surface grid.
            f.oldCells=std::move(cells);
            scheduler.clear();
        }
        const bool sameGrid=cells!=nullptr;
        if(!cells) {
            cells=std::make_unique<Buffer>();
            cells->create(ctx.device,cellBytes,true);
            cells->data.setName("Probe cells");
        }
        if(!atlas) {
            atlas=std::make_unique<Buffer>();
            atlas->create(ctx.device,bytes,true);
            atlas->data.setName("Probe atlas");
        }
        if(!f.table.data.isValid()) {
            f.table.create(ctx.device,sizeof(scheduler.table),false);
            f.table.data.setName("Probe table");
            f.jobs.create(ctx.device,2048*sizeof(ProbeUpdate),false);
            f.jobs.data.setName("Probe jobs");
            f.counts.create(ctx.device,2048*4+(probeLookup(ctx.device->integratedProfile())?2048*64*16:0),true);
            f.counts.data.setName("Probe classification");
            if(!f.readback.create(ctx.device->getAllocator(),2048*4,D3D12_HEAP_TYPE_READBACK,
                                  D3D12_RESOURCE_STATE_COPY_DEST))
                throw std::runtime_error("Probe statistics");
            f.readback.setName("Probe readback");
        }
        auto inv=DirectX::XMMatrixInverse(nullptr,ctx.viewMatrix);
        DirectX::XMFLOAT3 p,forward;
        DirectX::XMStoreFloat3(&p,inv.r[3]);
        DirectX::XMStoreFloat3(&forward,inv.r[2]);
        d.spacing=s.probeSpacing/s.probeDensity;
        // Keep the capture grid locked to the lattice when the camera moves.
        // Preserve the full 128-probe span and the exterior sky witness.
        d.captureGrid=grid;
        float h=d.spacing*(128.f/grid);
        auto corner=[&](float a){return (std::floor(a/h)-(.5f*grid+.5f))*h;};
        d.volume={corner(p.x),corner(p.y),corner(p.z),h};
        uint64_t key=0;
        auto mix=[&](float v){U u; std::memcpy(&u,&v,4); key=(key^u)*1099511628211ULL;};
        for(auto v:s.sunRGB())mix(v);
        for(auto v:s.skyColor)mix(v);
        mix(float(s.cine.atmosphere));
        if(s.cine.atmosphere) for(auto v:{s.cine.rayleigh,s.cine.mie,s.cine.absorption}) mix(v);
        const auto& e=s.environment;
        if (e.enabled) {
            // Visibility of a disk, stars and halos never changes GI.
            mix(1);
            for(auto v:{e.moonAzimuth,e.moonElevation,e.moonIntensity,e.phase,float(e.moonLighting),
                        e.attenuation,e.nightBrightness,float(e.bounce),e.bounceStrength}) mix(v);
            for(auto v:e.moonColor) mix(v);
            for(auto v:e.zenith) mix(v);
            for(auto v:e.horizon) mix(v);
        }
        for(auto v:gLightingFixture)mix(v);
        for(float v:{s.azimuth,s.elevation,s.sunIntensity,s.skyIntensity,s.shadowDistance,
                     float(s.shadows),float(s.pcf),float(s.resolution),float(s.cascades),s.normalBias,s.depthBias})mix(v);
        for(auto v:s.splits)mix(v);
        scheduler.schedule({p.x,p.y,p.z},{forward.x,forward.y,forward.z},d.spacing,
                           bytes/(64*stride),s.updateBudget,key,ctx.registry);
        stats.updates=U(scheduler.updates.size());
        stats.activeProbes=scheduler.activeProbes;
        stats.invalidProbes=scheduler.invalidProbes;
        stats.residentPages=scheduler.residentPages;
        stats.convergenceMs=scheduler.convergenceMs;
        if(!stats.updates) {
            stats.classifiedActive=stats.classifiedInvalid=0;
            // Above the probe domain the vertical column projection can
            // still see terrain. Keep that evidence for sky and fog only.
            const auto& c=s.cine;
            if(!(e.enabled||c.atmosphere||c.mist||c.heightFog||c.localFog||c.volumetric||c.diagnostic==5||c.diagnostic==6)) return;
        } else {
            f.table.upload(scheduler.table.data(),sizeof(scheduler.table));
            f.jobs.upload(scheduler.updates.data(),stats.updates*sizeof(ProbeUpdate));
        }
        vgtrace::mark("Probe updates", stats.updates);
        // Probe scheduling and relighting still run. Only the exact, immutable
        // surface and exterior-column raster can be retained across frames.
        surfaceReady=true;
        if(previousReady && sameGrid && sameCover &&
           !std::memcmp(&previousVolume,&d.volume,sizeof(previousVolume))) {
            vgtrace::mark("GI reuse",grid);
            return;
        }
        previousVolume=d.volume;
        rhi::GraphicsDetail clearQuery(cmd.getGraphicsCommandList(),"GI Clear");
        d.cells=cells->uav.index;
        cmd.transitionBarrier(&cells->data,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd.setComputeRootSignature(signature);
        cmd.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());
        cmd.setPipelineState(clear);
        bind(ctx,cmd,d);
        // One dispatch row per XY slab, plus the XZ exterior plane.
        cmd.dispatch(grid*grid/256,grid+1,1);
        D3D12_RESOURCE_BARRIER b{};
        b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource=cells->data.getNative();
        vgtrace::barriers(cmd.getGraphicsCommandList(),1,&b);
        clearQuery.finish();
        rhi::GraphicsDetail captureQuery(cmd.getGraphicsCommandList(),"GI Capture",true);
        cmd.getGraphicsCommandList()->OMSetRenderTargets(0,nullptr,FALSE,nullptr);
        cmd.setViewport({0,0,float(2*grid),float(2*grid),0,1});
        cmd.setScissorRect({0,0,LONG(2*grid),LONG(2*grid)});
        cmd.setPipelineState(voxelize);
        ctx.bindLightingData(cmd,d);
        draw(DirectX::XMMatrixIdentity(),-1,d,voxelize);
        cmd.transitionBarrier(&cells->data,D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    }
    void integrate(const RenderContext& ctx,rhi::d3d12CommandList& cmd,LightingData& d,const LightingData& capture) {
        if(!gLightingSettings.gi || (scheduler.updates.empty() && d.cine[20].y==0 && !gLightingSettings.environment.enabled)) return;
        auto& f=*ring[ctx.frameIndex];
        d.spacing=capture.spacing;
        d.volume=capture.volume;
        d.captureGrid=capture.captureGrid;
        d.cells=cells->srv.index;
        if(scheduler.updates.empty()) return;
        rhi::GraphicsDetail traceQuery(cmd.getGraphicsCommandList(),"Probe Trace");
        d.pages=f.table.srv.index;
        d.jobs=f.jobs.srv.index;
        d.atlas=atlas->uav.index;
        d.history=gLightingSettings.temporal;
        d.indirectScale=gLightingSettings.indirectIntensity;
        d.useProbes=1;
        cmd.transitionBarrier(&atlas->data,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd.setComputeRootSignature(signature);
        cmd.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());
        cmd.setPipelineState(trace);
        bind(ctx,cmd,d);
        cmd.dispatch(U(scheduler.updates.size()),1,1);
        cmd.transitionBarrier(&atlas->data,D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        traceQuery.finish();
        rhi::GraphicsDetail publishQuery(cmd.getGraphicsCommandList(),"Probe Publish");
        d.atlas=atlas->srv.index;
        cmd.transitionBarrier(&f.counts.data,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        bind(ctx,cmd,d);
        cmd.setPipelineState(classify);
        cmd.pushComputeConstants(std::array<U,4>{f.counts.uav.index,0,0,0});
        cmd.dispatch(2048,1,1);
        cmd.transitionBarrier(&f.counts.data,D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd.getGraphicsCommandList()->CopyBufferRegion(f.readback.getNative(),0,f.counts.data.getNative(),0,2048*4);
        if(probeLookup(ctx.device->integratedProfile())) {
            cmd.transitionBarrier(&f.counts.data,D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            d.pages=f.counts.srv.index;
        }
        f.counted=true;
    }
};
}
