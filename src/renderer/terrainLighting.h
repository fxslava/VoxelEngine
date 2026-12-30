#pragma once
#include "core/atmosphere.h"
#include "material/contract.h"
#include "renderer/passes/renderContext.h"
#include "rhi/pipeline/pipelineManager.h"
#include "core/logger.h"
#include "renderer/probeTransport.h"

namespace renderer {
// One owner per pipeline. Frame-indexed lifetimes follow the direct queue's
// allocator fence, including settings changes while previous draws are pending.
class TerrainLighting {
    using PSO = Microsoft::WRL::ComPtr<ID3D12PipelineState>;
    struct Frame {
        rhi::gpuBuffer timestamps;
        std::unique_ptr<rhi::gpuTexture> retired;
        bool resolved = false;
    };
    rhi::poolDescriptorAllocator dsv;
    std::vector<std::unique_ptr<Frame>> frames;
    std::unique_ptr<rhi::gpuTexture> depth;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queries;
    UINT64 frequency = 0, captured = UINT64_MAX;
    ProbeTransport transport;
    PSO shadow;
    LightingData captureData{};

    void stamp(const RenderContext& ctx, rhi::d3d12CommandList& cmd, UINT i) {
        cmd.getGraphicsCommandList()->EndQuery(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,8*ctx.frameIndex+i);
    }
    void begin(const RenderContext& ctx, rhi::d3d12CommandList& cmd) {
        auto& f = *frames[ctx.frameIndex];
        f.retired.reset();
        if (f.resolved) {
            auto t = static_cast<const UINT64*>(f.timestamps.mapForRead(64));
            if (t) {
                auto ms = [&](int i){ return float(1000.*(t[i+1]-t[i])/frequency); };
                gLightingStats.shadowMs=ms(0);
                gLightingStats.giMs=ms(2)+ms(4);
                gLightingStats.compositionMs=ms(6);
                f.timestamps.unmapAfterRead();
            }
            f.resolved=false;
        }
        stamp(ctx,cmd,0);
    }
public:
    void initialize(rhi::graphicsDevice* device, rhi::PipelineManager* pm,
                    const std::vector<D3D12_INPUT_ELEMENT_DESC>& layout, ID3D12RootSignature* rs,
                    const std::vector<rhi::ShaderMacro>& vertexDefines) {
        transport.initialize(device,pm,layout,rs,vertexDefines);
        auto native=device->getNativeDevice();
        UINT count=device->getSettings().frameCount;
        if(!dsv.initialize(native,D3D12_DESCRIPTOR_HEAP_TYPE_DSV,count+2,false))
            throw std::runtime_error("Shadow DSV pool");
        D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,8*count,0};
        DX_CHECK(native->CreateQueryHeap(&desc,IID_PPV_ARGS(&queries)));
        DX_CHECK(device->getMainQueue()->getNativeQueue()->GetTimestampFrequency(&frequency));
        for(UINT i=0;i<count;++i) {
            auto f=std::make_unique<Frame>();
            if(!f->timestamps.create(device->getAllocator(),64,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST))
                throw std::runtime_error("Lighting timestamps");
            f->timestamps.setName("Lighting timestamps");
            frames.push_back(std::move(f));
        }
        auto path=core::getAssetFullPath(L"shaders/caster.hlsl");
        auto state=rhi::RenderStateDesc::Opaque();
        state.rasterizer.CullMode=D3D12_CULL_MODE_NONE;
        shadow=pm->getGraphicsPSO("SunDepth",{path,L"VS",L"vs_6_2",{}},{path,L"PS",L"ps_6_2",{}},
                                  layout,{},DXGI_FORMAT_D32_FLOAT,state);
    }
    void configure(const RenderContext& ctx, LightingData& d) const {
        auto& s=gLightingSettings;
        auto L=s.sunDirection(), rgb=s.sunRGB();
        d.lightDir={L[0],L[1],L[2],s.sunIntensity};
        d.lightColor={rgb[0],rgb[1],rgb[2],1};
        d.sky={s.skyColor[0],s.skyColor[1],s.skyColor[2],s.skyIntensity};
        if (!wave6::settings.isolated()) prepareEnvironment(s,d.environment);
        d.fixture=DirectX::XMFLOAT4(gLightingFixture.data());
        d.lightingView=s.view;
        d.lightingFrame=UINT(ctx.absoluteFrameCount);
        if(captured!=ctx.absoluteFrameCount) return;
        d.shadowMap=captureData.shadowMap;
        d.cascadeCount=captureData.cascadeCount;
        d.splitEnds=captureData.splitEnds;
        d.shadowPitch=captureData.shadowPitch;
        std::copy_n(captureData.lightVP,4,d.lightVP);
        d.shadowSize=s.resolution;
        d.pcf=s.pcf;
        d.depthBias=s.depthBias;
        d.normalBias=s.normalBias;
    }

    template<class Draw> void capture(const RenderContext& ctx, rhi::d3d12CommandList& cmd, bool stableCover, Draw draw) {
        using namespace DirectX;
        if (isGBufferDebugMode(ctx.viewMode) || wave6::settings.isolated()) return;
        begin(ctx,cmd);
        static const auto reuse=core::renderingOption("ISOLITH_CAPTURE_REUSE", ctx.device->integratedProfile(), 3);
        // No cache hit across skipped render frames, scene resets or new mesh publication.
        const bool same=stableCover && captured!=UINT64_MAX && captured+1==ctx.absoluteFrameCount;
        const int priorCascades=captureData.cascadeCount;
        captured=ctx.absoluteFrameCount;
        auto& s=gLightingSettings;
        auto list=cmd.getGraphicsCommandList();
        UINT n=s.resolution;
        UINT side=s.shadows ? (s.cascades==1 ? n : 2*n) : 0;
        if(depth && depth->getWidth()!=side)
            frames[ctx.frameIndex]->retired=std::move(depth);
        captureData.cascadeCount=0;
        gLightingStats.shadowBytes=0;
        if (side) {
            rhi::GraphicsDetail setup(list,"Shadow setup");
            const bool canReuse=(reuse&1) && same && depth && priorCascades==s.cascades;
            if(!depth) {
                depth=std::make_unique<rhi::gpuTexture>();
                if (!depth->createDepthWithViews(ctx.device->getNativeDevice(),ctx.device->getAllocator(),
                        &dsv,side,side,DXGI_FORMAT_D32_FLOAT,ctx.device->getRegistry()))
                    throw std::runtime_error("Sun depth atlas");
                depth->setName("Sun cascades");
            }
            gLightingStats.shadowBytes=depth->getAllocationSize();
            cmd.transitionBarrier(depth.get(),D3D12_RESOURCE_STATE_DEPTH_WRITE);
            auto handle=depth->getDsv();
            if(!canReuse) cmd.clearDepthStencil(handle);
            list->OMSetRenderTargets(0,nullptr,FALSE,&handle.cpuHandle);
            cmd.setPipelineState(shadow.Get());
            if(ctx.captureSunDepth) *ctx.captureSunDepth=depth.get();
            captureData.shadowMap=depth->getSrv().index;
            captureData.cascadeCount=s.cascades;
            auto L=s.moonCastsShadows() ? s.environment.moonDirection() : s.sunDirection();
            auto dir=XMVectorSet(L[0],L[1],L[2],0);
            auto up=std::abs(L[1])>.99f ? XMVectorSet(0,0,1,0) : XMVectorSet(0,1,0,0);
            auto basis=XMMatrixLookToLH(XMVectorZero(),-dir,up);
            auto eye=XMVector3TransformCoord(XMMatrixInverse(nullptr,ctx.viewMatrix).r[3],basis);
            float splits[4]{}, pitch[4]{};
            setup.finish();
            for(int i=0;i<s.cascades;++i) {
                // Spherical shells stay fixed through rotations and include the
                // entire off-axis receiver set. Extrude along the sun for casters.
                float radius=s.shadowDistance*s.splits[i]/s.splits[s.cascades-1];
                splits[i]=radius;
                radius*=1.02f;
                pitch[i]=2*radius/n;
                auto snap=[&](float v){return std::round(v/pitch[i])*pitch[i];};
                float x=snap(XMVectorGetX(eye)), y=snap(XMVectorGetY(eye));
                float z=XMVectorGetZ(eye);
                float span=std::max(8192.f, radius*1.1f);
                auto vp=basis*XMMatrixOrthographicOffCenterLH(x-radius,x+radius,y-radius,y+radius,z-span,z+span);
                const auto prior=captureData.lightVP[i];
                XMStoreFloat4x4(&captureData.lightVP[i],XMMatrixTranspose(vp));
                if(canReuse && !std::memcmp(&prior,&captureData.lightVP[i],sizeof(prior))) {
                    vgtrace::mark("Shadow reuse",i);
                    continue;
                }
                LONG u=(i&1)*n,v=(i>>1)*n;
                if(canReuse) {
                    const D3D12_RECT rect{u,v,u+LONG(n),v+LONG(n)};
                    list->ClearDepthStencilView(handle.cpuHandle,D3D12_CLEAR_FLAG_DEPTH,1.f,0,1,&rect);
                }
                cmd.setViewport({float(u),float(v),float(n),float(n),0,1});
                cmd.setScissorRect({u,v,u+LONG(n),v+LONG(n)});
                static constexpr const char* labels[] = {"Shadow 0","Shadow 1","Shadow 2","Shadow 3"};
                rhi::GraphicsDetail shadowQuery(list, labels[i], true, pitch[i]);
                draw(vp,i,captureData,shadow.Get());
            }
            captureData.splitEnds=XMFLOAT4(splits);
            captureData.shadowPitch=XMFLOAT4(pitch);
            list->OMSetRenderTargets(0,nullptr,FALSE,nullptr);
            cmd.transitionBarrier(depth.get(),D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        }
        stamp(ctx,cmd,1);
        stamp(ctx,cmd,2);
        transport.capture(ctx,cmd,captureData,same && (reuse&2),draw);
        stamp(ctx,cmd,3);
    }
    void integrate(const RenderContext& ctx, rhi::d3d12CommandList& cmd, LightingData& d) {
        if (captured!=ctx.absoluteFrameCount) return;
        stamp(ctx,cmd,4);
        transport.integrate(ctx,cmd,d,captureData);
        stamp(ctx,cmd,5);
        stamp(ctx,cmd,6);
    }
    void end(const RenderContext& ctx, rhi::d3d12CommandList& cmd) {
        if (captured!=ctx.absoluteFrameCount) return;
        stamp(ctx,cmd,7);
        auto& f=*frames[ctx.frameIndex];
        cmd.getGraphicsCommandList()->ResolveQueryData(queries.Get(),D3D12_QUERY_TYPE_TIMESTAMP,
                                                       ctx.frameIndex*8,8,f.timestamps.getNative(),0);
        f.resolved=true;
        if(ctx.absoluteFrameCount%30==0) {
            auto& t=gLightingStats;
            LOG_INFO("[Lighting] frame {} shadowMs {} giMs {} composeMs {} depthBytes {} atlasBytes {} pages {} active {} pending {} updates {} latencyMs {}",
                     ctx.absoluteFrameCount,t.shadowMs,t.giMs,t.compositionMs,t.shadowBytes,t.atlasBytes,
                     t.residentPages,t.activeProbes,t.invalidProbes,t.updates,t.convergenceMs);
        }
    }
};
}
