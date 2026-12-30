#pragma once
#include "renderer/exposureMeter.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace renderer {
// Same pinhole convention as cinematicSky. The two vectors map a unit
// disk to the apparent ellipse away from the centre of the image.
struct SolarDisk {
    DirectX::XMFLOAT2 uv{},right{},up{};
    float feather=0;
    explicit operator bool() const { return feather>0; }
};
inline SolarDisk projectSolarDisk(const RenderContext& ctx, bool enabled) {
    const auto& s=gLightingSettings;
    if(!enabled || !s.cine.flare || s.cine.flareIntensity<=0 || s.cine.diagnostic ||
       gShadowReview.view || s.sunIntensity<=0 || (!s.environment.enabled && !s.cine.atmosphere) ||
       s.elevation<=-s.cine.sunRadius) return {};
    using namespace DirectX;
    const auto d=s.sunDirection();
    auto v=XMVector3TransformNormal(XMVectorSet(d[0],d[1],d[2],0),ctx.viewMatrix);
    XMFLOAT3 sun;
    XMStoreFloat3(&sun,v);
    if(sun.z<=.001f) return {};
    const float x=.5f*XMVectorGetX(ctx.projMatrix.r[0]), y=-.5f*XMVectorGetY(ctx.projMatrix.r[1]);
    SolarDisk disk;
    disk.uv={.5f+x*sun.x/sun.z,.5f+y*sun.y/sun.z};
    const float edge=(std::min)({disk.uv.x,1-disk.uv.x,disk.uv.y,1-disk.uv.y});
    if(edge<=0) return {};
    auto right=XMVector3Normalize(XMVector3Cross(XMVectorSet(0,1,0,0),v));
    auto derivative=[&](FXMVECTOR axis) {
        XMFLOAT3 a;
        XMStoreFloat3(&a,axis);
        const float size=XMConvertToRadians(s.cine.sunRadius)/sun.z;
        return XMFLOAT2{x*size*(a.x-sun.x*a.z/sun.z),y*size*(a.y-sun.y*a.z/sun.z)};
    };
    disk.right=derivative(right);
    disk.up=derivative(XMVector3Cross(v,right));
    const float f=(std::min)(edge/.065f,1.f);
    disk.feather=f*f*(3-2*f);
    return disk;
}
inline std::string solarHistory(uint64_t frame) {
    return "SolarMeter"+std::to_string(frame&1u);
}

// A pair of one-texel GPU histories on the direct queue. The metering
// group reads pre-bloom linear radiance and the winning depth surfaces.
class SolarMeter {
    using Clock=std::chrono::steady_clock;
    Clock::time_point last=Clock::now();
    uint64_t frame=UINT64_MAX;
    uint32_t width=0,height=0;
    DirectX::XMFLOAT2 prior{};
    ID3D12RootSignature* signature=nullptr;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
    struct Data { rgResourceHandle color,world,leaves,history,result; };
    struct Params {
        DirectX::XMFLOAT2 uv,right,up;
        float response;
        uint32_t reset;
        uint32_t leaves;
    };
    static_assert(sizeof(Params)==9*sizeof(uint32_t));
public:
    void initialize(ID3D12RootSignature* rs, rhi::PipelineManager* pm) {
        signature=rs;
        auto path=core::getAssetFullPath(L"shaders/solarMeter.hlsl");
        pso=pm->getComputePSO("SolarMeter",{path,L"MeasureDisk",L"cs_6_2",{}});
    }
    void schedule(renderGraph& graph,const RenderContext& ctx,const SolarDisk& disk,bool foliage) {
        const auto now=Clock::now();
        const float dt=std::getenv("ISOLITH_FIXED_REPLAY") ? 1.f/60 :
            std::clamp(std::chrono::duration<float>(now-last).count(),.001f,.10f);
        const bool cut=width!=ctx.renderWidth || height!=ctx.renderHeight ||
            frame+1!=ctx.absoluteFrameCount || cameraCut(ctx) ||
            std::abs(prior.x-disk.uv.x)>.12f || std::abs(prior.y-disk.uv.y)>.12f;
        Params params{disk.uv,disk.right,disk.up,1.f-std::exp(-dt*14.f),uint32_t(cut),0};
        prior=disk.uv;
        last=now;
        frame=ctx.absoluteFrameCount;
        width=ctx.renderWidth;
        height=ctx.renderHeight;
        graph.addPass<Data>("SolarVisibility",[&](rgBuilder& b,Data& d) {
            auto desc=textureDesc::renderTarget(1,1,DXGI_FORMAT_R16G16B16A16_FLOAT);
            desc.allowUAV=true;
            d.history=b.createPersistentTexture(solarHistory(frame^1),desc);
            d.result=b.createPersistentTexture(solarHistory(frame),desc);
            d.color=b.getTexture("SceneColor");
            d.world=b.getTexture("GBuffer_WorldPos");
            b.readCompute(d.color);
            b.readCompute(d.world);
            if(foliage) {
                d.leaves=b.getTexture("Foliage_Albedo");
                b.readCompute(d.leaves);
            }
            b.readCompute(d.history);
            b.writeCompute(d.result);
        },[this,ctx,foliage,params](const Data& d,rgExecutionContext& r,d3d12CommandList& list) {
            list.setComputeRootSignature(signature);
            list.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());
            list.setPipelineState(pso.Get());
            UINT args[]={r.getSrvIndex(d.color),r.getSrvIndex(d.world),
                         r.getSrvIndex(d.history),r.getUavIndex(d.result)};
            list.getGraphicsCommandList()->SetComputeRoot32BitConstants(0,4,args,0);
            auto constants=params;
            constants.leaves=foliage?r.getSrvIndex(d.leaves):UINT32_MAX;
            ctx.bindComputeVoxelWorldData(list,constants);
            list.dispatch(1,1,1);
        });
    }
};
}
