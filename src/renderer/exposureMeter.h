#pragma once
#include "renderer/passes/iRenderPass.h"
#include "core/lightingSettings.h"
#include <chrono>

namespace renderer {
inline bool cameraCut(const RenderContext& c) {
    using namespace DirectX;
    auto now=XMMatrixInverse(nullptr,c.viewMatrix);
    auto prev=XMMatrixInverse(nullptr,c.prevViewMatrix);
    return XMVectorGetX(XMVector3LengthSq(now.r[3]-prev.r[3]))>400 ||
           XMVectorGetX(XMVector3Dot(now.r[2],prev.r[2]))<.85f ||
           !XMVector4Equal(c.projMatrix.r[0],c.prevProjMatrix.r[0]) ||
           !XMVector4Equal(c.projMatrix.r[1],c.prevProjMatrix.r[1]);
}

inline std::string meterName(uint64_t frame) {
    return "EyeState"+std::to_string(frame&1);
}
inline textureDesc eyeDesc() {
    auto d=textureDesc::renderTarget(65,1,DXGI_FORMAT_R16G16B16A16_FLOAT);
    d.allowUAV=true;
    return d;
}

// The direct queue consumes the previous 65 texels before the next write.
// This history does not require CPU readback or a per-frame descriptor update.
class ExposureMeter {
    using Clock=std::chrono::steady_clock;
    Clock::time_point last=Clock::now();
    uint64_t frame=UINT64_MAX;
    uint32_t width=0,height=0;
    ID3D12RootSignature* signature;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> tiles,reduce;
    struct Data { rgResourceHandle src, old, dst; };
    struct Settings {
        DirectX::XMFLOAT4 limits, response;
        uint32_t reset, automaticLamp;
    };
public:
    void initialize(ID3D12RootSignature* rs, rhi::PipelineManager* pm) {
        signature=rs;
        auto path=core::getAssetFullPath(L"shaders/meter.hlsl");
        tiles=pm->getComputePSO("MeterTiles",{path,L"Histogram",L"cs_6_2",{}});
        reduce=pm->getComputePSO("MeterReduce",{path,L"Reduce",L"cs_6_2",{}});
    }
    bool historyValid(const RenderContext& c) const {
        return width==c.renderWidth && height==c.renderHeight &&
               frame+1==c.absoluteFrameCount && !cameraCut(c);
    }
    void schedule(renderGraph& graph,const RenderContext& ctx) {
        const auto& c=gLightingSettings.cine;
        auto now=Clock::now();
        float dt=std::clamp(std::chrono::duration<float>(now-last).count(),.001f,.1f);
        Settings settings{{c.lowPercentile,c.highPercentile,c.minEV,c.maxEV},
                           {c.brightenSpeed,c.darkenSpeed,dt,c.compensation},!historyValid(ctx),gCameraLight.mode==3};
        last=now;
        frame=ctx.absoluteFrameCount;
        width=ctx.renderWidth;
        height=ctx.renderHeight;
        for(bool final:{false,true}) {
            graph.addPass<Data>(final?"EyeAdaptation":"LuminanceHistogram",[&](rgBuilder& b,Data& d) {
                d.src=b.getTexture(final?"MeterTiles":"SceneColor");
                b.readCompute(d.src);
                if(final) {
                    d.old=b.createPersistentTexture(meterName(frame^1),eyeDesc());
                    b.readCompute(d.old);
                    d.dst=b.createPersistentTexture(meterName(frame),eyeDesc());
                } else {
                    auto desc=textureDesc::renderTarget(64,32*18,DXGI_FORMAT_R32_FLOAT);
                    desc.allowUAV=true;
                    d.dst=b.createTexture("MeterTiles",desc);
                }
                b.writeCompute(d.dst);
            },[this,ctx,final,settings](const Data& d,rgExecutionContext& r,d3d12CommandList& list) {
                list.setComputeRootSignature(signature);
                list.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());
                list.setPipelineState(final?reduce.Get():tiles.Get());
                UINT args[]={r.getSrvIndex(d.src),final?r.getSrvIndex(d.old):0,0,r.getUavIndex(d.dst)};
                list.getGraphicsCommandList()->SetComputeRoot32BitConstants(0,4,args,0);
                if(final) ctx.bindComputeVoxelWorldData(list,settings);
                list.dispatch(final?1:32,final?1:18,1);
            });
        }
    }
};
}
