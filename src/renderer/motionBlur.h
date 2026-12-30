#pragma once
#include "core/motionSettings.h"
#include "renderer/exposureMeter.h"
#include "material/contract.h"
#include <cstdlib>

namespace renderer {
// Resolve HDR before guides, transparency and selection enter the graph.
// The only history here is timing. Velocities and matrices come from the
// same unjittered frame pair that drives temporal reprojection.
class MotionBlur {
    using Clock=std::chrono::steady_clock;
    Clock::time_point previous{};
    uint64_t frame=UINT64_MAX;
    uint32_t width=0,height=0,scene=0,geometry=0;
    ID3D12RootSignature* signature=nullptr;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> resolve;
    struct Data { rgResourceHandle src, velocity, world, leaves, dst; };
    struct Params {
        DirectX::XMFLOAT4X4 skyToPrevious;
        DirectX::XMFLOAT4 forwardDepth;
        float exposureRatio, radius;
        uint32_t taps, leaves;
    };
    static_assert(sizeof(Params)==96);
public:
    void initialize(ID3D12RootSignature* rs, rhi::PipelineManager* pm) {
        signature=rs;
        resolve=pm->getComputePSO("MotionBlurHDR",
            {core::getAssetFullPath(L"shaders/motionBlur.hlsl"),L"CSMain",L"cs_6_2",{}});
    }

    static bool shutterCut(const RenderContext& c) {
        using namespace DirectX;
        if(!XMVector4Equal(c.projMatrix.r[0],c.prevProjMatrix.r[0]) ||
           !XMVector4Equal(c.projMatrix.r[1],c.prevProjMatrix.r[1])) return true;
        const auto a=XMMatrixInverse(nullptr,c.viewMatrix);
        const auto b=XMMatrixInverse(nullptr,c.prevViewMatrix);
        // A stricter threshold than auto-exposure, including camera roll.
        return XMVectorGetX(XMVector3LengthSq(a.r[3]-b.r[3]))>16.f ||
           XMVectorGetX(XMVector3Dot(a.r[2],b.r[2]))<.97815f ||
           XMVectorGetX(XMVector3Dot(a.r[0],b.r[0]))<.97815f;
    }

    float prepare(const RenderContext& c,bool eligible) {
        if(!eligible || !core::motion.enabled || !core::motion.angle) {
            frame=UINT64_MAX;
            return 0;
        }
        const auto now=Clock::now();
        static const bool fixedReplay=std::getenv("ISOLITH_FIXED_REPLAY")!=nullptr;
        float dt=fixedReplay ? 1.f/60 : std::chrono::duration<float>(now-previous).count();
        const bool continuous=frame!=UINT64_MAX && frame+1==c.absoluteFrameCount &&
            width==c.renderWidth && height==c.renderHeight &&
            scene==wave6::settings.scene && geometry==wave6::settings.geometry;
        previous=now;
        frame=c.absoluteFrameCount;
        width=c.renderWidth;
        height=c.renderHeight;
        scene=wave6::settings.scene;
        geometry=wave6::settings.geometry;
        if(!continuous || shutterCut(c)) return 0;
        return core::motion.exposureRatio(dt);
    }

    void schedule(renderGraph& graph,const RenderContext& ctx,bool foliage,float exposure) {
        using namespace DirectX;
        Params p{};
        auto inv=XMMatrixInverse(nullptr,ctx.viewMatrix);
        XMStoreFloat4(&p.forwardDepth,inv.r[2]);
        p.forwardDepth.w=-XMVectorGetX(XMVector3Dot(inv.r[2],inv.r[3]));
        auto prev=ctx.prevViewMatrix;
        inv.r[3]=XMVectorSet(0,0,0,1);
        prev.r[3]=XMVectorSet(0,0,0,1);
        XMStoreFloat4x4(&p.skyToPrevious,XMMatrixInverse(nullptr,ctx.projMatrix)*inv*prev*ctx.prevProjMatrix);
        p.exposureRatio=exposure;
        p.radius=float(core::motion.radius);
        p.taps=uint32_t(core::motion.samples);

        graph.addPass<Data>("MotionBlur_HDR",[&](rgBuilder& b,Data& d) {
            d.src=b.getTexture("MotionSource");
            d.velocity=b.getTexture("GBuffer_Velocity");
            d.world=b.getTexture("GBuffer_WorldPos");
            b.readCompute(d.src);
            b.readCompute(d.velocity);
            b.readCompute(d.world);
            if(foliage) {
                d.leaves=b.getTexture("Foliage_Albedo");
                b.readCompute(d.leaves);
            }
            auto desc=textureDesc::renderTarget(ctx.renderWidth,ctx.renderHeight,
                DXGI_FORMAT_R16G16B16A16_FLOAT,0,0,0,1);
            desc.allowUAV=true;
            d.dst=b.createTexture("SceneColor",desc);
            b.writeCompute(d.dst);
        },[this,ctx,p,foliage](const Data& d,rgExecutionContext& r,d3d12CommandList& list) {
            list.setComputeRootSignature(signature);
            list.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());
            list.setPipelineState(resolve.Get());
            UINT args[]={r.getSrvIndex(d.src),r.getSrvIndex(d.velocity),r.getSrvIndex(d.world),r.getUavIndex(d.dst)};
            list.getGraphicsCommandList()->SetComputeRoot32BitConstants(0,4,args,0);
            Params settings=p;
            settings.leaves=foliage ? r.getSrvIndex(d.leaves) : UINT32_MAX;
            ctx.bindComputeVoxelWorldData(list,settings);
            list.dispatch((ctx.renderWidth+7)/8,(ctx.renderHeight+7)/8,1);
        });
    }
};
}
