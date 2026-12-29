#pragma once
#include "core/debugVariable.h"
#include "renderer/terrainDiagnostics.h"
#include "core/lightingSettings.h"
#include "renderer/passes/iRenderPass.h"
#include <array>
#include <initializer_list>

extern core::DebugVariable g_taaEnabled;

namespace renderer {

// Independent single-mip targets let the graph order all UAV writes and SRV
// reads, including odd-sized pyramid tails, with its whole-resource barriers.
class CinematicEffects {
    using PSO = Microsoft::WRL::ComPtr<ID3D12PipelineState>;
    ID3D12RootSignature* signature = nullptr;
    PSO linearDepth, reduceDepth, horizon, bilateral, down, up;

    // b1, mirrored in cineAOData.hlsli. Only one 256-byte upload per dispatch.
    struct Constants {
        DirectX::XMFLOAT4X4 worldToView{};
        DirectX::XMFLOAT4 projection{};
        uint32_t src[6]{}, dst{}, level{};
        uint32_t width{}, height{}, fullWidth{}, fullHeight{};
        uint32_t scale{}, slices{}, steps{}, frame{};
        float radius{}, strength{}, falloff{}, stretch{};
    };
    static_assert(sizeof(Constants) == 160);

    struct Resources {
        rgResourceHandle src[6], dst;
        unsigned count = 0;
    };

    void dispatch(renderGraph& graph, const RenderContext& ctx, ID3D12PipelineState* pso,
                  Constants c, uint32_t divisor, DXGI_FORMAT format,
                  const std::string& output, std::initializer_list<std::string> inputs) const {
        c.fullWidth = ctx.renderWidth;
        c.fullHeight = ctx.renderHeight;
        c.width = (ctx.renderWidth + divisor - 1) / divisor;
        c.height = (ctx.renderHeight + divisor - 1) / divisor;
        auto desc = textureDesc::renderTarget(c.width, c.height, format);
        desc.allowUAV = true;
        graph.addPass<Resources>(output, [&](rgBuilder& builder, Resources& r) {
            for (const auto& name : inputs) {
                auto src = builder.getTexture(name);
                builder.readCompute(src);
                r.src[r.count++] = src;
            }
            r.dst = builder.createTexture(output, desc);
            builder.writeCompute(r.dst);
        }, [c, pso, rs=signature, device=ctx.device, buffers=ctx.dynamicBuffers, slot=ctx.frameIndex]
           (const Resources& r, rgExecutionContext& resources, d3d12CommandList& list) mutable {
            for (unsigned i=0; i<r.count; ++i) c.src[i] = resources.getSrvIndex(r.src[i]);
            c.dst = resources.getUavIndex(r.dst);
            auto cb = buffers->allocate(slot, 256, 256);
            memcpy(cb.cpuAddress, &c, sizeof(c));
            list.setComputeRootSignature(rs);
            list.bindComputeBindlessHeaps(device->getRegistry()->getHeap());
            list.setPipelineState(pso);
            list.setComputeRootConstantBufferView(UINT(rhi::GlobalRootSignatureSlot::SceneDataCBV), cb.gpuAddress);
            list.dispatch((c.width+7)/8, (c.height+7)/8, 1);
        });
    }

public:
    void initialize(ID3D12RootSignature* rs, rhi::PipelineManager* pm) {
        signature = rs;
        const auto aoFile = core::getAssetFullPath(L"shaders/cineAO.hlsl");
        const auto bloomFile = core::getAssetFullPath(L"shaders/cineBloom.hlsl");
        linearDepth = pm->getComputePSO("CineLinearDepth", {aoFile, L"LinearDepth", L"cs_6_2", {}});
        reduceDepth = pm->getComputePSO("CineReduceDepth", {aoFile, L"ReduceDepth", L"cs_6_2", {}});
        horizon = pm->getComputePSO("CineHorizon", {aoFile, L"Horizon", L"cs_6_2", {}});
        bilateral = pm->getComputePSO("CineBilateral", {aoFile, L"Bilateral", L"cs_6_2", {}});
        down = pm->getComputePSO("CineDown", {bloomFile, L"Down", L"cs_6_2", {}});
        up = pm->getComputePSO("CineUp", {bloomFile, L"Up", L"cs_6_2", {}});
    }

    bool ao(renderGraph& graph, const RenderContext& ctx) {
        if (!ctx.renderWidth || !ctx.renderHeight) return false;
        const auto& s = gLightingSettings.cine;
        Constants c{};
        bool taa = g_taaEnabled.asBool();
        const auto jitter = taa ? terrainJitter(ctx.absoluteFrameCount,ctx.renderWidth,ctx.renderHeight)
                                : DirectX::XMFLOAT2{0,0};
        DirectX::XMStoreFloat4x4(&c.worldToView,ctx.viewMatrix);
        c.projection = {DirectX::XMVectorGetX(ctx.projMatrix.r[0]),
                        DirectX::XMVectorGetY(ctx.projMatrix.r[1]), jitter.x, jitter.y};
        c.frame = taa && s.diagnostic == 0 ? uint32_t(ctx.absoluteFrameCount & 15u) : 0;
        c.scale = s.aoHalf ? 2 : 1;
        c.slices = std::clamp(s.aoSlices,1,6);
        c.steps = std::clamp(s.aoSteps,2,8);
        c.radius = (std::max)(s.aoRadius, .01f);
        c.strength = s.aoStrength;
        c.falloff = s.aoFalloff;
        constexpr auto z = DXGI_FORMAT_R32_FLOAT;
        dispatch(graph,ctx,linearDepth.Get(),c,1,z,"CineDepth0",{"GBuffer_WorldPos"});
        for (c.level=1; c.level<=3; ++c.level) {
            dispatch(graph,ctx,reduceDepth.Get(),c,1u<<c.level,z,
                     "CineDepth"+std::to_string(c.level),{"CineDepth"+std::to_string(c.level-1)});
        }
        dispatch(graph,ctx,horizon.Get(),c,c.scale,DXGI_FORMAT_R16_FLOAT,"CineHorizon",
                 {"CineDepth0","CineDepth1","CineDepth2","CineDepth3","GBuffer_Normal"});
        dispatch(graph,ctx,bilateral.Get(),c,1,DXGI_FORMAT_R16_FLOAT,"CineAO",
                 {"CineDepth0","CineHorizon","GBuffer_Normal"});
        return true;
    }

    bool bloom(renderGraph& graph, const RenderContext& ctx, const std::string& hdrName) {
        if (!ctx.renderWidth || !ctx.renderHeight) return false;
        const auto& s = gLightingSettings.cine;
        Constants c{};
        c.radius = std::clamp(s.bloomRadius,0.f,1.f);
        c.strength = s.thresholdFree ? 0.f : s.bloomThreshold;
        c.falloff = s.bloomKnee;
        c.stretch = std::clamp(s.anamorphic,.25f,4.f);
        // Keep highlights in linear radiance. Apply gain only once in the output pass.
        constexpr auto hdr = DXGI_FORMAT_R16G16B16A16_FLOAT;
        const unsigned base = gLightingSettings.bloomDivisor;
        const unsigned levels = std::clamp(s.bloomLevels,1,7);
        std::string last = hdrName;
        for (c.level=1; c.level<=levels; ++c.level) {
            auto out = "CineBloomDown"+std::to_string(c.level);
            dispatch(graph,ctx,down.Get(),c,base<<c.level,hdr,out,{last});
            last = out;
        }
        for (c.level=levels-1; c.level>0; --c.level) {
            auto out = "CineBloomUp"+std::to_string(c.level);
            dispatch(graph,ctx,up.Get(),c,base<<c.level,hdr,out,
                     {last,"CineBloomDown"+std::to_string(c.level)});
            last = out;
        }
        dispatch(graph,ctx,up.Get(),c,base,hdr,"CineBloom",{last});
        return true;
    }
};
} // namespace renderer
