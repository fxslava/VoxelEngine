#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "scene/components.h"
#include "core/lightingSettings.h"
#include "material/terrainMaterialView.h"
#include "core/virtualResidency.h"

namespace renderer {
    class ComputeTessellationPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> computeTessPSO;
        ID3D12RootSignature* globalRootSignature = nullptr;
    public:
        ComputeTessellationPass() : iRenderPass("ComputeTessellation") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { computeTessPSO.Reset(); }
    };

#ifdef VOXEL_DX12_ONLY
    // Exactly one vegetation submission per frame. Lighting owns HDR, Output
    // owns overlays and the lightweight comparison path. Both share residency.
    struct VegetationPipeline {
        std::shared_ptr<class GrassPass> grass;
        std::shared_ptr<class VoxelMaskPass> masks,colormap;
        bool hdr(const RenderContext&) const;
        bool add(renderGraph&,const RenderContext&,TerrainMaterialView,bool);
    };
#endif
    class MaterialPass;
    class LightingPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso, terrainCoveragePSO, cachedCoveragePSO, vistaPSO, vistaFieldsPSO;
        ID3D12RootSignature* globalRootSignature = nullptr;
        rhi::bindlessRegistry* registry = nullptr;
        std::vector<rhi::bindlessIndex> pointLightsByFrame;
        std::shared_ptr<class AstronomicalSky> astronomy;
        std::shared_ptr<MaterialPass> terrain,geologyStream;
        std::shared_ptr<class CinematicEffects> effects;
        std::shared_ptr<class ExposureMeter> meter;
        std::shared_ptr<class SolarMeter> solar;
        std::shared_ptr<class MotionBlur> motionBlur;
    public:
        std::shared_ptr<class TerrainLighting> lighting;
        const core::virtualPages::Vista* materialVista=nullptr;
#ifdef VOXEL_DX12_ONLY
        std::shared_ptr<VegetationPipeline> vegetation;
        std::shared_ptr<TerrainMaterialView> terrainView=std::make_shared<TerrainMaterialView>();
#endif
        LightingPass() : iRenderPass("LightingPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {
            for(auto srv:pointLightsByFrame) registry->free(srv);
            pointLightsByFrame.clear();
            astronomy.reset();
            pso.Reset();
            terrainCoveragePSO.Reset();
            cachedCoveragePSO.Reset();
            vistaPSO.Reset();
            vistaFieldsPSO.Reset();
            terrain.reset();
            geologyStream.reset();
            effects.reset();
            meter.reset();
            solar.reset();
            motionBlur.reset();
#ifdef VOXEL_DX12_ONLY
            vegetation.reset();
#endif
        }

        bool isEnabled(const RenderContext& ctx) const override;
    };

    class TransparentPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;

    public:
        TransparentPass() : iRenderPass("TransparentPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); }

        bool isEnabled(const RenderContext& ctx) const override;
    };

    class TAAPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
    public:
        uint64_t lastFrame = UINT64_MAX;
        uint32_t width = 0, height = 0, lastSlot = 0, scene = 0, geometry = 0;
        LightingSettings previous{};
        CameraLightSettings previousLamp{};
        bool previousShutter=false;
        TAAPass() : iRenderPass("TAAPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {}

        bool isEnabled(const RenderContext& ctx) const override;
    };

    enum class OutputTarget {
        SwapChain,
        Offscreen
    };

    class OutputPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
        OutputTarget outputTarget = OutputTarget::SwapChain;
#ifdef VOXEL_DX12_ONLY
        std::shared_ptr<class FieldPass> fields;

#endif
    public:
#ifdef VOXEL_DX12_ONLY
        std::shared_ptr<VegetationPipeline> vegetation;
        std::shared_ptr<TerrainMaterialView> terrainView;
#endif
        explicit OutputPass(OutputTarget target = OutputTarget::SwapChain)
            : iRenderPass("OutputPass"), outputTarget(target) {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {
#ifdef VOXEL_DX12_ONLY
            fields.reset();
            vegetation.reset();
#endif
            pso.Reset();
        }
    };
}
