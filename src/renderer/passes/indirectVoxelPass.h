#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "compute/svo/voxelRenderManager.h"
#include <wrl.h>

namespace renderer {

    class IndirectVoxelPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellPSO;
        // Задел на будущее для 2D-тайлов:
        // Microsoft::WRL::ComPtr<ID3D12PipelineState> tilePSO; 
        
        Microsoft::WRL::ComPtr<ID3D12CommandSignature> commandSignature;
        compute::render::VoxelRenderManager* voxelManager = nullptr;
        ID3D12RootSignature* rootSignature = nullptr;

    public:
        IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer);

        bool isEnabled() const override;

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;
    };

}