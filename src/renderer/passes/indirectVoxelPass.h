#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/renderPacket.h"
#else
#include "compute/svo/voxelRenderManager.h"
#endif
#include <wrl.h>

namespace renderer {
    class TerrainLighting;
    class IndirectVoxelPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshPSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> tilePSO;

        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> tileWireframePSO;

        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshSolidPSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshSolidWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshCoarseFadePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshCoarseFadeWireframePSO;

        Microsoft::WRL::ComPtr<ID3D12CommandSignature> cmdSigDrawInstanced;

        Microsoft::WRL::ComPtr<ID3D12CommandSignature> cmdSigDrawIndexedInstanced;
        compute::render::VoxelRenderManager* voxelManager = nullptr;
        ID3D12RootSignature* rootSignature = nullptr;
#ifdef VOXEL_DX12_ONLY
        std::shared_ptr<class PageCull> cull;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> clippedMeshPSO, clippedWirePSO, sectionCapPSO;
#endif

    public:
        std::shared_ptr<TerrainLighting> lighting;
        IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer);

        bool isEnabled(const RenderContext& ctx) const override;

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;
    };

}
