#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "compute/svo/voxelRenderManager.h"
#include <wrl.h>

namespace renderer {

    class IndirectVoxelPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellPSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshPSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> tilePSO;

        // FillMode WIREFRAME variants of the three above, for the viewport's
        // Wireframe view mode. All three are needed: the voxel world reaches the
        // G-buffer by three different routes (heightmap tiles, instanced shell
        // cubes, Marching Cubes surface) and leaving any of them solid would
        // show a wireframe world with an opaque hole in it.
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> shellMeshWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> tileWireframePSO;


        Microsoft::WRL::ComPtr<ID3D12CommandSignature> cmdSigDrawInstanced;

        /// { root constant -> PushConstants::chunkId, DrawInstanced }. One
        /// command per cached chunk; see the cached Cubes branch in addToGraph.
        Microsoft::WRL::ComPtr<ID3D12CommandSignature> cmdSigShellChunk;
        Microsoft::WRL::ComPtr<ID3D12CommandSignature> cmdSigDrawIndexedInstanced;
        compute::render::VoxelRenderManager* voxelManager = nullptr;
        ID3D12RootSignature* rootSignature = nullptr;

    public:
        IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer);

        bool isEnabled(const RenderContext& ctx) const override;

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;
    };

}