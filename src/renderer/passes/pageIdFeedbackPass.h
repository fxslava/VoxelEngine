#pragma once

#include "renderer/passes/iRenderPass.h"
#include "renderer/passes/rasterLodTrace.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuResource.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/renderPacket.h"
#else
#include "compute/svo/voxelRenderManager.h"
#endif

#include <cstdint>
#include <memory>
#include <vector>
#include <wrl.h>

namespace renderer {
    class PageIdFeedbackPass : public iRenderPass {
    public:
        explicit PageIdFeedbackPass(compute::render::VoxelRenderManager* voxelRenderer);

        bool isEnabled(const RenderContext& ctx) const override;

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS,
                        rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;

        static constexpr uint32_t kTileSize = 8;

    private:
        static float halton(uint32_t index, uint32_t base);

        bool ensureReadback(graphicsDevice* device, uint32_t frameCount);

        void drainReadback(uint32_t index);

        // Preserve the spatial tile grid for picking. When tracing, the suffix
        // stores the packed raster plane separately from the feedback prefix.
        bool ensureTileReadback(graphicsDevice* device, uint32_t frameCount, uint32_t tiles);

        void drainTileReadback(uint32_t index, bool current);

        RasterLodTrace rasterTrace;
        std::vector<RasterLodTrace::Source> rasterSources;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> rasterPso;

        std::vector<std::unique_ptr<rhi::gpuBuffer>> tileRing;
        std::vector<bool>     tilePrimed;
        std::vector<uint32_t> tileRingX;
        std::vector<uint32_t> tileRingY;
        std::vector<uint32_t> tileRingW;
        std::vector<uint32_t> tileRingH;
        uint32_t tileCapacity = 0;

        std::vector<uint32_t> scratchTiles;

        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;

        Microsoft::WRL::ComPtr<ID3D12PipelineState> dedupClearPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> dedupPso;
        ID3D12RootSignature* rootSignature = nullptr;
        graphicsDevice* gfxDevice = nullptr;

        compute::render::VoxelRenderManager* voxelManager = nullptr;

        std::vector<std::unique_ptr<rhi::gpuBuffer>> readbackRing;

        uint32_t readbackCapacity = 0;
        uint32_t viewportPixels = 0;

        std::vector<bool> ringPrimed;
        std::vector<uint64_t> epochs;
        std::vector<uint64_t> producingFrames;

        std::vector<uint32_t> scratchIds;

        uint64_t lastDrainMicros = 0;
        uint64_t peakDrainMicros = 0;
        uint64_t drainCount      = 0;

    public:
        uint64_t readbackDrainMicros() const { return lastDrainMicros; }
        uint64_t readbackDrainMicrosPeak() const { return peakDrainMicros; }

    private:
        bool warnedOverflow = false;
    };

}
