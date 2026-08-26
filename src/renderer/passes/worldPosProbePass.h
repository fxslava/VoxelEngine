#pragma once

#include "renderer/passes/iRenderPass.h"
#include "rhi/resources/gpuResource.h"
#include "core/renderContracts.h"
#include "compute/svo/voxelRenderManager.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace renderer {
    // ONE TEXEL OF GBuffer_WorldPos, COPIED BACK ON DEMAND.
    //
    // This is the whole of O(1) cursor placement on the GPU side. The geometry pass already
    // wrote the exact world point behind every pixel; this pass copies the one the editor
    // asked about into a readback buffer, and the CPU turns it into a chunk coordinate with
    // three divides. Nothing is marched, nothing is intersected, and the answer does not
    // depend on which cascades happen to be resident -- an unmeshed hole reports sky, which
    // is the truthful answer rather than a guess from a coarser box.
    //
    // WHY THIS IS NOT THE PageID PASS. That one is 8x8-downsampled, Halton-jittered and
    // gated on wantsPageVisibility(): it answers "which chunk asked for this tile", to
    // within a tile, when page feedback is switched on. The cursor needs the exact texel,
    // in metres, whenever someone clicks. They are different questions and share only the
    // resource they read.
    class WorldPosProbePass : public iRenderPass {
    public:
        explicit WorldPosProbePass(compute::render::VoxelRenderManager* voxelRenderer);

        bool isEnabled(const RenderContext& ctx) const override;

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS,
                        rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;

    private:
        // A texture-to-buffer copy pads each row to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, so
        // a single R32G32B32A32_FLOAT texel occupies a 256-byte footprint however few bytes
        // it actually carries. Allocating the aligned size is not waste, it is the contract.
        static constexpr size_t kProbeBytes = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;

        bool ensureReadback(graphicsDevice* device, uint32_t frameCount);

        void drainReadback(uint32_t index);

        std::vector<std::unique_ptr<rhi::gpuBuffer>> readbackRing;

        // Per slot, the question the copy in it was asked -- an answer is worthless without
        // it, because by the time a slot drains the editor may have clicked twice more.
        std::vector<bool>     ringPrimed;
        std::vector<uint64_t> ringId;
        std::vector<uint32_t> ringPixelX;
        std::vector<uint32_t> ringPixelY;

        compute::render::VoxelRenderManager* voxelManager = nullptr;

        graphicsDevice* gfxDevice = nullptr;

        uint64_t servedId = 0;
    };
}
