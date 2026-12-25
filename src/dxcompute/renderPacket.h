#pragma once
#include "compute/svo/svoWorldConfig.h"
#include "rhi/resources/gpuResource.h"
#include <vector>

namespace compute::render {
    // The DX12 build publishes an immutable draw packet to the hybrid pipeline.
    class VoxelRenderManager {
    public:
        struct Range { unsigned lod, first, count; };
        svo::SvoWorldConfig world{};
        rhi::gpuBuffer* commands = nullptr;
        D3D12_VERTEX_BUFFER_VIEW view{};
        std::vector<Range> ranges;
        unsigned albedo = 0, normal = 0;
        // Match the CUDA display controls. Hiding a cascade must leave the
        // vista, admission and meshing untouched while inspecting its seams.
        void setDrawLodMask(unsigned mask) { mask_ = mask; }
        unsigned drawLodMask() const { return mask_; }
        bool drawsLod(unsigned lod) const {
            return lod < svo::SVO_MAX_LODS && (mask_ & (1u << lod)) != 0;
        }
        void setMeshDebugMode(unsigned mode) { debugMode_ = mode; }
        unsigned meshDebugMode() const { return debugMode_; }
        bool isDataReady() const { return commands && !ranges.empty(); }
    private:
        unsigned mask_ = (1u << svo::SVO_MAX_LODS) - 1u;
        unsigned debugMode_ = 0;
    };
}
