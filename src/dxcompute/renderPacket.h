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
        bool isDataReady() const { return commands && !ranges.empty(); }
    };
}
