#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelLayer.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    struct DensityCompositorStats {
        uint64_t chunksComposited = 0;
        uint64_t csgEvaluations   = 0;
        uint64_t layerBlends      = 0;
        uint64_t layerMisses      = 0;
        uint64_t layerRefusals    = 0;

        uint64_t layerOnlyChunks  = 0;
    };

    class DensityCompositor {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* rocks,
                        VoxelLayerRegistry* layers);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        bool regenerate(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex, CUstream stream);

        void compositeLayers(const std::vector<ChunkRef>& chunks,
                             const std::vector<RockChunkParams>& params,
                             CUstream stream);

        void tick();

        bool anyLayerCovers(int32_t cx, int32_t cy, int32_t cz) const;

        const DensityCompositorStats& stats() const { return m_stats; }
        void resetStats() { m_stats = DensityCompositorStats{}; }

    private:
        bool blendLayer(VoxelLayer& layer, uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        void regenerateMips(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex, CUstream stream);

        RockChunkParams m_mipParams{};

        CudaManager*        m_cuda  = nullptr;
        SvoManager*         m_svo   = nullptr;
        RockModifierSystem* m_rocks = nullptr;
        VoxelLayerRegistry* m_layers = nullptr;

        DensityCompositorStats m_stats;

        CUdeviceptr m_dMipChunk = 0;

        std::vector<std::pair<VoxelLayer*, uint32_t>> m_pinned;
    };

}
