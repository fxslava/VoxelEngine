#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoManager.h"

#include <cstdint>

namespace compute::svo {
    struct VoxelGenerationStats {
        uint64_t generated      = 0;
        uint64_t csgEvaluations = 0;
        uint64_t layerBlends    = 0;
        uint64_t layerOnlyChunks = 0;

        uint64_t outOfWorld = 0;

        uint64_t reentrantRefusals = 0;
    };

    class VoxelGenerationSource {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* rocks,
                        DensityCompositor* compositor);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        bool generate(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex, CUstream stream,
                      bool baseOnly = false);
        bool composeLive(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex, CUstream stream);

        bool generate(PageKey key, uint32_t pageIndex, CUstream stream);

        bool evaluating() const { return m_evaluating; }

        const VoxelGenerationStats& stats() const { return m_stats; }
        void resetStats() { m_stats = VoxelGenerationStats{}; }

    private:
        CudaManager*        m_cuda       = nullptr;
        SvoManager*         m_svo        = nullptr;
        RockModifierSystem* m_rocks      = nullptr;
        DensityCompositor*  m_compositor = nullptr;

        bool m_evaluating = false;

        VoxelGenerationStats m_stats;
    };

}
