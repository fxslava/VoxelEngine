#pragma once

#include "compute/svo/densityPager.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/pingPongMeshCache.h"
#include "compute/svo/rockModifier.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    struct ChunkInvalidationStats {
        uint64_t chunks = 0;

        uint64_t densityDropped = 0;
        uint64_t sectorsErased  = 0;
        uint64_t meshBlocksKilled = 0;
        uint64_t recordsCleared   = 0;

        uint64_t sweeps = 0;
    };

    class ChunkInvalidator {
    public:
        using RequeueFn = std::function<void(int32_t cx, int32_t cy, int32_t cz)>;

        void attachDensity(DensityPager* pager) { m_pager = pager; }

        void attachGeometry(render::PingPongMeshCache* cache, render::MeshResolution* resolution) {
            m_cache      = cache;
            m_resolution = resolution;
        }

        void setRequeue(RequeueFn requeue) { m_requeue = std::move(requeue); }

        void invalidate(int32_t cx, int32_t cy, int32_t cz);

        void invalidate(const std::vector<ChunkRef>& chunks);

        const ChunkInvalidationStats& stats() const { return m_stats; }
        void resetStats() { m_stats = ChunkInvalidationStats{}; }

    private:
        DensityPager*              m_pager      = nullptr;
        render::PingPongMeshCache* m_cache      = nullptr;
        render::MeshResolution*    m_resolution = nullptr;

        RequeueFn m_requeue;

        std::vector<render::ReleasedRun> m_released;

        ChunkInvalidationStats m_stats;
    };

}
