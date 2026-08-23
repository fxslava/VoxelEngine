#include "compute/svo/chunkInvalidation.h"

namespace compute::svo {

    void ChunkInvalidator::invalidate(int32_t cx, int32_t cy, int32_t cz) {
        uint32_t macroIdx = UINT32_MAX;

        if (m_pager) {
            const DensityInvalidation dropped = m_pager->invalidateChunk(cx, cy, cz);
            if (!dropped.inWorld) return;

            macroIdx = dropped.macroIdx;
            if (dropped.droppedPage)   ++m_stats.densityDropped;
            if (dropped.erasedSector)  ++m_stats.sectorsErased;
        }

        if (macroIdx != UINT32_MAX) {
            if (m_resolution) {
                m_released.clear();
                m_resolution->evict(macroIdx, m_released);
                if (!m_released.empty()) ++m_stats.recordsCleared;
            }

            if (m_cache) m_stats.meshBlocksKilled += m_cache->invalidateChunk(macroIdx);
        }

        if (m_requeue) m_requeue(cx, cy, cz);

        ++m_stats.chunks;
    }

    void ChunkInvalidator::invalidate(const std::vector<ChunkRef>& chunks) {
        for (const ChunkRef& ref : chunks) invalidate(ref.cx, ref.cy, ref.cz);
        ++m_stats.sweeps;
    }

}
