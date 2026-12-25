#include "compute/svo/chunkInvalidation.h"

namespace compute::svo {

    void ChunkInvalidator::invalidate(int32_t cx, int32_t cy, int32_t cz) {
        // Invalidation carries only staleness. No slot release, run removal,
        // table write, sector erase or visibility feedback originates here.
        if (m_pager && !m_pager->invalidateChunk(cx, cy, cz).inWorld) return;

        if (m_requeue) m_requeue(cx, cy, cz);

        ++m_stats.chunks;
    }

    void ChunkInvalidator::invalidate(const std::vector<ChunkRef>& chunks) {
        for (const ChunkRef& ref : chunks) invalidate(ref.cx, ref.cy, ref.cz);
        ++m_stats.sweeps;
    }

}
