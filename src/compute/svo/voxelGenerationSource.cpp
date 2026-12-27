#include "compute/svo/voxelGenerationSource.h"
#include "core/profiler.h"

#include "core/logger.h"

namespace compute::svo {

    bool VoxelGenerationSource::initialize(CudaManager* cuda, SvoManager* svo,
                                           RockModifierSystem* rocks,
                                           DensityCompositor* compositor) {
        if (!cuda || !svo) return false;

        m_cuda       = cuda;
        m_svo        = svo;
        m_rocks      = rocks;
        m_compositor = compositor;
        m_evaluating = false;
        m_stats      = VoxelGenerationStats{};

        LOG_INFO("[VoxelGenerationSource] Ready. Durable layers precede live CSG.");
        return true;
    }

    void VoxelGenerationSource::destroy() {
        m_compositor = nullptr;
        m_rocks      = nullptr;
        m_svo        = nullptr;
        m_cuda       = nullptr;
        m_evaluating = false;
    }

    bool VoxelGenerationSource::generate(PageKey key, uint32_t pageIndex, CUstream stream) {
        if (pageKeyLod(key) != 0) return false;
        return generate(pageKeyX(key), pageKeyY(key), pageKeyZ(key), pageIndex, stream);
    }

    bool VoxelGenerationSource::composeLive(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                           CUstream stream) {
        if (!m_rocks || !m_rocks->hasGenerativeWork()) return true;
        if (!m_rocks->placementCount() && !m_rocks->csgTree().mayAffect(
                csgChunkQueryBounds(m_svo->getWorldConfig(), cx, cy, cz))) return true;
        PROFILE_CPU("gen: csg");
        if (!m_rocks->regenerateChunk(cx, cy, cz, pageIndex, stream, false, true)) return false;
        ++m_stats.csgEvaluations;
        return true;
    }

    bool VoxelGenerationSource::generate(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                         CUstream stream, bool baseOnly) {
        if (!isReady() || pageIndex == UINT32_MAX) return false;

        const SvoWorldConfig config = m_svo->getWorldConfig();
        if (cx < 0 || cy < 0 || cz < 0 || cx >= (int32_t)config.gridX ||
            cy >= (int32_t)config.gridY || cz >= (int32_t)config.gridZ) {
            ++m_stats.outOfWorld;
            return false;
        }

        if (m_evaluating) {
            ++m_stats.reentrantRefusals;
            LOG_ERROR("[VoxelGenerationSource] refused a nested evaluation for chunk "
                      "({},{},{}); CsgEvaluator holds one scratch buffer and a second driver "
                      "costs an illegal address.", cx, cy, cz);
            return false;
        }
        m_evaluating = true;

        uint32_t blended = 0;
        if (m_compositor && m_compositor->isReady()) {
            ChunkRef ref{};
            ref.cx = cx;
            ref.cy = cy;
            ref.cz = cz;
            ref.macroIdx = static_cast<uint32_t>((size_t)cy * config.gridX * config.gridZ +
                                                 (size_t)cz * config.gridX + cx);

            PROFILE_CPU("gen: blendChunk");
            if (!m_compositor->blendChunk(ref, pageIndex, stream, blended)) {
                m_evaluating = false;
                return false;
            }
            if (blended > 0) {
                m_stats.layerBlends += blended;
                if (!m_rocks || !m_rocks->hasGenerativeWork()) ++m_stats.layerOnlyChunks;
            }
        }

        // The pager owns virtual rows and the final mip pass. Standalone
        // callers still receive a complete page from this method.
        if (!baseOnly && !composeLive(cx, cy, cz, pageIndex, stream)) {
            m_evaluating = false;
            return false;
        }
        if (!baseOnly && m_compositor && m_compositor->isReady()) {
            PROFILE_CPU("gen: mips");
            m_compositor->regenerateMipsFor(cx, cy, cz, pageIndex, stream);
        }

        m_evaluating = false;
        ++m_stats.generated;
        return true;
    }

}
