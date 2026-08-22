#include "compute/svo/csgEvaluator.h"

#include "compute/svo/terrainCanvas.h"
#include "core/logger.h"

#include <cstring>

namespace compute::svo {
bool CsgEvaluator::initialize(CudaManager* cuda, SvoManager* svo) {
    m_cuda = cuda;
    m_svo  = svo;
    return isReady();
}

void CsgEvaluator::destroy() {
    if (m_dChunkList) {
        CUDA_CHECK(cuMemFree(m_dChunkList));
        m_dChunkList = 0;
    }
    if (m_dPrograms) {
        CUDA_CHECK(cuMemFree(m_dPrograms));
        m_dPrograms = 0;
    }

    m_chunkCapacity   = 0;
    m_programCapacity = 0;

    m_programBlob.clear();
    m_programByHash.clear();
    m_groups.clear();

    m_cuda = nullptr;
    m_svo  = nullptr;
}

void CsgEvaluator::setTree(const entt::registry& registry, const CsgTreeContext& context) {
    m_tree.rebuild(registry, context);
}

bool CsgEvaluator::ensureChunkCapacity(uint32_t count) {
    if (count <= m_chunkCapacity && m_dChunkList) return true;

    uint32_t capacity = m_chunkCapacity ? m_chunkCapacity : 256u;
    while (capacity < count) capacity *= 2u;

    if (m_dChunkList) {
        CUDA_CHECK(cuMemFree(m_dChunkList));
        m_dChunkList = 0;
    }

    if (cuMemAlloc(&m_dChunkList, static_cast<size_t>(capacity) * sizeof(RockChunkParams)) != CUDA_SUCCESS) {
        LOG_ERROR("[CsgEvaluator] Could not allocate a {}-chunk dispatch list.", capacity);
        m_dChunkList    = 0;
        m_chunkCapacity = 0;
        return false;
    }

    m_chunkCapacity = capacity;
    return true;
}

bool CsgEvaluator::ensureProgramCapacity(uint32_t bytes) {
    if (bytes <= m_programCapacity && m_dPrograms) return true;

    uint32_t capacity = m_programCapacity ? m_programCapacity : static_cast<uint32_t>(sizeof(CsgProgram));
    while (capacity < bytes) capacity *= 2u;

    if (m_dPrograms) {
        CUDA_CHECK(cuMemFree(m_dPrograms));
        m_dPrograms = 0;
    }

    if (cuMemAlloc(&m_dPrograms, capacity) != CUDA_SUCCESS) {
        LOG_ERROR("[CsgEvaluator] Could not allocate a {}-byte program buffer.", capacity);
        m_dPrograms       = 0;
        m_programCapacity = 0;
        return false;
    }

    m_programCapacity = capacity;
    return true;
}

CsgEvaluator::DispatchStats CsgEvaluator::evaluateInto(
        const std::vector<RockChunkParams>& chunkParams,
        const std::vector<ChunkRef>& chunks,
        float bandMetres,
        CUstream stream,
        const CsgFillTarget& target) {
    DispatchStats stats;
    m_lastStats = stats;

    if (!isReady() || chunkParams.empty()) return stats;

    if (chunkParams.size() != chunks.size()) {
        LOG_ERROR("[CsgEvaluator] Chunk list mismatch ({} params, {} refs) - dispatch refused.",
                  chunkParams.size(), chunks.size());
        return stats;
    }

    const SvoWorldConfig config = m_svo->getWorldConfig();

    CUtexObject canvasHeight = 0;
    if (const TerrainCanvas* canvas = m_svo->getTerrainCanvas()) {
        if (canvas->isReady()) canvasHeight = canvas->heightTexture();
    }

    const float worldSpanX = config.worldMax.x - config.worldMin.x;
    const float worldSpanZ = config.worldMax.z - config.worldMin.z;

    const CUdeviceptr fillPool  = target.pool      ? target.pool      : m_svo->getVoxelPool(0);
    const uint32_t    fillDim   = target.pageDim   ? target.pageDim   : SVO_PAGE_DIM;
    const float       fillStep  = target.voxelStep > 0.0f ? target.voxelStep : config.getVoxelSizeX();
    const uint32_t    fillLod   = target.lod;

    if (!fillPool) {
        LOG_ERROR("[CsgEvaluator] No pool to evaluate into (lod {}) - dispatch refused.", fillLod);
        return stats;
    }

    const uint32_t blockDim = fillDim;

    m_programBlob.clear();
    m_programByHash.clear();
    m_groups.clear();

    stats.chunks = static_cast<uint32_t>(chunkParams.size());

    for (size_t i = 0; i < chunkParams.size(); ++i) {
        const ChunkRef& ref = chunks[i];

        const WorldBounds query = (fillLod == 0)
            ? csgChunkQueryBounds(config, ref.cx, ref.cy, ref.cz)
            : csgCoarseQueryBounds(config, ref.cx, ref.cy, ref.cz, fillLod);

        const CsgProgramBuild build = compileCsgProgram(m_tree, query, target.onlyLayerUuid);

        if (build.overflowed) ++stats.overflowed;
        if (build.isEmpty)    ++stats.emptyChunks;

        if (build.isBaseOnly) {
            ++stats.skipped;
            continue;
        }

        const uint32_t hash  = build.program.header.hash;
        const uint32_t bytes = build.program.header.programBytes;

        uint32_t offset = 0;
        const auto existing = m_programByHash.find(hash);

        if (existing != m_programByHash.end()) {
            offset = existing->second;
        } else {
            offset = static_cast<uint32_t>(m_programBlob.size());
            m_programBlob.resize(offset + bytes);
            std::memcpy(m_programBlob.data() + offset, &build.program, bytes);

            m_programByHash.emplace(hash, offset);
            ++stats.programs;
        }

        m_groups[offset].push_back(chunkParams[i]);
    }

    if (m_groups.empty()) {
        m_lastStats = stats;
        return stats;
    }

    stats.programBytes = static_cast<uint32_t>(m_programBlob.size());

    if (!ensureProgramCapacity(stats.programBytes)) return stats;

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dPrograms, m_programBlob.data(), m_programBlob.size(), stream));

    uint32_t largestGroup = 0;
    for (const auto& [offset, group] : m_groups) {
        largestGroup = std::max(largestGroup, static_cast<uint32_t>(group.size()));
    }
    if (!ensureChunkCapacity(largestGroup)) return stats;

    for (const auto& [offset, group] : m_groups) {
        const uint32_t count = static_cast<uint32_t>(group.size());
        if (count == 0) continue;

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, group.data(),
                                     static_cast<size_t>(count) * sizeof(RockChunkParams), stream));

        const auto* header = reinterpret_cast<const CsgProgramHeader*>(m_programBlob.data() + offset);
        const uint32_t sharedBytes = header->programBytes;

        const CUdeviceptr programPtr = m_dPrograms + offset;

        m_cuda->launchKernel("shaders/csg_eval.ptx|csg_eval_chunk_kernel",
            count, 1, 1,
            blockDim, blockDim, 1,
            stream,
            compute::DynamicSharedMem(sharedBytes),
            m_dChunkList, count,
            programPtr,
            fillPool, fillDim,
            config.worldMin.x, config.worldMin.y, config.worldMin.z,
            fillStep,
            bandMetres,
            canvasHeight, worldSpanX, worldSpanZ
        );

        ++stats.launches;
    }

    m_lastStats = stats;
    return stats;
}

}
