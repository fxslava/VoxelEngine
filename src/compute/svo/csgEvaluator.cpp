#include "compute/svo/csgEvaluator.h"

#include "compute/svo/terrainCanvas.h"   // the base substrate a program samples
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

    // Grown in doublings from a floor rather than to the exact request: an edit
    // footprint changes size on almost every frame of a gizmo drag, and
    // reallocating a device buffer per frame is a synchronising operation in the
    // middle of the interactive path.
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

// ============================================================================
// COMPILE, DEDUPE, DISPATCH
// ============================================================================
CsgEvaluator::DispatchStats CsgEvaluator::evaluateInto(
        const std::vector<RockChunkParams>& chunkParams,
        const std::vector<ChunkRef>& chunks,
        float bandMetres,
        CUstream stream,
        const CsgFillTarget& target) {

    DispatchStats stats;
    m_lastStats = stats;

    if (!isReady() || chunkParams.empty()) return stats;

    // The two lists are parallel by construction -- materialiseChunks() builds
    // one from the other -- and a mismatch would compile chunk i's program and
    // run it over chunk j's page, which is a shape appearing in the wrong place
    // rather than any kind of crash.
    if (chunkParams.size() != chunks.size()) {
        LOG_ERROR("[CsgEvaluator] Chunk list mismatch ({} params, {} refs) - dispatch refused.",
                  chunkParams.size(), chunks.size());
        return stats;
    }

    const SvoWorldConfig config = m_svo->getWorldConfig();

    // ------------------------------------------------------------------------
    // THE BASE SUBSTRATE, BOUND FOR THE WHOLE DISPATCH.
    //
    // Resolved once rather than per group: it is a property of the world, not of
    // a program, and a program that does not sample it simply never reads the
    // handle. Zero when the world has no canvas, which csgEvalCanvas() treats as
    // AIR -- a scene that never asked for terrain must not have everything below
    // the surface turn to rock because a handle was missing.
    //
    // The SPANS, not the maxima, because that is what the kernel divides by; and
    // they must be the world's full extent, since the canvas texture is stretched
    // across exactly that. Passing a chunk-local span would tile the terrain.
    // ------------------------------------------------------------------------
    CUtexObject canvasHeight = 0;
    if (const TerrainCanvas* canvas = m_svo->getTerrainCanvas()) {
        if (canvas->isReady()) canvasHeight = canvas->heightTexture();
    }

    const float worldSpanX = config.worldMax.x - config.worldMin.x;
    const float worldSpanZ = config.worldMax.z - config.worldMin.z;

    // ── THE FILL TARGET, RESOLVED ONCE ──────────────────────────────────────
    //
    // Defaulted fields mean the fine cascade, so a caller that passes nothing
    // gets precisely the launch this function issued before the coarse path
    // existed. Resolved here rather than per group because none of it varies
    // with the program.
    const CUdeviceptr fillPool  = target.pool      ? target.pool      : m_svo->getVoxelPool(0);
    const uint32_t    fillDim   = target.pageDim   ? target.pageDim   : SVO_PAGE_DIM;
    const float       fillStep  = target.voxelStep > 0.0f ? target.voxelStep : config.getVoxelSizeX();
    const uint32_t    fillLod   = target.lod;

    if (!fillPool) {
        LOG_ERROR("[CsgEvaluator] No pool to evaluate into (lod {}) - dispatch refused.", fillLod);
        return stats;
    }

    // The launch's block is one thread per (x, z) column of the page, and
    // csg_eval_chunk_kernel returns early for lx/lz >= lodDim rather than
    // striding -- so the block must BE the page's cross-section. It is the same
    // 32x32 at every cascade under uniform pages, which is the whole point, but
    // it is derived rather than restated so a future non-32 page cannot silently
    // evaluate a fraction of itself.
    const uint32_t blockDim = fillDim;

    m_programBlob.clear();
    m_programByHash.clear();
    m_groups.clear();

    stats.chunks = static_cast<uint32_t>(chunkParams.size());

    // --- 1. compile, dedupe, group ------------------------------------------
    for (size_t i = 0; i < chunkParams.size(); ++i) {
        const ChunkRef& ref = chunks[i];

        // At a coarse cascade the ref carries GROUP coordinates and the box is
        // the group's, dilated by the cascade's own voxel. See CsgFillTarget::lod
        // for why both halves must read the same numbers.
        const WorldBounds query = (fillLod == 0)
            ? csgChunkQueryBounds(config, ref.cx, ref.cy, ref.cz)
            : csgCoarseQueryBounds(config, ref.cx, ref.cy, ref.cz, fillLod);

        const CsgProgramBuild build = compileCsgProgram(m_tree, query, target.onlyLayerUuid);

        if (build.overflowed) ++stats.overflowed;
        if (build.isEmpty)    ++stats.emptyChunks;

        // THE BIG WIN, and it is a whole launch rather than a branch: a chunk
        // whose program folded to nothing but the base field already holds
        // exactly what the program would have written.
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

    // --- 2. upload every distinct program, once ------------------------------
    stats.programBytes = static_cast<uint32_t>(m_programBlob.size());

    if (!ensureProgramCapacity(stats.programBytes)) return stats;

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dPrograms, m_programBlob.data(), m_programBlob.size(), stream));

    // --- 3. one launch per group ---------------------------------------------
    uint32_t largestGroup = 0;
    for (const auto& [offset, group] : m_groups) {
        largestGroup = std::max(largestGroup, static_cast<uint32_t>(group.size()));
    }
    if (!ensureChunkCapacity(largestGroup)) return stats;

    // Through the KernelID overload rather than a resolved CUfunction:
    // CudaManager keeps resolveKernel() private and caches the lookup behind the
    // id's hash, so naming the kernel per group costs a hash compare rather than
    // a module query. A kernel that cannot be resolved logs there and the launch
    // is skipped, which is why there is no null check here to write.
    for (const auto& [offset, group] : m_groups) {
        const uint32_t count = static_cast<uint32_t>(group.size());
        if (count == 0) continue;

        // Safe to reuse the one buffer across groups: every copy and every
        // launch is on `stream`, and a stream serialises -- so this copy is
        // ordered after the previous group's kernel has finished reading it.
        CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, group.data(),
                                     static_cast<size_t>(count) * sizeof(RockChunkParams), stream));

        // The program's own size, not the struct's. A one-leaf program is about
        // a kilobyte where the struct is 5.6 KB, and shared memory is what
        // bounds occupancy -- asking for the maximum every time would cost
        // blocks per SM for bytes nothing reads.
        const auto* header = reinterpret_cast<const CsgProgramHeader*>(m_programBlob.data() + offset);
        const uint32_t sharedBytes = header->programBytes;

        const CUdeviceptr programPtr = m_dPrograms + offset;

        // THE THREE SUBSTITUTIONS, AND THEY ARE THE WHOLE COARSE FILL: a
        // different pool, a page dim of 32, and a voxel size scaled by the
        // cascade's span. The chunk list's c{x,y,z} carry the GROUP index at a
        // coarse cascade, which is what makes
        //     wx = worldMin + (group * 32 + lx) * (base * span)
        // start at the group's anchor and step at the cascade's step.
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

} // namespace compute::svo
