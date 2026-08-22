#include "compute/svo/pingPongMeshCache.h"

#include "compute/cudaHelper.h"
#include "core/logger.h"

#include <algorithm>

namespace compute::render {

namespace {
    constexpr size_t kMiB = 1024ull * 1024ull;

    size_t vertexBytes(uint32_t vertices) {
        return static_cast<size_t>(vertices) * PingPongMeshCache::kVertexStride;
    }
}

bool PingPongMeshCache::initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager,
                                   const PingPongMeshCacheConfig& config) {
    destroy();

    if (!cuda || !rtManager) return false;
    if (config.bufferMB == 0 || config.maxMeshes == 0) return false;

    m_cuda      = cuda;
    m_rtManager = rtManager;   // held so destroy() can hand the buffers back
    m_config    = config;

    const uint32_t capacity = config.bufferVertices != 0
                            ? config.bufferVertices
                            : static_cast<uint32_t>((config.bufferMB * kMiB) / kVertexStride);
    if (capacity == 0) { destroy(); return false; }

    if (!createBuffer(0, kBufferAName, capacity) || !createBuffer(1, kBufferBName, capacity)) {
        destroy();
        return false;
    }
    m_capacityVertices = capacity;

    m_scratchCapacity = static_cast<uint32_t>((config.scratchMB * kMiB) / kVertexStride);
    if (m_scratchCapacity > 0) {
        if (CUresult res = cuMemAlloc(&m_dScratch, vertexBytes(m_scratchCapacity)); res != CUDA_SUCCESS) {
            const char* name = nullptr;
            cuGetErrorName(res, &name);
            LOG_ERROR("[PingPongMeshCache] scratch of {} MiB failed: {}",
                      config.scratchMB, name ? name : "unknown");
            destroy();
            return false;
        }
    }

    const renderer::bufferDesc tableDesc =
        renderer::bufferDesc::structured(config.maxMeshes, sizeof(MeshSlice), true, true);
    m_dxTable = rtManager->getPersistentBuffer(tableDesc, kTableName);
    if (!m_dxTable) {
        LOG_ERROR("[PingPongMeshCache] could not create the {}-entry indirection table", config.maxMeshes);
        destroy();
        return false;
    }

    m_dTable = m_cuda->importDx12Buffer(m_dxTable->getSharedHandle(),
                                        static_cast<size_t>(config.maxMeshes) * sizeof(MeshSlice),
                                        &m_tableExtMem);
    if (!m_dTable) {
        LOG_ERROR("[PingPongMeshCache] CUDA could not import the indirection table");
        destroy();
        return false;
    }

    // Zeroed once, synchronously, at bring-up: every slot must read as "draw
    // nothing" before the first frame binds the table. Nothing is in flight here.
    CUDA_CHECK(cuMemsetD8(m_dTable, 0, static_cast<size_t>(config.maxMeshes) * sizeof(MeshSlice)));

    m_table.assign(config.maxMeshes, MeshSlice{});
    m_blocks.reserve(config.maxMeshes);
    m_pending.reserve(1024);

    // Past the window, so the first compaction is not deferred by a swap that
    // never happened.
    m_framesSinceSwap = config.minFramesBetweenSwaps;

    m_stats = PingPongMeshCacheStats{};
    m_stats.capacityVertices = m_capacityVertices;

    LOG_INFO("[PingPongMeshCache] 2 x {} MiB ({} vertices each) + {} MiB scratch, {} table entries",
             config.bufferMB, m_capacityVertices, config.scratchMB, config.maxMeshes);
    return true;
}

bool PingPongMeshCache::createBuffer(uint32_t which, const char* name, uint32_t vertices) {
    const renderer::bufferDesc desc =
        renderer::bufferDesc::structured(vertices, kVertexStride, true, true);

    m_dxBuffer[which] = m_rtManager->getPersistentBuffer(desc, name);
    if (!m_dxBuffer[which]) {
        LOG_ERROR("[PingPongMeshCache] could not create {} ({:.1f} MiB)",
                  name, static_cast<double>(vertexBytes(vertices)) / (1024.0 * 1024.0));
        return false;
    }

    m_dBuffer[which] = m_cuda->importDx12Buffer(m_dxBuffer[which]->getSharedHandle(),
                                                vertexBytes(vertices), &m_extMem[which]);
    if (!m_dBuffer[which]) {
        LOG_ERROR("[PingPongMeshCache] CUDA could not import {}", name);
        return false;
    }
    return true;
}

void PingPongMeshCache::destroy() {
    // THE CUDA IMPORT FIRST, THEN THE BUFFER. The reverse order hands the
    // resource back to a pool that may destroy it while a CUexternalMemory still
    // maps it.
    for (uint32_t i = 0; i < 2; ++i) {
        if (m_extMem[i]) { cuDestroyExternalMemory(m_extMem[i]); m_extMem[i] = nullptr; }
        if (m_dxBuffer[i] && m_rtManager) {
            m_rtManager->releasePersistentBuffer(i == 0 ? kBufferAName : kBufferBName);
        }
        m_dxBuffer[i] = nullptr;
        m_dBuffer[i]  = 0;
    }

    if (m_tableExtMem) { cuDestroyExternalMemory(m_tableExtMem); m_tableExtMem = nullptr; }
    if (m_dxTable && m_rtManager) m_rtManager->releasePersistentBuffer(kTableName);
    m_dxTable = nullptr;
    m_dTable  = 0;

    if (m_dScratch) { cuMemFree(m_dScratch); m_dScratch = 0; }

    m_table.clear();
    m_blocks.clear();
    m_freeHandles.clear();
    m_byKey.clear();
    m_pending.clear();
    m_compactOrder.clear();

    m_active           = 0;
    m_scratchCapacity  = 0;
    m_scratchHead      = 0;
    m_dirtyLo          = UINT32_MAX;
    m_dirtyHi          = 0;
    m_capacityVertices = 0;
    m_head             = 0;
    m_liveVertices     = 0;
    m_deadVertices     = 0;
    m_framesSinceSwap  = 0;

    m_stats     = PingPongMeshCacheStats{};
    m_cuda      = nullptr;
    m_rtManager = nullptr;
}

void PingPongMeshCache::beginFrame() {
    m_scratchHead = 0;
    m_pending.clear();

    // Saturating: the counter only has to answer "has the window elapsed".
    if (m_framesSinceSwap < UINT32_MAX) ++m_framesSinceSwap;
}

uint32_t PingPongMeshCache::allocateHandle(uint32_t key) {
    uint32_t handle;
    if (!m_freeHandles.empty()) {
        handle = m_freeHandles.back();
        m_freeHandles.pop_back();
    } else if (m_blocks.size() < m_config.maxMeshes) {
        handle = static_cast<uint32_t>(m_blocks.size());
        m_blocks.push_back(Block{});
    } else {
        return kInvalidMeshHandle;
    }

    m_blocks[handle] = Block{};
    m_blocks[handle].key = key;
    m_byKey[key] = handle;
    return handle;
}

void PingPongMeshCache::freeHandle(uint32_t handle) {
    if (handle >= m_blocks.size()) return;

    Block& block = m_blocks[handle];
    if (const auto it = m_byKey.find(block.key); it != m_byKey.end() && it->second == handle) {
        m_byKey.erase(it);
    }

    block = Block{};
    writeTable(handle, 0, 0);
    m_freeHandles.push_back(handle);
}

void PingPongMeshCache::writeTable(uint32_t handle, uint32_t firstVertex, uint32_t vertexCount) {
    if (handle >= m_table.size()) return;

    m_table[handle] = MeshSlice{ firstVertex, vertexCount };
    m_dirtyLo = std::min(m_dirtyLo, handle);
    m_dirtyHi = std::max(m_dirtyHi, handle);
}

void PingPongMeshCache::killBlock(uint32_t handle) {
    if (handle >= m_blocks.size()) return;

    Block& block = m_blocks[handle];
    if (!block.live) return;

    // The bytes are NOT recovered: they become dead weight until a compaction.
    m_liveVertices -= block.vertexCount;
    m_deadVertices += block.vertexCount;
    block.live = false;

    writeTable(handle, 0, 0);
}

void PingPongMeshCache::refreshStats() {
    m_stats.capacityVertices = m_capacityVertices;
    m_stats.liveVertices     = m_liveVertices;
    m_stats.deadVertices     = m_deadVertices;
    m_stats.activeHead       = m_head;
    m_stats.liveMeshes       = static_cast<uint32_t>(m_byKey.size());
}

PendingMesh PingPongMeshCache::appendMesh(uint32_t macroIdx, uint32_t lod, uint32_t vertexCount) {
    PendingMesh out;
    if (!isReady() || vertexCount == 0 || lod >= svo::SVO_MAX_LODS) return out;

    if (m_scratchHead + vertexCount > m_scratchCapacity) {
        ++m_stats.scratchRefusals;
        ++m_stats.scratchRefusalsByLod[lod];
        return out;
    }

    const uint32_t key = meshKey(macroIdx, lod);

    // A re-bake keeps its handle, and its existing mesh stays drawable until the
    // promotion lands -- one frame of slightly old surface beats a hole.
    uint32_t handle;
    if (const auto it = m_byKey.find(key); it != m_byKey.end()) {
        handle = it->second;
    } else {
        handle = allocateHandle(key);
        if (handle == kInvalidMeshHandle) return out;
    }

    Pending pending;
    pending.handle             = handle;
    pending.scratchFirstVertex = m_scratchHead;
    pending.vertexCount        = vertexCount;
    m_pending.push_back(pending);

    m_scratchHead += vertexCount;
    if (m_scratchHead > m_stats.scratchHighWater) m_stats.scratchHighWater = m_scratchHead;
    ++m_stats.appends;

    out.handle             = handle;
    out.writeAddress       = m_dScratch + vertexBytes(pending.scratchFirstVertex);
    out.scratchFirstVertex = pending.scratchFirstVertex;
    out.vertexCount        = vertexCount;
    return out;
}

bool PingPongMeshCache::invalidateMesh(uint32_t macroIdx, uint32_t lod) {
    if (lod >= svo::SVO_MAX_LODS) return false;

    const auto it = m_byKey.find(meshKey(macroIdx, lod));
    if (it == m_byKey.end()) return false;

    const uint32_t handle = it->second;
    killBlock(handle);
    freeHandle(handle);

    ++m_stats.invalidations;
    refreshStats();
    return true;
}

uint32_t PingPongMeshCache::invalidateChunk(uint32_t macroIdx) {
    uint32_t killed = 0;
    for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
        if (invalidateMesh(macroIdx, lod)) ++killed;
    }
    return killed;
}

void PingPongMeshCache::clear(CUstream stream) {
    if (!isReady()) return;

    m_blocks.clear();
    m_freeHandles.clear();
    m_byKey.clear();
    m_pending.clear();

    // The whole table, not the dirty span: every slot that ever held a mesh has
    // to read as "draw nothing" now, and the span only covers what changed since
    // the last publish.
    std::fill(m_table.begin(), m_table.end(), MeshSlice{});
    m_dirtyLo = 0;
    m_dirtyHi = static_cast<uint32_t>(m_table.size()) - 1u;

    m_head         = 0;
    m_liveVertices = 0;
    m_deadVertices = 0;
    m_scratchHead  = 0;

    refreshStats();
    publishTable(stream);
}

bool PingPongMeshCache::shouldCompact() const {
    if (!isReady() || m_deadVertices == 0) return false;
    if (m_head + m_scratchHead > m_capacityVertices) return true;
    return m_stats.deadFraction() >= static_cast<double>(m_config.compactAtDeadFraction);
}

PromoteResult PingPongMeshCache::promoteScratch(CUstream stream) {
    PromoteResult result;
    if (!isReady() || m_pending.empty()) return result;

    if (m_head + m_scratchHead > m_capacityVertices && compactAndSwap(stream)) {
        result.compacted = true;
        result.swapped   = true;
    }

    // The scratch is already contiguous and already in the order it will occupy,
    // so the accepted prefix moves in ONE copy. Entries were appended in
    // ascending scratch order; the first one anchors the source.
    const uint32_t srcAnchor = m_pending.front().scratchFirstVertex;
    const uint32_t space     = m_capacityVertices - m_head;

    uint32_t copiedVertices = 0;
    uint32_t accepted       = 0;
    for (const Pending& p : m_pending) {
        const uint32_t end = (p.scratchFirstVertex - srcAnchor) + p.vertexCount;
        if (end > space) break;
        copiedVertices = end;
        ++accepted;
    }

    if (copiedVertices > 0) {
        const CUresult res = cuMemcpyDtoDAsync(m_dBuffer[m_active] + vertexBytes(m_head),
                                               m_dScratch + vertexBytes(srcAnchor),
                                               vertexBytes(copiedVertices), stream);
        if (res != CUDA_SUCCESS) {
            CUDA_CHECK(res);
            // Nothing is published: the table still names the previous geometry,
            // which is intact because the promotion never wrote over it.
            m_pending.clear();
            return result;
        }
    }

    for (uint32_t i = 0; i < m_pending.size(); ++i) {
        const Pending& p = m_pending[i];

        if (i >= accepted) {
            ++result.meshesRefused;
            ++m_stats.promoteRefusals;
            if (p.handle < m_blocks.size()) {
                const uint32_t lod = lodOfKey(m_blocks[p.handle].key);
                if (lod < svo::SVO_MAX_LODS) ++m_stats.promoteRefusalsByLod[lod];
            }
            // A handle minted for a mesh that never landed would hold a table
            // slot forever; one that still has geometry keeps it and its handle.
            if (p.handle < m_blocks.size() && !m_blocks[p.handle].live) freeHandle(p.handle);
            continue;
        }

        const uint32_t first = m_head + (p.scratchFirstVertex - srcAnchor);

        killBlock(p.handle);   // the mesh this one replaces, if any

        Block& block = m_blocks[p.handle];
        block.firstVertex = first;
        block.vertexCount = p.vertexCount;
        block.live        = true;

        m_liveVertices += p.vertexCount;
        writeTable(p.handle, first, p.vertexCount);

        ++result.meshesPromoted;
        result.verticesCopied += p.vertexCount;
    }

    m_head += copiedVertices;
    m_pending.clear();

    ++m_stats.promotions;
    refreshStats();

    publishTable(stream);
    return result;
}

bool PingPongMeshCache::compactAndSwap(CUstream stream) {
    if (!isReady()) return false;

    // The passive buffer is the one the renderer was drawing before the last
    // swap. Writing it inside that window corrupts geometry that is on screen.
    if (m_framesSinceSwap < m_config.minFramesBetweenSwaps) {
        ++m_stats.swapsDeferred;
        return false;
    }

    if (m_deadVertices == 0) return false;   // nothing to gain

    m_compactOrder.clear();
    for (uint32_t handle = 0; handle < m_blocks.size(); ++handle) {
        if (m_blocks[handle].live) m_compactOrder.push_back(handle);
    }
    std::sort(m_compactOrder.begin(), m_compactOrder.end(),
              [this](uint32_t a, uint32_t b) {
                  return m_blocks[a].firstVertex < m_blocks[b].firstVertex;
              });

    const uint32_t passive = m_active ^ 1u;

    uint32_t dstHead = 0;
    uint32_t copies  = 0;
    for (size_t i = 0; i < m_compactOrder.size();) {
        // One copy per RUN of blocks that are already adjacent, which is most of
        // them: promotion lays a frame's meshes down contiguously.
        const uint32_t runSrc   = m_blocks[m_compactOrder[i]].firstVertex;
        const uint32_t runDst   = dstHead;
        uint32_t       runEnd   = runSrc;

        size_t j = i;
        for (; j < m_compactOrder.size(); ++j) {
            Block& block = m_blocks[m_compactOrder[j]];
            if (block.firstVertex != runEnd) break;
            runEnd += block.vertexCount;
        }

        const uint32_t runLength = runEnd - runSrc;
        const CUresult res = cuMemcpyDtoDAsync(m_dBuffer[passive] + vertexBytes(runDst),
                                               m_dBuffer[m_active] + vertexBytes(runSrc),
                                               vertexBytes(runLength), stream);
        if (res != CUDA_SUCCESS) {
            CUDA_CHECK(res);
            // Abandoned before anything is published: the table still describes
            // the ACTIVE buffer, which has not been touched, and the swap that
            // would have made the half-written passive buffer visible is skipped.
            return false;
        }
        ++copies;

        // The table moves with the bytes, so a draw cannot see a stale offset.
        for (size_t k = i; k < j; ++k) {
            Block& block = m_blocks[m_compactOrder[k]];
            block.firstVertex = runDst + (block.firstVertex - runSrc);
            writeTable(m_compactOrder[k], block.firstVertex, block.vertexCount);
        }

        dstHead += runLength;
        i = j;
    }

    m_stats.compactedVertices += dstHead;
    m_stats.compactionCopies  += copies;
    ++m_stats.compactions;

    m_active          = passive;
    m_head            = dstHead;
    m_deadVertices    = 0;
    m_framesSinceSwap = 0;

    refreshStats();
    publishTable(stream);
    return true;
}

bool PingPongMeshCache::publishTable(CUstream stream) {
    if (!isReady() || m_dTable == 0) return false;
    if (m_dirtyLo > m_dirtyHi) return true;   // nothing changed

    const uint32_t count = m_dirtyHi - m_dirtyLo + 1u;
    const CUresult res = cuMemcpyHtoDAsync(m_dTable + static_cast<size_t>(m_dirtyLo) * sizeof(MeshSlice),
                                           m_table.data() + m_dirtyLo,
                                           static_cast<size_t>(count) * sizeof(MeshSlice),
                                           stream);
    if (res != CUDA_SUCCESS) {
        CUDA_CHECK(res);
        return false;   // the span stays dirty and the next publish retries it
    }

    m_dirtyLo = UINT32_MAX;
    m_dirtyHi = 0;
    return true;
}

uint32_t PingPongMeshCache::handleOf(uint32_t macroIdx, uint32_t lod) const {
    if (lod >= svo::SVO_MAX_LODS) return kInvalidMeshHandle;

    const auto it = m_byKey.find(meshKey(macroIdx, lod));
    return it == m_byKey.end() ? kInvalidMeshHandle : it->second;
}

MeshSlice PingPongMeshCache::sliceOf(uint32_t handle) const {
    return handle < m_table.size() ? m_table[handle] : MeshSlice{};
}

MeshRun PingPongMeshCache::resolveRun(const MeshRun& stored) const {
    const MeshSlice slice = sliceOf(stored.storageTag);
    if (slice.vertexCount == 0) return MeshRun{};

    // capacity == vertexCount: a linear append reserves exactly what it writes,
    // so there is no size-class slack here to report.
    return MeshRun{ slice.firstVertex, slice.vertexCount, slice.vertexCount, stored.storageTag };
}

MeshRun PingPongMeshCache::publishedRun(const PendingMesh& reserved,
                                        uint32_t macroIdx, uint32_t lod) const {
    if (reserved.handle == kInvalidMeshHandle) return MeshRun{};

    // The handle must still BE this key's mesh. A promotion that refused the
    // reservation frees a freshly-minted handle, and the next allocateHandle()
    // hands it to a different chunk -- publishing it then would point one chunk's
    // record at another chunk's geometry.
    if (handleOf(macroIdx, lod) != reserved.handle) return MeshRun{};

    const MeshSlice slice = sliceOf(reserved.handle);
    if (slice.vertexCount == 0) return MeshRun{};

    // firstVertex is deliberately NOT stored: it is stale the moment a compaction
    // runs. resolveRun() reads it from the table at list-build time instead.
    return MeshRun{ 0u, slice.vertexCount, slice.vertexCount, reserved.handle };
}

bool PingPongMeshCache::validate() const {
    if (m_blocks.size() > m_config.maxMeshes) return false;
    if (m_table.size() != m_config.maxMeshes) return false;

    if (m_byKey.size() + m_freeHandles.size() != m_blocks.size()) return false;

    uint32_t live = 0;
    std::vector<const Block*> ordered;
    ordered.reserve(m_blocks.size());

    for (uint32_t handle = 0; handle < m_blocks.size(); ++handle) {
        const Block& block = m_blocks[handle];

        if (block.live) {
            if (block.vertexCount == 0)                              return false;
            if (block.firstVertex + block.vertexCount > m_head)      return false;
            if (m_table[handle].firstVertex != block.firstVertex)    return false;
            if (m_table[handle].vertexCount != block.vertexCount)    return false;

            const auto it = m_byKey.find(block.key);
            if (it == m_byKey.end() || it->second != handle)         return false;

            live += block.vertexCount;
            ordered.push_back(&block);
        } else if (m_table[handle].vertexCount != 0) {
            return false;   // retired here, still drawable on the GPU
        }
    }

    if (live != m_liveVertices)                     return false;
    if (m_liveVertices + m_deadVertices != m_head)  return false;
    if (m_head > m_capacityVertices)                return false;
    if (m_scratchHead > m_scratchCapacity)          return false;

    std::sort(ordered.begin(), ordered.end(),
              [](const Block* a, const Block* b) { return a->firstVertex < b->firstVertex; });
    for (size_t i = 1; i < ordered.size(); ++i) {
        if (ordered[i]->firstVertex < ordered[i - 1]->firstVertex + ordered[i - 1]->vertexCount) {
            return false;   // two meshes over the same vertices
        }
    }

    return true;
}

} // namespace compute::render
