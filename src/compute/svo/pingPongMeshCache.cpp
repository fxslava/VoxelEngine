#include "compute/svo/pingPongMeshCache.h"

#include "compute/cuda/cudaAlgorithm.h"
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
    m_rtManager = rtManager;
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

    CUDA_CHECK(cuMemsetD8(m_dTable, 0, static_cast<size_t>(config.maxMeshes) * sizeof(MeshSlice)));

    m_table.assign(config.maxMeshes, MeshSlice{});
    m_blocks.reserve(config.maxMeshes);
    m_pending.reserve(1024);


    CUDA_CHECK(cuEventCreate(&m_compactBegin, CU_EVENT_DEFAULT));
    CUDA_CHECK(cuEventCreate(&m_compactEnd,   CU_EVENT_DEFAULT));

    m_cuda->warmupCache({
        "shaders/compact.ptx|compact_mesh_blocks_kernel",
        "shaders/compact.ptx|write_mesh_slices_kernel",
        "shaders/compact.ptx|block_exclusive_scan_kernel",
        "shaders/compact.ptx|propagate_block_sums_kernel"
    });

    m_stats = PingPongMeshCacheStats{};
    m_stats.capacityVertices = m_capacityVertices;

    LOG_INFO("[PingPongMeshCache] 2 x {} MiB ({} vertices each) + {} MiB scratch, {} table "
             "entries. Compaction is unconditional: it runs every frame over a GPU prefix "
             "scan, so there is no dead fraction to reason about and no deferred swap.",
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

    for (CUdeviceptr* p : { &m_dSrcFirst, &m_dCounts, &m_dDstFirst, &m_dHandles, &m_dScanTemp }) {
        if (*p) { cuMemFree(*p); *p = 0; }
    }
    m_scanCapacity = 0;

    if (m_compactBegin) { cuEventDestroy(m_compactBegin); m_compactBegin = nullptr; }
    if (m_compactEnd)   { cuEventDestroy(m_compactEnd);   m_compactEnd   = nullptr; }

    m_hostSrcFirst.clear();
    m_hostCounts.clear();
    m_hostHandles.clear();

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

    m_stats     = PingPongMeshCacheStats{};
    m_cuda      = nullptr;
    m_rtManager = nullptr;
}

void PingPongMeshCache::beginFrame() {
    m_scratchHead = 0;
    m_pending.clear();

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

    if (vertexCount > m_scratchCapacity - m_scratchHead) {
        ++m_stats.scratchRefusals;
        ++m_stats.scratchRefusalsByLod[lod];
        return out;
    }

    const uint32_t key = meshKey(macroIdx, lod);

    uint32_t handle;
    if (const auto it = m_byKey.find(key); it != m_byKey.end()) {
        handle = it->second;
    } else {
        handle = allocateHandle(key);
        if (handle == kInvalidMeshHandle) return out;
    }

    Pending pending;
    pending.submission         = ++m_submission;
    pending.handle             = handle;
    pending.scratchFirstVertex = m_scratchHead;
    pending.vertexCount        = vertexCount;
    m_pending.push_back(pending);

    m_scratchHead += vertexCount;
    if (m_scratchHead > m_stats.scratchHighWater) m_stats.scratchHighWater = m_scratchHead;
    ++m_stats.appends;

    out.submission         = pending.submission;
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

bool PingPongMeshCache::releaseRun(uint32_t macroIdx, uint32_t lod, uint32_t storageTag) {
    if (lod >= svo::SVO_MAX_LODS || storageTag >= m_blocks.size()) return false;

    // The slot has already been handed to somebody else. Retiring it here would take a LIVE
    // mesh down on behalf of a record that no longer owns anything.
    if (m_blocks[storageTag].key != meshKey(macroIdx, lod)) return false;

    killBlock(storageTag);
    freeHandle(storageTag);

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

PromoteResult PingPongMeshCache::promoteScratch(CUstream stream) {
    PromoteResult result;
    if (!isReady() || m_pending.empty()) return result;

    const uint32_t srcAnchor = m_pending.front().scratchFirstVertex;
    const uint32_t span = m_scratchHead - srcAnchor;
    const bool pressure = span > m_capacityVertices - m_head;
    std::vector<uint32_t> replace;
    const auto copy = [&](CUdeviceptr dst, uint32_t first, uint32_t count) {
        const auto res = cuMemcpyDtoDAsync(dst, m_dScratch + vertexBytes(first), vertexBytes(count), stream);
        if (res != CUDA_SUCCESS) CUDA_CHECK(res);
        return res == CUDA_SUCCESS;
    };
    if (!pressure) {
        // Ordinary appends are still one contiguous device copy.
        if (!copy(m_dBuffer[m_active] + vertexBytes(m_head), srcAnchor, span))
            replace.assign(m_blocks.size(), UINT32_MAX);
    } else {
        // Preflight against the *resulting* live set. Count each old run
        // once, credit shrinking runs first, then fit growth in queue order.
        // An oversized request must not block a later affordable replacement.
        replace.assign(m_blocks.size(), UINT32_MAX);
        for (uint32_t i = 0; i < m_pending.size(); ++i) replace[m_pending[i].handle] = i;
        uint32_t remaining = m_capacityVertices - m_liveVertices;
        uint32_t survivors = m_liveVertices;
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t i = 0; i < m_pending.size(); ++i) {
                const auto& p = m_pending[i];
                if (replace[p.handle] != i) continue;
                const auto& block = m_blocks[p.handle];
                const uint32_t old = block.live ? block.vertexCount : 0;
                if ((p.vertexCount > old) != (pass == 1)) continue;
                if (p.vertexCount > remaining + old) {
                    replace[p.handle] = UINT32_MAX;
                    continue;
                }
                remaining = remaining + old - p.vertexCount;
                survivors -= old;
            }
        }

        // Stage new runs behind the exact compacted survivor prefix in
        // the passive buffer. The old active buffer and table remain valid
        // until every copy and the existing scan can be issued together.
        uint32_t tail = survivors;
        bool staged = true;
        for (uint32_t i = 0; i < m_pending.size(); ++i) {
            const auto& p = m_pending[i];
            if (replace[p.handle] != i) continue;
            staged = copy(m_dBuffer[m_active ^ 1u] + vertexBytes(tail), p.scratchFirstVertex, p.vertexCount);
            if (!staged) break;
            tail += p.vertexCount;
        }
        if (staged && compactSurvivors(stream, replace)) {
            m_liveVertices = survivors;
            result.compacted = result.swapped = true;
        } else {
            // Copy or scan setup failed. Leave all old runs intact.
            std::fill(replace.begin(), replace.end(), UINT32_MAX);
        }
    }

    for (uint32_t i = 0; i < m_pending.size(); ++i) {
        const Pending& p = m_pending[i];

        if (!replace.empty() && replace[p.handle] != i) {
            ++result.meshesRefused;
            ++m_stats.promoteRefusals;
            if (p.handle < m_blocks.size()) {
                const uint32_t lod = lodOfKey(m_blocks[p.handle].key);
                if (lod < svo::SVO_MAX_LODS) ++m_stats.promoteRefusalsByLod[lod];
            }

            if (replace[p.handle] == UINT32_MAX && !m_blocks[p.handle].live &&
                m_blocks[p.handle].key != kInvalidMeshKey) freeHandle(p.handle);
            continue;
        }

        const uint32_t first = m_head + result.verticesCopied;
        if (!pressure) killBlock(p.handle);

        Block& block = m_blocks[p.handle];
        block.firstVertex = first;
        block.vertexCount = p.vertexCount;
        block.live        = true;
        block.submission  = p.submission;

        m_liveVertices += p.vertexCount;
        writeTable(p.handle, first, p.vertexCount);

        ++result.meshesPromoted;
        result.verticesCopied += p.vertexCount;
    }

    m_head += result.verticesCopied;
    m_pending.clear();

    ++m_stats.promotions;
    refreshStats();

    publishTable(stream);
    return result;
}

bool PingPongMeshCache::ensureCompactBuffers(uint32_t blockCount) {
    if (blockCount <= m_scanCapacity && m_dSrcFirst != 0) return true;

    uint32_t capacity = m_scanCapacity ? m_scanCapacity : 1024u;
    while (capacity < blockCount) capacity *= 2u;

    for (CUdeviceptr* p : { &m_dSrcFirst, &m_dCounts, &m_dDstFirst, &m_dHandles, &m_dScanTemp }) {
        if (*p) { cuMemFree(*p); *p = 0; }
    }

    m_scanCapacity = 0; // A partial allocation cannot satisfy a later retry.
    const size_t bytes = static_cast<size_t>(capacity) * sizeof(uint32_t);
    if (cuMemAlloc(&m_dSrcFirst, bytes) != CUDA_SUCCESS ||
        cuMemAlloc(&m_dCounts,   bytes) != CUDA_SUCCESS ||
        cuMemAlloc(&m_dDstFirst, bytes) != CUDA_SUCCESS ||
        cuMemAlloc(&m_dHandles,  bytes) != CUDA_SUCCESS) {
        LOG_ERROR("[PingPongMeshCache] out of VRAM sizing the compaction scan for {} blocks",
                  capacity);
        return false;
    }

    const size_t tempBytes = algo::exclusiveScanTempBytes(capacity);
    if (tempBytes > 0 && cuMemAlloc(&m_dScanTemp, tempBytes) != CUDA_SUCCESS) {
        LOG_ERROR("[PingPongMeshCache] out of VRAM sizing the scan's block sums");
        return false;
    }

    m_scanCapacity = capacity;
    return true;
}

// Runs EVERY frame, with no dead-fraction threshold and no deferred swap. A
// conditional compaction is a scheduling variable that has to be reasoned about on
// every frame it does not run; a scan over a few thousand blocks is not.
bool PingPongMeshCache::compactAndSwap(CUstream stream) {
    return compactSurvivors(stream, {});
}

bool PingPongMeshCache::compactSurvivors(CUstream stream, const std::vector<uint32_t>& replace) {
    if (!isReady()) return false;

    m_compactOrder.clear();
    for (uint32_t handle = 0; handle < m_blocks.size(); ++handle) {
        if (m_blocks[handle].live && (replace.empty() || replace[handle] == UINT32_MAX))
            m_compactOrder.push_back(handle);
    }

    if (m_compactOrder.empty()) {
        // Nothing to move. The buffers still swap so the caller's mental model -- the
        // write buffer becomes the read buffer at the phase boundary -- holds on every
        // frame rather than most of them.
        ++m_stats.compactionSkips;
        m_active       = m_active ^ 1u;
        m_head         = 0;
        m_deadVertices = 0;
        refreshStats();
        return true;
    }

    std::sort(m_compactOrder.begin(), m_compactOrder.end(),
              [this](uint32_t a, uint32_t b) {
                  return m_blocks[a].firstVertex < m_blocks[b].firstVertex;
              });

    const uint32_t n = static_cast<uint32_t>(m_compactOrder.size());
    if (!ensureCompactBuffers(n)) return false;

    m_hostSrcFirst.clear(); m_hostSrcFirst.reserve(n);
    m_hostCounts.clear();   m_hostCounts.reserve(n);
    m_hostHandles.clear();  m_hostHandles.reserve(n);

    for (const uint32_t handle : m_compactOrder) {
        const Block& block = m_blocks[handle];
        m_hostSrcFirst.push_back(block.firstVertex);
        m_hostCounts.push_back(block.vertexCount);
        m_hostHandles.push_back(handle);
    }

    const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
    const auto upload = [&](CUdeviceptr dst, const std::vector<uint32_t>& host) {
        const auto res = cuMemcpyHtoDAsync(dst, host.data(), bytes, stream);
        if (res != CUDA_SUCCESS) CUDA_CHECK(res);
        return res == CUDA_SUCCESS;
    };
    if (!upload(m_dSrcFirst, m_hostSrcFirst) || !upload(m_dCounts, m_hostCounts) ||
        !upload(m_dHandles, m_hostHandles)) return false;

    const uint32_t passive = m_active ^ 1u;

    static_assert(kVertexStride % sizeof(uint32_t) == 0,
                  "the compaction kernel copies whole words");
    constexpr uint32_t kWordsPerVertex = kVertexStride / sizeof(uint32_t);

    if (m_compactBegin) CUDA_CHECK(cuEventRecord(m_compactBegin, stream));

    {
        // Exactly the span of the event pair around it, and deliberately NOT the whole
        // call: everything above is host work -- the live scan, the sort and three vectors.
        // See the rule at the head of cudaGpuProfiler.h. Placing it here did not change the
        // number (~71 ms/run on CraterLandscape, which is what m_compactBegin/m_compactEnd
        // have always reported); it is what makes the number defensible.
        PROFILE_GPU_CUDA(m_gpuProfiler, "Compact blocks", stream);

        algo::exclusiveScan(m_cuda, stream, m_dCounts, m_dDstFirst, n, m_dScanTemp);

        m_cuda->launchKernel("shaders/compact.ptx|compact_mesh_blocks_kernel",
            n, 1, 1,  256, 1, 1,  stream,
            m_dBuffer[passive], m_dBuffer[m_active],
            m_dSrcFirst, m_dDstFirst, m_dCounts, n, kWordsPerVertex);

        m_cuda->launchKernel("shaders/compact.ptx|write_mesh_slices_kernel",
            (n + 255u) / 256u, 1, 1,  256, 1, 1,  stream,
            m_dTable, m_dHandles, m_dDstFirst, m_dCounts, n);
    }

    if (m_compactEnd) CUDA_CHECK(cuEventRecord(m_compactEnd, stream));


    // The host mirror moves by the same exclusive prefix sum the device just computed --
    // the same function of the same counts, so the two cannot disagree. It is kept
    // because sliceOf() and resolveRun() are read on the host while building the draw
    // list, and reading it back off the device would be a stall in the middle of Phase 4.
    uint32_t running = 0;
    for (size_t i = 0; i < m_compactOrder.size(); ++i) {
        Block& block = m_blocks[m_compactOrder[i]];
        block.firstVertex = running;
        m_table[m_compactOrder[i]] = MeshSlice{ running, block.vertexCount };
        running += block.vertexCount;
    }

    m_stats.compactedVertices += running;
    m_stats.compactionBlocks  += n;
    ++m_stats.compactions;

    m_active       = passive;
    m_head         = running;
    m_deadVertices = 0;

    refreshStats();

    // The kernel rebuilt the LIVE entries from the scan. Entries killed this frame are not
    // in the scan at all -- they are host-side invalidations -- so the dirty range still
    // has to be flushed over the top. The two never name the same handle.
    publishTable(stream);
    return true;
}

void PingPongMeshCache::sampleCompactTiming() {
    if (!m_compactBegin || !m_compactEnd) return;
    if (cuEventQuery(m_compactEnd) != CUDA_SUCCESS) return;

    float ms = 0.0f;
    if (cuEventElapsedTime(&ms, m_compactBegin, m_compactEnd) != CUDA_SUCCESS) return;

    const uint32_t micros = static_cast<uint32_t>(ms * 1000.0f);
    m_stats.compactGpuMicros = micros;
    m_stats.compactGpuMicrosPeak = std::max(m_stats.compactGpuMicrosPeak, micros);
    m_stats.compactGpuMicrosTotal += micros;
}

bool PingPongMeshCache::publishTable(CUstream stream) {
    if (!isReady() || m_dTable == 0) return false;
    if (m_dirtyLo > m_dirtyHi) return true;

    const uint32_t count = m_dirtyHi - m_dirtyLo + 1u;
    const CUresult res = cuMemcpyHtoDAsync(m_dTable + static_cast<size_t>(m_dirtyLo) * sizeof(MeshSlice),
                                           m_table.data() + m_dirtyLo,
                                           static_cast<size_t>(count) * sizeof(MeshSlice),
                                           stream);
    if (res != CUDA_SUCCESS) {
        CUDA_CHECK(res);
        return false;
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

// A handle is an index into a pool that recycles. The (chunk, cascade) key it was handed
// out for is not: it is the mesh's identity. Resolving through the index alone is what let
// an evicted chunk's record read the vertices of whatever moved into its slot, so both have
// to agree before this returns anything at all.
MeshRun PingPongMeshCache::resolveRun(const MeshRun& stored) const {
    if (stored.storageTag >= m_blocks.size()) return MeshRun{};

    const Block& block = m_blocks[stored.storageTag];
    if (!block.live)                       return MeshRun{};
    if (block.key != stored.storageKey)    return MeshRun{};

    const MeshSlice slice = sliceOf(stored.storageTag);
    if (slice.vertexCount == 0) return MeshRun{};

    return MeshRun{ slice.firstVertex, slice.vertexCount, slice.vertexCount,
                    stored.storageTag, stored.storageKey };
}

MeshRun PingPongMeshCache::publishedRun(const PendingMesh& reserved,
                                        uint32_t macroIdx, uint32_t lod) const {
    if (reserved.handle == kInvalidMeshHandle) return MeshRun{};

    if (handleOf(macroIdx, lod) != reserved.handle) return MeshRun{};
    // A refused replacement still has a valid live block with this key,
    // possibly even the same size. Never acknowledge its old contents.
    if (m_blocks[reserved.handle].submission != reserved.submission) return MeshRun{};

    const MeshSlice slice = sliceOf(reserved.handle);
    if (slice.vertexCount == 0) return MeshRun{};

    return MeshRun{ 0u, slice.vertexCount, slice.vertexCount, reserved.handle,
                    meshKey(macroIdx, lod) };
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
            return false;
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
            return false;
        }
    }

    return true;
}

}
