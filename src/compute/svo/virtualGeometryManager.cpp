#include "compute/svo/virtualGeometryManager.h"
#include "compute/svo/cudaTransferTrace.h"
#include "compute/svo/terrainStore.h"
#include "compute/svo/wave41Trace.h"
#include "compute/svo/vistaTrace.h"
#include "compute/svo/voxelLayerCache.h"

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/svo/mcContracts.h"
#include "core/logger.h"
#include "core/profiler.h"
#include "core/pageIdFeedback.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace compute::svo {
    namespace {
        PageKey meshAnchor(PageKey key) {
            const auto l=pageKeyLod(key);
            return makePageKey(pageKeyX(key)<<l,pageKeyY(key)<<l,pageKeyZ(key)<<l,l);
        }

    }

    bool VirtualGeometryManager::meshEnabled() const {
        return m_ping != nullptr && m_ping->isReady();
    }

    void VirtualGeometryManager::noteJournal(PageKey key,
                                             const std::function<void(BakeJournalEntry&)>& fn) {
        if (!m_config.traceHoles || key == kInvalidPageKey) return;
        fn(m_journal[key]);
    }

    void VirtualGeometryManager::setConfig(const VirtualGeometryConfig& config) {
        if (m_config.lodMask != config.lodMask) {
            m_minimumLod = m_pendingMinimum = 0;
            m_visibleScratch.clear();
            m_vistaRender.clear();
        }
        m_config = config;
        refreshSampling();

        // Keep the request storage in sync with the admission and refresh limits.
        resizeBatchBuffers();
    }

    uint32_t VirtualGeometryManager::cellArenaCells() const {
        // A wave cannot split a chunk across cell arenas.
        return std::max(m_config.maxBatchCells, m_config.maxCellsPerChunk);
    }

    void VirtualGeometryManager::allocateBatchBuffers() {
        const uint32_t entries = std::max(1u, requestCapacity());

        CUDA_CHECK(cuEventCreate(&m_residencyCopied, CU_EVENT_DISABLE_TIMING));
        CUDA_CHECK(cuEventCreate(&m_estimateDone, CU_EVENT_DISABLE_TIMING));
        CUDA_CHECK(cuEventCreate(&m_meshBegin, CU_EVENT_DEFAULT));
        CUDA_CHECK(cuEventCreate(&m_meshEnd,   CU_EVENT_DEFAULT));
        CUDA_CHECK(cuEventCreate(&m_frameDone,    CU_EVENT_DISABLE_TIMING));

        if (!meshEnabled()) return;

        CUDA_CHECK(cuMemAlloc(&m_dRequests, (size_t)entries * sizeof(McChunkRequest)));
        CUDA_CHECK(cuMemAlloc(&m_dCells,    (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVertices, (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dCellList, (size_t)m_cellArenaCells * sizeof(uint64_t)));

        CUDA_CHECK(cuMemAlloc(&m_dBatchChunks, (size_t)entries * sizeof(McBatchChunk)));
        CUDA_CHECK(cuMemAlloc(&m_dCellBase,    (size_t)(entries + 1) * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dCellCounts,  (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dLodSampling, (size_t)SVO_MAX_LODS * sizeof(McLodSampling)));

        m_batchChunks.reserve(entries);
        m_cellBase.reserve(entries + 1);

        resizePinnedBatch(entries);
    }

    // All pinned estimate views share a single capacity and lifetime.
    bool VirtualGeometryManager::resizePinnedBatch(uint32_t entries) {
        if (m_batchCapacity == entries && m_pinnedBatch) return true;

        if (m_pinnedBatch) {
            cuMemFreeHost(m_pinnedBatch);
            m_pinnedBatch = nullptr;
        }
        m_hostRequests = nullptr;
        m_hostCells    = nullptr;
        m_hostVertices = nullptr;
        m_hostSampling = nullptr;
        m_batchCapacity = 0;

        const size_t requestBytes  = ((size_t)entries * sizeof(McChunkRequest) + 255ull) & ~255ull;
        const size_t countBytes    = ((size_t)entries * sizeof(uint32_t) + 255ull) & ~255ull;
        const size_t samplingBytes = (SVO_MAX_LODS * sizeof(McLodSampling) + 255ull) & ~255ull;

        if (cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedBatch),
                           requestBytes + 2 * countBytes + samplingBytes) != CUDA_SUCCESS) {
            LOG_ERROR("[VirtualGeometry] Could not page-lock {:.2f} MiB for the batch "
                      "handshake; the estimate readback would fall back to a pageable copy, "
                      "which drains the whole stream every batch.",
                      (requestBytes + 2 * countBytes + samplingBytes) / (1024.0 * 1024.0));
            m_pinnedBatch = nullptr;
            return false;
        }

        m_hostRequests = reinterpret_cast<McChunkRequest*>(m_pinnedBatch);
        m_hostCells    = reinterpret_cast<uint32_t*>(m_pinnedBatch + requestBytes);
        m_hostVertices = reinterpret_cast<uint32_t*>(m_pinnedBatch + requestBytes + countBytes);
        m_hostSampling = reinterpret_cast<McLodSampling*>(
            m_pinnedBatch + requestBytes + 2 * countBytes);
        m_batchCapacity = entries;

        std::memset(m_hostCells,    0, countBytes);
        std::memset(m_hostVertices, 0, countBytes);
        return true;
    }

    void VirtualGeometryManager::resizeBatchBuffers() {
        if (!meshEnabled() || !m_dRequests) return;

        const uint32_t entries = std::max(1u, requestCapacity());
        const uint32_t arena   = cellArenaCells();

        if (m_batchCapacity == entries && arena == m_cellArenaCells) return;

        // The stream may still be reading the arrays this is about to free.
        if (m_stream) traffic::streamSync(traffic::Mesh, 101, m_stream);
        m_estimateInFlight = false;
        m_refreshFrame.reset();
        m_batch.clear();
        m_committed.clear();

        // The mesher's scan arrays are sized by the arena, so a changed arena is a changed
        // mesher -- resizing one without the other would scan past the counts array.
        if (arena != m_cellArenaCells) {
            if (m_dCellList) { cuMemFree(m_dCellList); m_dCellList = 0; }
            CUDA_CHECK(cuMemAlloc(&m_dCellList, (size_t)arena * sizeof(uint64_t)));

            m_mesher.destroy();
            if (!m_mesher.initialize(m_cuda, m_config.maxCellsPerChunk, arena)) {
                LOG_ERROR("[VirtualGeometry] MeshBuilder could not be resized to {} cells.", arena);
            }
            m_cellArenaCells = arena;
        }

        for (CUdeviceptr* p : { &m_dRequests, &m_dCells, &m_dVertices,
                                &m_dBatchChunks, &m_dCellBase, &m_dCellCounts }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }

        CUDA_CHECK(cuMemAlloc(&m_dRequests, (size_t)entries * sizeof(McChunkRequest)));
        CUDA_CHECK(cuMemAlloc(&m_dCells,    (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVertices, (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dBatchChunks, (size_t)entries * sizeof(McBatchChunk)));
        CUDA_CHECK(cuMemAlloc(&m_dCellBase,    (size_t)(entries + 1) * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dCellCounts,  (size_t)entries * sizeof(uint32_t)));

        m_batchChunks.reserve(entries);
        m_cellBase.reserve(entries + 1);

        resizePinnedBatch(entries);

        LOG_INFO("[VirtualGeometry] Batch arrays resized to {} chunk-LOD pairs per batch, "
                 "{} cells of shared mesh arena.", entries, m_cellArenaCells);
    }

    void VirtualGeometryManager::freeBatchBuffers() {
        for (CUdeviceptr* p : { &m_dRequests, &m_dCells, &m_dVertices, &m_dCellList,
                                &m_dBatchChunks, &m_dCellBase, &m_dCellCounts, &m_dLodSampling }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        if (m_residencyCopied) { cuEventDestroy(m_residencyCopied); m_residencyCopied = nullptr; }
        if (m_estimateDone) { cuEventDestroy(m_estimateDone); m_estimateDone = nullptr; }
        if (m_meshBegin)    { cuEventDestroy(m_meshBegin);    m_meshBegin = nullptr; }
        if (m_meshEnd)      { cuEventDestroy(m_meshEnd);      m_meshEnd   = nullptr; }
        if (m_frameDone)    { cuEventDestroy(m_frameDone);    m_frameDone    = nullptr; }

        if (m_pinnedBatch) { cuMemFreeHost(m_pinnedBatch); m_pinnedBatch = nullptr; }
        m_hostRequests  = nullptr;
        m_hostCells     = nullptr;
        m_hostVertices  = nullptr;
        m_hostSampling  = nullptr;
        m_batchCapacity = 0;
    }

    void VirtualGeometryManager::fenceInto(CUstream consumer) {
        if (!m_stream || !m_frameDone || !consumer || consumer == m_stream) return;

        CUDA_CHECK(cuEventRecord(m_frameDone, m_stream));
        CUDA_CHECK(traffic::wait(traffic::Mesh, 102, consumer, m_frameDone, 0));
    }

    void VirtualGeometryManager::warnIfArenaCannotFeedTheBatch() const {
        if (!m_pager) return;

        const uint32_t perChunk = 11u;
        const uint32_t worst    = m_config.maxChunksPerBatch * perChunk;
        const uint32_t slots    = m_pager->arena().config().slotCount;

        if (slots < worst) {
            LOG_WARN("[VirtualGeometry] A {}-chunk batch can read {} density chunks ({} per chunk) "
                     "against {} arena slots. Additions past the arena's capacity are DEFERRED to "
                     "the next frame, not lost -- but raising maxChunksPerBatch buys no throughput "
                     "until densityArenaSlots rises with it.",
                     m_config.maxChunksPerBatch, worst, perChunk, slots);
        }
    }

    bool VirtualGeometryManager::initialize(CudaManager* cuda, SvoManager* svo,
                                            render::PingPongMeshCache* cache,
                                            render::MeshResolution* resolution,
                                            const VirtualGeometryConfig& config) {
        if (!cuda || !svo || !cache || !resolution) return false;

        m_cuda       = cuda;
        m_svo        = svo;
        m_ping       = cache;
        m_resolution = resolution;
        m_config     = config;
        m_minimumLod = m_pendingMinimum = 0;

        m_gridX = svo->getGridX();
        m_gridY = svo->getGridY();
        m_gridZ = svo->getGridZ();

        m_residencyScratch.reserve(11);

        VistaConfig vistaConfig;
        vistaConfig.halfExtentUnits = kVistaHalfExtentUnits;
        vistaConfig.lodMask     = m_liveLodMask;
        m_vista.initialize(svo->getWorldConfig(), vistaConfig);

        m_vistaRender.configure(m_gridX, m_gridY, m_gridZ);

        // The traversal treats measured-empty units as covered.
        m_vistaRender.setKnownEmpty([this](uint32_t lod, uint32_t unitIdx) {
            const GroupAnchor anchor = coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
            if (!anchor.valid) return false;

            const PageKey key = makePageKey(anchor.cx, anchor.cy, anchor.cz, lod);
            return m_emptyPairs.count(key) != 0;
        });

        refreshSampling();

        if (!meshEnabled()) {
            LOG_ERROR("[VirtualGeometry] The store has no capacity; there is nothing to mesh into.");
            return false;
        }

        m_cellArenaCells = cellArenaCells();

        if (!m_mesher.initialize(cuda, m_config.maxCellsPerChunk, m_cellArenaCells)) {
            LOG_ERROR("[VirtualGeometry] MeshBuilder init failed");
            return false;
        }

        int lowest = 0, highest = 0;
        if (cuCtxGetStreamPriorityRange(&lowest, &highest) == CUDA_SUCCESS) {
            CUDA_CHECK(cuStreamCreateWithPriority(&m_stream, CU_STREAM_NON_BLOCKING, lowest));
        } else {
            CUDA_CHECK(cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING));
        }

        allocateBatchBuffers();

        m_gpuProfiler.initialize(32, 4);

        // Profile compaction kernels on the geometry stream.
        m_ping->setGpuProfiler(&m_gpuProfiler);

        m_cuda->warmupCache({
            "shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel",
            "shaders/render.ptx|extract_mc_cells_batched_kernel",
            "shaders/mc.ptx|mc_shell_count_kernel",
            "shaders/mc.ptx|mc_shell_generate_kernel",
            "shaders/mc.ptx|mc_batch_count_kernel",
            "shaders/mc.ptx|mc_batch_generate_kernel"
        });

        // Resolve the optional kernel explicitly so a missing export selects the
        // per-page copy path before any deferred grants become visible.
        m_kCopyPagesBatched = m_cuda->getKernel(m_cuda->loadFatbin("shaders/svo.ptx"),
                                                "copy_pages_batched_kernel");
        if (!m_kCopyPagesBatched) {
            LOG_WARN("[VirtualGeometry] copy_pages_batched_kernel is not in the deployed "
                     "svo.ptx; residency grants will be issued one copy at a time. Correct, "
                     "and it is the per-grant launch cost this batch exists to remove.");
        }

        LOG_INFO("[VirtualGeometry] Ready: one batch of up to {} chunk-LOD pairs per frame, "
                 "{} vertices per buffer, {} cells of shared mesh arena ({} MiB), "
                 "LOD mask wanted 0x{:X}, live 0x{:X}",
                 m_config.maxChunksPerBatch, m_ping->capacityVertices(),
                 m_cellArenaCells, ((size_t)m_cellArenaCells * sizeof(uint64_t)) >> 20,
                 m_config.lodMask, m_liveLodMask);

        warnIfArenaCannotFeedTheBatch();
        return true;
    }

    void VirtualGeometryManager::destroy() {
        if (!m_cuda) return;

        if (m_stream) traffic::streamSync(traffic::Mesh, 103, m_stream);
        if (m_ping) m_ping->setGpuProfiler(nullptr);
        m_gpuProfiler.destroy();
        freeBatchBuffers();
        releaseResidencyBatch();

        if (m_stream) { cuStreamDestroy(m_stream); m_stream = nullptr; }
        m_mesher.destroy();

        resetWorld();
        m_pager = nullptr;
        m_coarsePager = nullptr;
        m_pages = nullptr;
        m_cuda = nullptr;
    }

    void VirtualGeometryManager::resetWorld() {
        // Revisions and empty measurements are meaningful only within one scene.
        // Old feedback or plug requests must not reserve pages in its successor.
        m_emptyPairs.clear();
        m_bakedRevisions.clear();
        m_chunkGeneration.clear();
        m_generationEpoch = ++m_generationCounter;
        m_visibleScratch.clear();
        m_minimumLod = m_pendingMinimum = 0;
        m_adaptive.reset();
        m_leaves.clear();
        m_frontier.clear();
        m_selected.clear();
        m_priorityAnchors.clear();
        m_interestWatermark=0;
        m_waveTrace.clear();
        m_meshTrace.clear();
        ++m_feedbackEpoch;
        m_starvedFrames = 0;
        m_vista.setLiveLodMask(m_liveLodMask);
        m_vista.resetCoverage();
        m_vistaRender.clear();
        m_hasViewer = false;
        m_needed.clear();
        m_estimateInFlight = false;
        m_refreshFrame.reset();
        m_batch.clear();
        m_committed.clear();
        m_densityPending.clear();
        m_densityNeeded.clear();
        m_residencyGrants.clear();
        m_residencyComposePending.clear();
        m_residencyTablesDirty = 0;
        m_frame.reset();
        m_journal.clear();
    }

    void VirtualGeometryManager::refreshSampling() {
        m_liveLodMask = 0;

        if (m_svo) m_svo->refreshParentChains(m_stream);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_sampling[lod] = m_svo ? m_svo->samplingFor(lod) : SvoManager::LodSampling{};

            if ((m_config.lodMask & (1u << lod)) == 0) continue;
            if (m_sampling[lod].pool == 0 || m_sampling[lod].dim == 0) continue;

            m_liveLodMask |= (1u << lod);
        }

        m_vista.setLiveLodMask(m_liveLodMask & (~0u << m_minimumLod));
        if (m_hasViewer) m_vista.update(m_viewerX, m_viewerY, m_viewerZ);
    }

    float VirtualGeometryManager::distSqTo(uint32_t cx, uint32_t cy, uint32_t cz) const {
        if (!m_hasViewer || !m_svo) return 0.0f;

        const SvoWorldConfig config = m_svo->getWorldConfig();
        const float sizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
        const float sizeY = config.getVoxelSizeX() * SVO_PAGE_DIM;
        const float sizeZ = config.getVoxelSizeX() * SVO_PAGE_DIM;

        const float dx = config.worldMin.x + (cx + 0.5f) * sizeX - m_viewerX;
        const float dy = config.worldMin.y + (cy + 0.5f) * sizeY - m_viewerY;
        const float dz = config.worldMin.z + (cz + 0.5f) * sizeZ - m_viewerZ;
        return dx * dx + dy * dy + dz * dz;
    }

    void VirtualGeometryManager::submitVisible(const uint32_t* packedPageIds, uint32_t count) {
        // Coalesce deferred observations until the adaptive consumer runs.
        // Never replay one readback as observations on successive ticks.
        if (!adaptiveTraversal()) m_visibleScratch.clear();
        if (!m_feedbackEnabled || !packedPageIds || !m_svo) return;

        const bool combine = !m_visibleScratch.empty();
        m_visibleScratch.reserve(m_visibleScratch.size()+count);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t packed = packedPageIds[i];
            if (!core::pageIdIsValid(packed)) continue;

            const uint32_t lod   = core::pageIdLod(packed);
            const uint32_t index = core::pageIdChunk(packed);
            if (lod >= SVO_MAX_LODS) continue;

            uint32_t macroIdx = index;
            if (lod != 0 && m_sampling[lod].coarse) {
                const GroupAnchor anchor = coarseGroupAnchor(index, lod, m_gridX, m_gridY, m_gridZ);
                if (!anchor.valid) continue;
                macroIdx = macroIndex(anchor.cx, anchor.cy, anchor.cz);
            }

            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (macroIdx >= cells) continue;

            m_visibleScratch.push_back({ macroIdx, lod });
        }
        if (combine) {
            std::sort(m_visibleScratch.begin(),m_visibleScratch.end(),[](auto a,auto b) {
                return a.lod != b.lod ? a.lod < b.lod : a.macroIdx < b.macroIdx;
            });
            m_visibleScratch.erase(std::unique(m_visibleScratch.begin(),m_visibleScratch.end(),
                [](auto a,auto b){ return a.lod == b.lod && a.macroIdx == b.macroIdx; }),m_visibleScratch.end());
        }
    }

    void VirtualGeometryManager::expandHalo(int32_t cx, int32_t cy, int32_t cz) {
        if (!inGrid(cx, cy, cz)) return;
        // An edit can expose a surface in a previously culled solid or air
        // cell even while the viewer stands still. Re-test camera occupancy.
        m_vista.invalidate();
        if (m_pager) m_pager->invalidateChunk(cx, cy, cz);

        // A disabled cascade may retain drawable runs. Mark its exact samples
        // stale as well, without touching demand or another LOD at this anchor.
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!m_sampling[lod].pool) continue;
            const bool coarse = coarseAt(lod);
            const int32_t span = coarse ? int32_t(coarseGroupSpan(lod)) : 1;
            const int32_t x = cx / span, y = cy / span, z = cz / span;
            if (!inUnitGrid(lod, x, y, z)) continue;
            if (coarse) m_coarsePager->invalidateGroupFill(lod, unitIndex(lod, x, y, z));

            visitDensityHalo(x, y, z, true, [&](int32_t gx, int32_t gy, int32_t gz) {
                if (!inUnitGrid(lod, gx, gy, gz)) return;
                const int32_t ax = gx * span, ay = gy * span, az = gz * span;
                if (!inGrid(ax, ay, az)) return;
                const auto macro = macroIndex(ax, ay, az);
                m_chunkGeneration[(uint64_t(lod) << 32) | macro] = ++m_generationCounter;
                m_emptyPairs.erase(makePageKey(ax, ay, az, lod));
                m_resolution->markStale(macro, uint16_t(1u << lod));
                if (gx != x || gy != y || gz != z) {
                    if (lod) ++m_stats.cascadeHaloChunks;
                    else if (gx>x || gy>y || gz>z) ++m_stats.gradientHaloChunks;
                    else ++m_stats.haloChunks;
                }
            });
        }
    }

    void VirtualGeometryManager::invalidate(const std::vector<ChunkRef>& footprint) {
        for (const ChunkRef& chunk : footprint) expandHalo(chunk.cx, chunk.cy, chunk.cz);
    }

    void VirtualGeometryManager::invalidateChunk(int32_t cx, int32_t cy, int32_t cz) {
        expandHalo(cx, cy, cz);
    }

    void VirtualGeometryManager::invalidateAll() {
        if (!m_resolution) return;

        m_vista.invalidate();
        m_emptyPairs.clear();
        m_bakedRevisions.clear();
        if (m_pager) m_pager->invalidateAllFills();
        if (m_coarsePager) m_coarsePager->invalidateFills();

        m_chunkGeneration.clear();
        m_generationEpoch = ++m_generationCounter;

        // Global masks can affect any resident run, including those outside
        // the procedural hull. Leave absent cells entirely virtual.
        for (const auto& entry : m_resolution->records())
            m_resolution->markStale(entry.first);
    }

    uint64_t VirtualGeometryManager::contentRevision(PageKey key, const TerrainStore::PreviewFrame* frame) const {
        const auto* provider = m_pager ? m_pager->provider() : nullptr;
        if (!provider || provider->contentGeneration() == 0) return 0;
        const uint32_t lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS) return 0;
        const bool coarse = coarseAt(lod);
        const int32_t span = coarse ? static_cast<int32_t>(coarseGroupSpan(lod)) : 1;
        const int32_t x = pageKeyX(key) / span;
        const int32_t y = pageKeyY(key) / span;
        const int32_t z = pageKeyZ(key) / span;
        // A smaller revision in one store must not be hidden by a larger
        // revision in the other. Each maximum advances independently.
        uint64_t legacy = 0, atlas = 0;
        const auto sample = [&](int32_t gx, int32_t gy, int32_t gz) {
            if (!inUnitGrid(lod, gx, gy, gz)) return;
            const VoxelChunkKey q{coarse ? lod : 0u, gx, gy, gz};
            legacy = std::max(legacy, provider->revision(q));
            atlas = std::max(atlas, provider->terrain().revision(q, frame));
        };
        visitDensityHalo(x, y, z, false, sample);
        return legacy + atlas;
    }

    void VirtualGeometryManager::traceMesh(const char* event, PageKey key, uint64_t revision) const {
        const auto lod = pageKeyLod(key);
        const int span = coarseAt(lod) ? int(coarseGroupSpan(lod)) : 1;
        VoxelChunkKey q{lod, pageKeyX(key)/span, pageKeyY(key)/span, pageKeyZ(key)/span};
        const PageKey density = makePageKey(q.x,q.y,q.z,coarseAt(lod) ? lod : 0u);
        tracePage(event, q, m_pages ? m_pages->pageOf(density) : UINT32_MAX, revision);
    }

    uint64_t VirtualGeometryManager::bakedRevision(PageKey key) const {
        const auto it = m_bakedRevisions.find(key);
        return it == m_bakedRevisions.end() ? 0 : it->second;
    }

    bool VirtualGeometryManager::changedSinceBake(PageKey key) const {
        return bakedRevision(key) != contentRevision(key);
    }

    bool VirtualGeometryManager::needsRefresh(PageKey key) const {
        const auto lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS || !inGrid(pageKeyX(key), pageKeyY(key), pageKeyZ(key))) return false;
        // A measured-empty page can still own density. Re-evaluating that
        // mirror must not take an addition slot or displace another mesh.
        if (m_emptyPairs.count(key)) return changedSinceBake(key);
        const auto* record = m_resolution->find(macroIndex(pageKeyX(key), pageKeyY(key), pageKeyZ(key)));
        if (!record || !record->lod[lod].valid()) return false;
        return (record->staleMask & (1u << lod)) || changedSinceBake(key);
    }

    bool VirtualGeometryManager::isResident(PageKey key) const {
        const uint32_t lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS) return false;

        const int32_t cx = pageKeyX(key), cy = pageKeyY(key), cz = pageKeyZ(key);
        if (!inGrid(cx, cy, cz)) return false;

        const render::ResolutionRecord* record = m_resolution->find(macroIndex(cx, cy, cz));
        if (!record) return false;
        if (record->state == render::ChunkMeshState::Baking || (record->staleMask & (1u << lod)))
            return false;

        return record->lod[lod].valid();
    }

    void VirtualGeometryManager::collectResidentPages(std::vector<ResidentPageView>& out) const {
        out.clear();

        const auto& records = m_resolution->records();
        out.reserve(records.size());
        std::unordered_map<PageKey, uint32_t> childCounts;
        childCounts.reserve(records.size());

        for (const auto& [macroIdx, record] : records) {
            // A stale run still occupies its slot and remains evictable off screen.
            if (record.state == render::ChunkMeshState::Baking) continue;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (!record.lod[lod].valid()) continue;

                ResidentPageView view;
                view.key              = makePageKey((int32_t)record.cx, (int32_t)record.cy,
                                                    (int32_t)record.cz, lod);
                view.slot             = macroIdx;
                view.lastVisibleFrame = record.selectedAt[lod];
                // Grouped parents can be anchored in any of eight different
                // child records. Legacy mips keep the original chunk anchor.
                if (lod+1 < SVO_MAX_LODS) {
                    const int mask=coarseAt(lod+1) ? -int(coarseGroupSpan(lod+1)) : -1;
                    ++childCounts[makePageKey(record.cx&mask,record.cy&mask,record.cz&mask,lod+1)];
                }
                out.push_back(view);
            }
        }
        for (auto& view : out) {
            const auto children=childCounts.find(view.key);
            if (children!=childCounts.end()) view.residentChildren=children->second;
        }
    }

    void VirtualGeometryManager::setVistaOccupancy(VistaManager::OccupancyFn fn) {
        m_vista.setOccupancy(fn);

        if (!fn) { m_vistaRender.setOccupancy(nullptr); return; }

        // Adapt indexed traversal queries to the Vista occupancy test.
        const VistaManager* vista = &m_vista;
        const uint32_t gridX = m_gridX, gridY = m_gridY, gridZ = m_gridZ;

        m_vistaRender.setOccupancy([fn, vista, gridX, gridY, gridZ](uint32_t lod,
                                                                    uint32_t unitIdx) {
            const GroupAnchor anchor = coarseGroupAnchor(unitIdx, lod, gridX, gridY, gridZ);
            if (!anchor.valid) return true;

            const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));
            return fn(vista->unitBounds(lod, anchor.cx / span, anchor.cy / span,
                                        anchor.cz / span));
        });
    }

    void VirtualGeometryManager::setVistaUnitOccupancy(
            render::VistaRenderManager::UnitOccupancyFn fn) {
        m_vistaRender.setOccupancy(std::move(fn));
    }

    void VirtualGeometryManager::selectAdaptiveSplits(float x, float y, float z) {
        std::vector<NeededChunk> roots;
        std::vector<PageKey> hits;
        for (auto c : m_vista.needed()) {
            const auto k = c.key;
            const auto l = pageKeyLod(k);
            c.key = makePageKey(pageKeyX(k)>>l,pageKeyY(k)>>l,pageKeyZ(k)>>l,l);
            roots.push_back(c);
        }
        for (const auto& visible : m_visibleScratch) {
            uint32_t cx,cy,cz;
            chunkOf(visible.macroIdx,cx,cy,cz);
            const auto l = visible.lod;
            if (bakeableAt(l)) hits.push_back(makePageKey(cx>>l,cy>>l,cz>>l,l));
        }
        if (traceDecisions())
            for (const auto& c : m_vista.needed()) traceMesh("root", c.key, 0);
        m_stats.feedbackChunks=uint32_t(m_visibleScratch.size());
        tracePage("feedbackConsumed",{},m_stats.feedbackChunks,m_stats.updateTicks);
        if (traceDecisions())
            for (auto k : hits)
                tracePage("feedback",{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)});
        m_visibleScratch.clear();
        const auto& mesh = m_ping->stats();
        const auto limit = unsigned(uint64_t(mesh.capacityVertices)*kMeshGovernorPercent/100);
        if (wave41Tracing()) {
            tracePage("meshLoad",{},limit,mesh.liveVertices);
            tracePage("meshHead",{},mesh.capacityVertices,mesh.activeHead);
        }
        unsigned density = 0, free = 0;
        if (m_pages) {
            for (unsigned l=0; l<SVO_MAX_LODS; ++l)
                density += m_pages->coordinatorView().residentPages(l);
            free = m_pages->coordinatorView().freePages();
        }
        tracePage("densityLoad",{},density+free,density);
        const bool densityBlocked = m_pages && !free && m_stats.densityNeeded &&
            m_pages->residencyStats().lastAdditions &&
            m_pages->residencyStats().lastBound == MatchBound::Supply;
        // Warm runs outside the last camera partition are reclaimable.
        // Count only represented camera pages when pricing optional detail.
        uint32_t active=0, vertices=0;
        for (auto c : m_frontier) {
            const auto k=c.key;
            const auto l=pageKeyLod(k);
            const auto x=pageKeyX(k)<<l, y=pageKeyY(k)<<l, z=pageKeyZ(k)<<l;
            if (!inGrid(x,y,z)) continue;
            const auto* r=m_resolution->find(macroIndex(x,y,z));
            if (r && r->lod[l].valid()) {
                vertices+=r->lod[l].vertexCount;
                ++active;
            } else if (m_emptyPairs.count(makePageKey(x,y,z,l))) ++active;
        }
        tracePage("meshDemand",{},active,vertices);
        const AdaptiveResidency::Load load{std::min(density,m_stats.densityNeeded),density+free,
            vertices,limit,densityBlocked,m_pendingMinimum != 0 || vertices > limit};
        m_adaptive.update(load);
        unsigned floor=m_minimumLod;
        const unsigned optional=AdaptiveResidency::headroom(roots,load,active,floor);
        const auto* source=m_pager ? m_pager->provider() : nullptr;
        const auto interest=source ? source->terrain().previewInterest() : SpatialInterest{};
        const auto interests=source ? source->terrain().vistaInterests() : std::vector<SpatialInterest>{};
        m_interestWatermark=0;
        for (const auto& region : interests)
            if (region.pending) m_interestWatermark=std::max(m_interestWatermark, region.revision);
        replayVistaLoss(hits,m_stats.updateTicks);
        m_adaptive.refine(roots,hits,m_gridX,m_gridY,m_gridZ,optional,
            {x,y,z,m_focalPixels},[&](PageKey k) {
                const auto l = pageKeyLod(k);
                if (!bakeableAt(l)) return false;
                const auto grid = coarseGridFor(m_gridX,m_gridY,m_gridZ,l);
                const auto unit = (pageKeyY(k)*grid.z+pageKeyZ(k))*grid.x+pageKeyX(k);
                return m_vistaRender.isOccupied(l,unit);
            },m_leaves,floor,interest,interests);
        if (traceDecisions())
            for (auto k : m_adaptive.pendingInterests())
                tracePage("interest",{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)},0,interest.revision);
        m_frontier=m_leaves;
        expandNeededAncestors(m_frontier,SVO_MAX_LODS);
        m_adaptive.applyPriorities(m_frontier);
        m_frontier.erase(std::remove_if(m_frontier.begin(),m_frontier.end(),
            [&](const auto& c){ return pageKeyLod(c.key)<floor; }),m_frontier.end());
        m_priorityAnchors.clear();
        unsigned explicitKeys=0;
        for (const auto& c : m_frontier) {
            const auto k=c.key;
            if (c.demand.priority>=255 || !bakeableAt(pageKeyLod(k))) continue;
            if (c.demand.priority==0) m_priorityAnchors.insert(meshAnchor(k));
            ++explicitKeys;
            if (traceDecisions())
                tracePage("vistaProtected",{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)},
                          c.demand.effective,c.demand.priority);
        }
        if (traceDecisions()) tracePage("vistaPending",{},explicitKeys,m_interestWatermark);
        m_feedbackSplits.clear();
        for (auto k : m_adaptive.splits()) {
            const auto l = pageKeyLod(k);
            m_feedbackSplits.insert(makePageKey(pageKeyX(k)<<l,pageKeyY(k)<<l,pageKeyZ(k)<<l,l));
        }
        if (m_stats.updateTicks == 1 || m_stats.updateTicks % 30 == 0) {
            const auto& d = m_adaptive.decision();
            const auto* provider = m_pager ? m_pager->provider() : nullptr;
            const auto t = provider ? provider->terrain().stats() : TerrainStats{};
            LOG_INFO("[Adaptive] CUDA {} density {}/{} blocked {} mesh {}/{} terrainRAM {} pending {} "
                     "wavePeakCells {}/{} floor {} bias {:.3f} target {:.3f} splits {} held {} limited {} rejectedPx {:.3f}",
                     m_stats.updateTicks,density,density+free,densityBlocked,mesh.liveVertices,limit,
                     t.ramBytes,t.queueDepth,m_stats.meshWaveCells,m_cellArenaCells,m_minimumLod,
                     m_adaptive.bias(),m_adaptive.target(),d.split,d.retained,d.limited,d.maxRejectedPixels);
        }
    }

    void VirtualGeometryManager::selectFeedbackSplits() {
        // Keep the coarse root even for a visible fine hit. The ordinary
        // traversal requests siblings and descends only after a complete
        // level is ready. This list has no access to the page allocator.
        m_feedbackSplits.clear();
        std::vector<NeededChunk> hits;
        hits.reserve(m_visibleScratch.size());
        for (const auto& visible : m_visibleScratch) {
            if (!bakeableAt(visible.lod)) continue;
            uint32_t x, y, z;
            chunkOf(visible.macroIdx,x,y,z);
            hits.push_back({makePageKey(x,y,z,visible.lod),distSqTo(x,y,z),false});
        }
        // GPU dedup order is not deterministic. Resolve ties by spatial key.
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
            return a.distSq != b.distSq ? a.distSq < b.distSq : a.key < b.key;
        });

        // Under pressure limit optional splits to one normal batch of
        // complete sibling groups. A path is selected root first.
        const size_t limit = std::max(1u, m_config.maxChunksPerBatch / 8u);
        for (const auto& hit : hits) {
            if (m_feedbackSplits.size() >= limit) break;
            const auto lod = pageKeyLod(hit.key);
            const auto x = pageKeyX(hit.key), y = pageKeyY(hit.key), z = pageKeyZ(hit.key);
            for (auto parent = lod+1; parent < SVO_MAX_LODS; ++parent) {
                if (!m_vista.holdsUnit(parent,x,y,z)) continue;
                for (auto l = parent; l > lod && m_feedbackSplits.size() < limit; --l) {
                    if (!bakeableAt(l-1)) break;
                    const int mask = -int(coarseGroupSpan(l));
                    m_feedbackSplits.insert(makePageKey(x & mask,y & mask,z & mask,l));
                }
                break;
            }
        }
    }

    void VirtualGeometryManager::buildVistaRenderList(float camVoxX, float camVoxY, float camVoxZ,
                                                      const float* lodMinDist,
                                                      const float* lodMaxDist) {
        if (!m_resolution || !m_vistaRender.isReady()) return;

        render::VistaRenderManager::View view;
        view.camVoxX    = camVoxX;
        view.camVoxY    = camVoxY;
        view.camVoxZ    = camVoxZ;
        view.lodMinDist = lodMinDist;
        view.lodMaxDist = lodMaxDist;
        view.minimumLod = m_minimumLod;
        if (adaptiveTraversal()) {
            view.feedbackSplits = &m_feedbackSplits;
            view.retainCover = true;
        } else if (m_minimumLod && m_feedbackEnabled &&
            m_vistaRender.mode() == render::VistaRenderMode::SeamlessResidency) {
            selectFeedbackSplits();
            view.feedbackSplits = &m_feedbackSplits;
        }

        if (traceDecisions()) {
            if (!adaptiveTraversal()) for (const auto& c : m_vista.needed()) traceMesh("root", c.key, 0);
            if (!adaptiveTraversal()) for (const auto& hit : m_visibleScratch) {
                uint32_t x, y, z;
                chunkOf(hit.macroIdx,x,y,z);
                traceMesh("feedback", makePageKey(x,y,z,hit.lod), 0);
            }
            if (view.feedbackSplits)
                for (auto k : *view.feedbackSplits) traceMesh("split", k, 0);
        }
        if (adaptiveTraversal()) {
            // A replacement only owes revisions that touched its own
            // stencil. A distant sibling's newer stamp cannot block it.
            m_vistaRender.buildCover(m_leaves,*m_resolution,m_selected,[&](PageKey oldKey,PageKey newKey) {
                const auto old=meshAnchor(oldKey), next=meshAnchor(newKey);
                const auto shown=bakedRevision(old);
                const auto incoming=bakedRevision(next);
                if (incoming>=shown) return true;
                const auto required=std::min(shown,contentRevision(next));
                if (incoming>=required) return true;
                if (traceDecisions()) traceMesh("handoffHold",next,required);
                return false;
            });
            m_adaptive.retireInterests(m_leaves,[&](PageKey k) {
                const auto l=pageKeyLod(k);
                const auto anchor=makePageKey(pageKeyX(k)<<l,pageKeyY(k)<<l,pageKeyZ(k)<<l,l);
                return m_selected.count(k) && !needsRefresh(anchor);
            });
            if (m_interestWatermark && !m_vistaRender.stats().holes && m_pager && m_pager->provider()) {
                const auto current=[&](PageKey key) {
                    return (m_emptyPairs.count(key) || isResident(key)) && !needsRefresh(key);
                };
                // Acknowledgements refer to the snapshot captured before
                // planning. A later publication stays pending even if it
                // arrives while these selected runs are being inspected.
                const bool drained=std::all_of(m_frontier.begin(),m_frontier.end(),[&](const auto& c) {
                    return c.demand.priority==255 || !bakeableAt(pageKeyLod(c.key)) || current(meshAnchor(c.key));
                });
                const bool handed=drained && std::all_of(m_leaves.begin(),m_leaves.end(),[&](const auto& leaf) {
                    if (leaf.demand.priority==255) return true;
                    auto k=leaf.key;
                    while (pageKeyLod(k)<leaf.demand.effective && pageKeyLod(k)+1<SVO_MAX_LODS)
                        k=parentKeyOf(k);
                    return m_selected.count(k)!=0;
                });
                if (handed) {
                    m_pager->provider()->terrain().acknowledgeVista(m_interestWatermark);
                    m_interestWatermark=0;
                }
            }
        } else m_vistaRender.build(m_vista.needed(), *m_resolution, view);
        m_resolution->beginSelection();
        for (auto k : m_vistaRender.drawKeys()) {
            const auto l=pageKeyLod(k);
            const auto macro=macroIndex(pageKeyX(k),pageKeyY(k),pageKeyZ(k));
            m_resolution->selectRun(macro,l);
            const unsigned shift=coarseAt(l) ? l : 0;
            if (m_pages) m_pages->noteVisible(makePageKey(pageKeyX(k)>>shift,pageKeyY(k)>>shift,
                                                          pageKeyZ(k)>>shift,shift));
            if (!shift && m_pager) m_pager->selectFine(macro);
        }
        tracePage("coverage",{},uint32_t(adaptiveTraversal()?m_leaves.size():m_vista.needed().size()),m_vistaRender.stats().holes);
        if (wave41Tracing())
            for (auto key : m_vistaRender.drawKeys()) traceMesh("draw", key, bakedRevision(key));
        if (traceDecisions() && m_pages && m_ping) {
            const auto& ledger = m_pages->coordinatorView();
            // A census must not call owner veto callbacks or perturb counters.
            std::vector<PageKey> keys;
            unsigned capacity = ledger.freePages();
            for (unsigned l=0; l<ledger.maxLod(); ++l) {
                ledger.collectResident(l, keys);
                capacity += uint32_t(keys.size());
                unsigned mapped=0, deferred=0;
                for (auto k : keys) {
                    const VoxelChunkKey q{l,pageKeyX(k),pageKeyY(k),pageKeyZ(k)};
                    const auto slot=ledger.pageOf(k);
                    tracePage("resident",q,slot,ledger.lastVisibleFrame(k));
                    // A grant can precede data. Compare physical mappings only,
                    // without calling a pager or reading back the GPU table.
                    if (!inUnitGrid(l,q.x,q.y,q.z) || (l && !coarseAt(l))) continue;
                    const auto idx=unitIndex(l,q.x,q.y,q.z);
                    const auto* fine=m_svo->getHostPageTable();
                    const auto state=l ? m_svo->coarsePageState(l,idx) : fine ? fine[idx] : SVO_PAGE_EMPTY;
                    if (!svoPageIsResident(state)) ++deferred;
                    else if (state!=slot) tracePage("tableMismatch",q,slot,state);
                    else ++mapped;
                }
                tracePage("cascadeLoad",{l,0,0,0},mapped,deferred);
            }
            tracePage("decision", {}, capacity, ledger.frame());
            tracePage("vertices", {}, m_ping->capacityVertices(), m_ping->liveVertices());
        }
    }

    void VirtualGeometryManager::traceDrawCommands(uint32_t lod, uint32_t count) const {
        if (!traceDecisions() || !adaptiveTraversal()) return;
        // The per-level vector retains the traversal order. Report only
        // commands actually copied, after the indirect command cap.
        for (auto k : m_vistaRender.drawKeys()) {
            if (!count) break;
            if (pageKeyLod(k)!=lod) continue;
            traceMesh("gpuDraw",k,bakedRevision(k));
            --count;
        }
    }

    void VirtualGeometryManager::buildNeeded() {
        m_needed.clear();
        m_neededSeen.clear();

        const uint32_t finest = finestBakeableLod();
        if (finest >= SVO_MAX_LODS) return;

        // Deduplicate by virtual key and skip unchanged empty measurements.
        const auto want = [this](PageKey key, float distSq, bool guaranteed) {
            if (m_emptyPairs.count(key) != 0) {
                if (!changedSinceBake(key)) return false;
                // A stale empty measurement can use the refresh path only while
                // its density dependencies are still resident.
                const int span = coarseAt(pageKeyLod(key)) ? int(coarseGroupSpan(pageKeyLod(key))) : 1;
                const auto lod = pageKeyLod(key);
                bool retained = true;
                if (m_pages) visitDensityHalo(pageKeyX(key)/span,pageKeyY(key)/span,pageKeyZ(key)/span,false,
                    [&](int x,int y,int z) {
                        if (inUnitGrid(lod,x,y,z) && !m_pages->isResident(makePageKey(x,y,z,coarseAt(lod)?lod:0u)))
                            retained=false;
                    });
                if (!retained) m_emptyPairs.erase(key);
            }

            // A later guarantee applies to the already queued key.
            if (!m_neededSeen.insert(key).second) {
                if (guaranteed) {
                    for (NeededChunk& already : m_needed) {
                        if (already.key == key) { already.guaranteed = true; break; }
                    }
                }
                return false;
            }

            m_needed.push_back({ key, distSq, guaranteed });
            return true;
        };

        if (adaptiveTraversal()) {
            m_stats.vistaChunks=unsigned(m_vista.needed().size());
            m_stats.plugChunks=0;
            for (auto c : m_frontier) {
                const auto k=c.key;
                const auto l=pageKeyLod(k);
                if (!bakeableAt(l)) continue;
                if (want(meshAnchor(k), c.distSq, c.guaranteed))
                    m_needed.back().demand=c.demand;
            }
            m_stats.requestedChunks=unsigned(m_needed.size());
            return;
        }

        m_stats.feedbackChunks = 0;
        // In adaptive seamless mode, observations select complete families
        // in the draw traversal. Re-adding raw hits here would bypass its
        // pressure policy and request children before their covering root.
        if (m_feedbackEnabled && !adaptiveTraversal()) {
            for (const VisibleUnit& unit : m_visibleScratch) {
                const auto lod = std::max(m_minimumLod, unit.lod);
                if (!bakeableAt(lod)) continue;

                uint32_t cx = 0, cy = 0, cz = 0;
                chunkOf(unit.macroIdx, cx, cy, cz);
                const auto mask = ~(coarseGroupSpan(lod) - 1u);
                if (lod != unit.lod) { cx &= mask; cy &= mask; cz &= mask; }
                const PageKey key = makePageKey((int32_t)cx, (int32_t)cy, (int32_t)cz, lod);
                if (want(key, distSqTo(cx, cy, cz), false)) ++m_stats.feedbackChunks;
            }
        }

        m_stats.vistaChunks = 0;
        if (m_vistaEnabled) {
            for (const NeededChunk& chunk : m_vista.needed()) {
                if (!bakeableAt(pageKeyLod(chunk.key))) continue;
                if (want(chunk.key, chunk.distSq, chunk.guaranteed)) ++m_stats.vistaChunks;
            }
        }

        // Include holes reported by the non-adaptive traversal.
        m_stats.plugChunks = 0;
        if (m_vistaEnabled) for (const render::VistaPlugRequest& plug : m_vistaRender.plugs()) {
            if (plug.key == kInvalidPageKey) continue;
            if (!bakeableAt(plug.lod)) continue;

            uint32_t cx = 0, cy = 0, cz = 0;
            chunkOf(plug.macroIdx, cx, cy, cz);
            if (want(plug.key, distSqTo(cx, cy, cz), false)) ++m_stats.plugChunks;
        }

        if (m_vistaEnabled) for (const auto key : m_vistaRender.dependencies()) {
            if (!bakeableAt(pageKeyLod(key))) continue;
            if (want(key, distSqTo(pageKeyX(key), pageKeyY(key), pageKeyZ(key)), false))
                ++m_stats.vistaChunks;
        }
        m_stats.requestedChunks = static_cast<uint32_t>(m_needed.size());
    }

    void VirtualGeometryManager::buildDensityNeeded() {
        m_densityNeeded.clear();
        m_densitySeen.clear();
        m_stats.densityNeeded   = 0;
        m_stats.densityResident = 0;

        if (!m_pages) return;

        // Reacquire missing halo dependencies through normal admission.
        // Existing refresh slots stay in place, including the shared faces.
        m_densityPriorities.clear();
        const auto demand = [this](PageKey key, VistaDemand priority) {
            const uint32_t lod = pageKeyLod(key);
            const int32_t  cx  = pageKeyX(key), cy = pageKeyY(key), cz = pageKeyZ(key);
            if (lod >= SVO_MAX_LODS || !inGrid(cx, cy, cz)) return;

            BatchChunk chunk;
            chunk.lod = lod;
            chunk.cx  = (uint32_t)cx; chunk.cy = (uint32_t)cy; chunk.cz = (uint32_t)cz;
            chunk.macroIdx = macroIndex(cx, cy, cz);
            chunk.generation = generationOf(chunk.macroIdx, chunk.lod);
            resolveUnit(chunk);

            gatherResidencyNeighbourhood(chunk, m_residencyScratch);

            for (const auto& n : m_residencyScratch) {
                if (!inUnitGrid(lod, n[0], n[1], n[2])) continue;

                // Legacy mip views sample the fine page's mip chain. Only grouped
                // cascades have an independent density key.
                const PageKey pageKey = makePageKey(n[0], n[1], n[2], coarseAt(lod) ? lod : 0u);
                if (priority.priority<255) {
                    auto& rank=m_densityPriorities[pageKey];
                    rank=stronger(rank,priority);
                }
                if (!m_densitySeen.insert(pageKey).second) continue;

                m_densityNeeded.push_back(pageKey);
            }
        };
        for (const auto& operation : m_frame.batch())
            if (!operation.refresh || operation.demand.priority<255)
                demand(operation.addKey,operation.demand);

        // A mesh can outlive its density. On an idle admission tick let the
        // camera restore missing mirrors, protecting the whole visible set
        // from self-eviction. This sweep is independent of edits and revisions.
        if (m_densityNeeded.empty() && m_config.maxChunksPerBatch) {
            for (PageKey key : m_vistaRender.drawKeys())
                if (m_neededSeen.count(key)) demand(key,{});
            if (std::all_of(m_densityNeeded.begin(), m_densityNeeded.end(),
                            [this](auto k){ return m_pages->isResident(k); }))
                m_densityNeeded.clear();
        }

        if (adaptiveTraversal()) {
            // Reserve no pages here. Protect already granted dependencies of
            // the entire camera partition, even during another batch's fills.
            // Every level of the frontier is expanded, including empty memos.
            for (auto c : m_frontier) {
                const auto k=c.key;
                const auto l=pageKeyLod(k);
                visitDensityHalo(pageKeyX(k),pageKeyY(k),pageKeyZ(k),false,[&](int x,int y,int z) {
                    if (!inUnitGrid(l,x,y,z)) return;
                    auto page=makePageKey(x,y,z,coarseAt(l) ? l : 0u);
                    m_densitySeen.insert(page);
                    if (c.demand.priority<255) {
                        auto& rank=m_densityPriorities[page];
                        rank=stronger(rank,c.demand);
                    }
                });
            }
        }
        if (traceDecisions())
            for (const auto& [k,d] : m_densityPriorities)
                tracePage("densityProtected",{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)},
                          d.effective,d.priority);
        m_stats.densityNeeded = static_cast<uint32_t>(m_densityNeeded.size());
    }

    void VirtualGeometryManager::collectFreeSlots() {
        m_freeSlots.clear();
        if (!meshEnabled()) return;

        const render::PingPongMeshCacheStats& vtx = m_ping->stats();

        // A fragmented tail is compactable by promoteScratch. The planner
        // estimates admissions, then publication checks the actual vertex cost.
        const auto slots = meshAdmissionCount(vtx.capacityVertices,vtx.liveVertices,
                                              vtx.liveMeshes,m_config.maxChunksPerBatch);
        m_freeSlots.reserve((size_t)slots);
        for (uint64_t i = 0; i < slots; ++i) m_freeSlots.push_back(m_nextSlotId++);
    }

    void VirtualGeometryManager::resolveUnit(BatchChunk& chunk) const {
        if (!coarseAt(chunk.lod)) {
            chunk.unitIdx = chunk.macroIdx;
            chunk.ux = chunk.cx; chunk.uy = chunk.cy; chunk.uz = chunk.cz;
            return;
        }

        const GroupRef group = coarseGroupOf((int32_t)chunk.cx, (int32_t)chunk.cy, (int32_t)chunk.cz,
                                             chunk.lod, m_gridX, m_gridY, m_gridZ);
        if (!group.valid) {
            chunk.unitIdx = chunk.macroIdx;
            chunk.ux = chunk.cx; chunk.uy = chunk.cy; chunk.uz = chunk.cz;
            return;
        }

        chunk.unitIdx = group.index;
        chunk.ux = group.gx; chunk.uy = group.gy; chunk.uz = group.gz;
    }

    bool VirtualGeometryManager::unitDensityReadable(const BatchChunk& chunk) const {
        if (!m_svo) return true;

        if (!m_sampling[chunk.lod].coarse) {
            const uint32_t* table = m_svo->getHostPageTable();
            if (!table) return true;

            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (chunk.macroIdx >= cells) return true;
            return svoPageIsResident(table[chunk.macroIdx]);
        }

        return svoPageIsResident(m_svo->coarsePageState(chunk.lod, chunk.unitIdx));
    }

    void VirtualGeometryManager::gatherResidencyNeighbourhood(
            const BatchChunk& chunk, std::vector<std::array<int32_t, 3>>& out) const {
        out.clear();

        visitDensityHalo(int32_t(chunk.ux), int32_t(chunk.uy), int32_t(chunk.uz), false,
                         [&](int32_t x, int32_t y, int32_t z) { out.push_back({x, y, z}); });
    }

    bool VirtualGeometryManager::checkRefreshSlots(BatchChunk& chunk, bool snapshot) {
        if (!m_pages) return true;
        gatherResidencyNeighbourhood(chunk, m_residencyScratch);
        const auto lod = coarseAt(chunk.lod) ? chunk.lod : 0u;
        size_t i = 0;
        for (const auto& n : m_residencyScratch) {
            if (!inUnitGrid(chunk.lod, n[0], n[1], n[2])) continue;
            const auto key = makePageKey(n[0], n[1], n[2], lod);
            const auto slot = m_pages->pageOf(key);
            if (snapshot) {
                if (chunk.match.refresh && slot == memory::kInvalidPage) return false;
                chunk.slots.at(i) = slot;
            } else {
                if (chunk.match.refresh) ++m_stats.refreshSlotChecks;
                if (slot != chunk.slots.at(i)) {
                    if (chunk.match.refresh) ++m_stats.refreshSlotChanges;
                    tracePage("slotChange", {lod,n[0],n[1],n[2]}, slot, chunk.contentRevision);
                    return false;
                }
            }
            ++i;
        }
        return true;
    }

    bool VirtualGeometryManager::fillResidency(const BatchChunk& chunk) {
        const uint32_t lod    = chunk.lod;
        const bool     coarse = coarseAt(lod);

        if (!m_pages) return true;
        if (!m_pager && !coarse) return true;

        gatherResidencyNeighbourhood(chunk, m_residencyScratch);

        for (const auto& n : m_residencyScratch) {
            if (!inUnitGrid(lod, n[0], n[1], n[2])) continue;

            const uint32_t unitIdx = unitIndex(lod, n[0], n[1], n[2]);
            ++m_stats.residencyRequests;

            const PageKey dependency = makePageKey(n[0], n[1], n[2], coarse ? lod : 0u);
            if (m_densityPending.count(dependency)) return false;
            if (!m_densityFilled.insert(dependency).second) continue;

            uint32_t page = UINT32_MAX;
            bool refused = false;

            // Pending data defers dependent meshes. Missing permits fallback sampling.
            // A provider may enqueue uploads here. Only deferred window copies
            // return a pointer pair for dispatchResidencyBatch.
            DeferredPageCopy copy;

            const auto report = [&](auto st) {
                if (!wave41Tracing()) return;
                using State = decltype(st);
                const char* event = st == State::Uploaded ? "densityUpload" :
                    st == State::Deferred ? "densityCopy" :
                    st == State::Pending ? "stagingPending" :
                    st == State::ArenaFull ? "densityDenied" :
                    st == State::Invalid ? "cascadeInvalid" :
                    st == State::Missing ? "providerMissing" : nullptr;
                if (event) tracePage(event,{pageKeyLod(dependency),n[0],n[1],n[2]},page,chunk.contentRevision);
            };
            if (coarse) {
                const CoarsePager::BatchedCoarseResidency st =
                    m_coarsePager->makeResidentBatched(lod, unitIdx, page, copy, m_stream);

                report(st);
                refused = (st == CoarsePager::BatchedCoarseResidency::ArenaFull
                        || st == CoarsePager::BatchedCoarseResidency::Pending
                        || st == CoarsePager::BatchedCoarseResidency::Invalid);
                if (st == CoarsePager::BatchedCoarseResidency::Uploaded)
                    m_residencyTablesDirty |= 1u << lod;

                if (st == CoarsePager::BatchedCoarseResidency::Deferred && copy.pending()) {
                    m_residencyGrants.push_back({ copy, lod });
                    m_residencyTablesDirty |= (1u << lod);
                }
            } else {
                const DensityPager::BatchedResidency st = m_pager->makeResidentBatched(
                    n[0], n[1], n[2], page, copy,
                    DensityPager::ResidencyPurpose::BoundarySample, m_stream);

                report(st);
                refused = (st == DensityPager::BatchedResidency::ArenaFull
                        || st == DensityPager::BatchedResidency::Pending
                        || st == DensityPager::BatchedResidency::Invalid);
                if (st == DensityPager::BatchedResidency::Uploaded)
                    m_residencyTablesDirty |= 1u;

                if (st == DensityPager::BatchedResidency::Deferred && copy.pending()) {
                    m_residencyGrants.push_back({ copy, 0u });
                    m_residencyTablesDirty |= 1u;
                } else if (st == DensityPager::BatchedResidency::NeedsComposer) {
                    // Run fine-page composition after deferred copies on the same stream.
                    m_residencyComposePending.push_back({ n[0], n[1], n[2] });
                }
            }

            if (refused) {
                m_densityPending.insert(dependency);
                ++m_stats.residencyRefusals;
                return false;
            }

            ++m_stats.residencyAcquires;
        }
        return true;
    }

    bool VirtualGeometryManager::ensureResidencyBatchCapacity(uint32_t pairs) {
        if (pairs == 0) return true;
        if (pairs <= m_residencyPairCapacity && m_dResidencyPairs != 0) return true;

        releaseResidencyBatch();

        // Reserve for at least one configured batch of full neighborhoods.
        const uint32_t worst = std::max(pairs, m_config.maxChunksPerBatch * kResidencyNeighbours);
        const size_t bytes = (size_t)worst * sizeof(DeferredPageCopy);

        if (cuMemAllocHost(&m_pinnedResidencyPairs, bytes) != CUDA_SUCCESS) {
            m_pinnedResidencyPairs = nullptr;
            LOG_ERROR("[VirtualGeometry] Could not page-lock {} B for the residency batch; "
                      "grants will be issued one at a time.", bytes);
            return false;
        }

        if (cuMemAlloc(&m_dResidencyPairs, bytes) != CUDA_SUCCESS) {
            cuMemFreeHost(m_pinnedResidencyPairs);
            m_pinnedResidencyPairs = nullptr;
            m_dResidencyPairs = 0;
            LOG_ERROR("[VirtualGeometry] Could not take {} B of VRAM for the residency "
                      "batch; grants will be issued one at a time.", bytes);
            return false;
        }

        m_residencyPairCapacity = worst;
        return true;
    }

    void VirtualGeometryManager::releaseResidencyBatch() {
        if (m_dResidencyPairs) { CUDA_CHECK(cuMemFree(m_dResidencyPairs)); m_dResidencyPairs = 0; }
        if (m_pinnedResidencyPairs) {
            CUDA_CHECK(cuMemFreeHost(m_pinnedResidencyPairs));
            m_pinnedResidencyPairs = nullptr;
        }
        m_residencyPairCapacity = 0;
    }

    void VirtualGeometryManager::dispatchResidencyBatch() {
        const uint32_t pairs = static_cast<uint32_t>(m_residencyGrants.size());

        // A withheld mesh can still have issued copies, so even a frame with
        // no estimate may own the pinned array. Fall back to ordered DtoD if busy.
        if (pairs > 0 && m_kCopyPagesBatched && m_residencyCopied
            && traffic::poll(traffic::Density, 104, m_residencyCopied) == CUDA_SUCCESS
            && ensureResidencyBatchCapacity(pairs)) {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "P3: residency dispatch");

            // Uniform page size and absolute device pointers allow one array across LODs.
            DeferredPageCopy* host = static_cast<DeferredPageCopy*>(m_pinnedResidencyPairs);
            for (uint32_t i = 0; i < pairs; ++i) host[i] = m_residencyGrants[i].copy;

            CUDA_CHECK(traffic::h2d(traffic::Staging, 105, m_dResidencyPairs, host,
                                         (size_t)pairs * sizeof(DeferredPageCopy), m_stream));

            // One block per page; 256 threads move 32 KiB as 2048 uint4 in eight
            // coalesced iterations.
            const uint32_t pageBytes = SVO_PAGE_VOXELS;
            m_cuda->launchKernel(m_kCopyPagesBatched,
                                 pairs, 1, 1,
                                 256, 1, 1,
                                 m_stream,
                                 m_dResidencyPairs, pairs, pageBytes);
            traffic::kernelCopy(traffic::Density, 199, uint64_t(pairs) * pageBytes);
            CUDA_CHECK(cuEventRecord(m_residencyCopied, m_stream));

            m_stats.residencyPagesCopied += pairs;
            ++m_stats.residencyDispatches;
        } else if (pairs > 0) {
            // When batching is unavailable, order each copy before the table flush.
            for (const ResidencyGrant& grant : m_residencyGrants) {
                CUDA_CHECK(traffic::d2d(traffic::Density, 106, grant.copy.dst, grant.copy.src,
                                             SVO_PAGE_VOXELS, m_stream));
            }
            m_stats.residencyPagesCopied += pairs;
        }

        if (pairs) {
            auto* fine = m_pager ? m_pager->toroidalCache() : nullptr;
            auto* coarse = m_coarsePager ? m_coarsePager->toroidalCache() : nullptr;
            if (fine) fine->releaseRead(m_stream);
            if (coarse && coarse != fine) coarse->releaseRead(m_stream);
        }
        m_residencyGrants.clear();

        // Compose only against planned slots. Revalidate availability at dispatch,
        // since a layer's bounded RAM cache can have moved since preflight.
        if (m_pager && !m_residencyComposePending.empty()) {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "P3: residency compose");

            for (const std::array<int32_t, 3>& n : m_residencyComposePending) {
                uint32_t page = UINT32_MAX;
                const auto status = m_pager->makeResident(
                    n[0], n[1], n[2], page, m_stream, DensityPager::ResidencyPurpose::BoundarySample);
                if (status == ResidencyStatus::Decoded) tracePage("densityCompose",{0,n[0],n[1],n[2]},page);
                if (status == ResidencyStatus::Missing || status == ResidencyStatus::ArenaFull
                    || status == ResidencyStatus::Invalid) {
                    m_densityPending.insert(makePageKey(n[0], n[1], n[2], 0));
                    ++m_stats.residencyRefusals;
                }
                ++m_stats.residencyComposed;
            }
            m_residencyComposePending.clear();
        }


        // Flush each flagged cascade once. A dirty range may span unchanged entries.
        if (m_residencyTablesDirty != 0 && m_svo) {
            if (m_residencyTablesDirty & 1u) {
                m_svo->flushTableToGPU(m_stream);
                ++m_stats.residencyTableFlushes;
            }
            for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
                if ((m_residencyTablesDirty & (1u << lod)) == 0) continue;
                m_svo->flushCoarseTableToGPU(lod, m_stream);
                ++m_stats.residencyTableFlushes;
            }
            m_residencyTablesDirty = 0;
        }
    }

    void VirtualGeometryManager::evictOne(const GeometryOperation& op) {
        const uint32_t lod = pageKeyLod(op.evictKey);
        const int32_t  cx  = pageKeyX(op.evictKey);
        const int32_t  cy  = pageKeyY(op.evictKey);
        const int32_t  cz  = pageKeyZ(op.evictKey);
        if (lod >= SVO_MAX_LODS || !inGrid(cx, cy, cz)) return;

        const uint32_t macroIdx = macroIndex(cx, cy, cz);

        render::PendingResolution vacated;
        vacated.macroIdx = macroIdx;
        vacated.cx = (uint32_t)cx; vacated.cy = (uint32_t)cy; vacated.cz = (uint32_t)cz;
        vacated.lodMask = static_cast<uint16_t>(1u << lod);

        m_released.clear();
        m_resolution->publish(vacated, m_released);

        // Remove the record first. releaseRun verifies ownership of recycled handles.
        for (const render::ReleasedRun& stale : m_released) {
            m_ping->releaseRun(stale.macroIdx, stale.lod, stale.run.storageTag);
        }

        if (traceDecisions()) traceMesh("evictExchange",op.evictKey,bakedRevision(op.evictKey));
        if (wave41Tracing()) {
            traceMesh("meshReplacement",op.evictKey,m_ping->liveVertices());
            traceMesh("evict", op.evictKey, bakedRevision(op.evictKey));
        }
        m_bakedRevisions.erase(op.evictKey);
        noteJournal(op.evictKey, [](BakeJournalEntry& e) { ++e.evicted; });

        ++m_stats.chunksEvicted;
    }

    void VirtualGeometryManager::applyOperations(const std::vector<GeometryOperation>& ops) {
        m_batch.clear();
        m_committed.clear();
        // Temperature ranks eligible victims. Age alone is not a request
        // for storage. Density and mesh each fund their own replacements.
        if (ops.empty() && m_densityNeeded.empty()) return;

        m_densityFilled.clear();
        m_densityPending.clear();
        const auto* provider = m_pager ? m_pager->provider() : nullptr;
        // A camera fill into free supply and a retained replacement share
        // one immutable packet. The live checks below reject staging races.
        // Never retire a victim against a superseded preview.
        m_refreshFrame = provider && !ops.empty() ? provider->terrain().capturePreview() : nullptr;
        const uint64_t snapshot = provider ? provider->contentGeneration() : 0;
        m_residencyGrants.clear();
        m_residencyComposePending.clear();
        m_residencyTablesDirty = 0;

        if (m_pages && !m_densityNeeded.empty()) {
            {
                PROFILE_CPU_LANE(core::ProfileLane::MainThread, "P3: planResidency");
                const auto budget = std::min(m_stats.densityNeeded,
                    m_config.maxChunksPerBatch * kResidencyNeighbours);
                m_pages->planResidency(m_densityNeeded, budget, m_densityOps,
                    adaptiveTraversal() ? &m_densitySeen : nullptr, &m_densityPriorities);
            }

            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "P3: resident census");

            // This census includes grants awaiting data. fillResidency checks readiness.
            uint32_t resident = 0;
            for (const PageKey key : m_densityNeeded) {
                if (m_pages->isResident(key)) ++resident;
            }
            m_stats.densityResident = resident;
        }

        // Stage additions without unlinking their paired victims. Publication
        // requires a valid promoted run before evicting the matched key.
        m_committed.reserve(ops.size());
        m_batch.reserve(ops.size());

        const size_t capacity = m_batchCapacity;

        const auto withhold = [this](const GeometryOperation& op) {
            if (op.evicts()) ++m_stats.evictionsWithheld;
            if (traceDecisions()) traceMesh(op.refresh ? "deferRefresh" : "deferAdd",
                                            op.addKey, contentRevision(op.addKey));
        };

        {
        PROFILE_CPU_LANE(core::ProfileLane::MainThread, "P3: commit + fillResidency");

        for (const GeometryOperation& op : ops) {
            if (m_batch.size() >= capacity) { withhold(op); continue; }

            const uint32_t lod = pageKeyLod(op.addKey);
            const int32_t  cx  = pageKeyX(op.addKey);
            const int32_t  cy  = pageKeyY(op.addKey);
            const int32_t  cz  = pageKeyZ(op.addKey);
            if (lod >= SVO_MAX_LODS || !inGrid(cx, cy, cz)) { withhold(op); continue; }

            BatchChunk chunk;
            chunk.match    = op;
            chunk.key      = op.addKey;
            chunk.lod      = lod;
            chunk.cx       = (uint32_t)cx;
            chunk.cy       = (uint32_t)cy;
            chunk.cz       = (uint32_t)cz;
            chunk.macroIdx = macroIndex(cx, cy, cz);

            resolveUnit(chunk);
            chunk.generation = generationOf(chunk.macroIdx, chunk.lod);
            chunk.contentRevision = contentRevision(chunk.key);

            if (chunk.contentRevision > snapshot || (op.refresh && !checkRefreshSlots(chunk, true)) ||
                !fillResidency(chunk)) {
                if (op.refresh) ++m_stats.refreshDeferred;
                noteJournal(op.addKey, [](BakeJournalEntry& e) { ++e.residencyRefused; });
                withhold(op);
                continue;
            }

            if (m_refreshFrame && !op.refresh && !op.evicts())
                checkRefreshSlots(chunk, true);
            m_batch.push_back(chunk);
            m_committed.push_back(op);
        }
        }

        // Dispatch deferred toroidal copies and composition on the same stream
        // as the provider uploads, before the table flip and Phase 4 consumption.
        dispatchResidencyBatch();

        // A provider commit may race a batch. Keep the existing mesh and any
        // proposed victim until all samples refer to one published revision.
        const bool changed = provider && provider->contentGeneration() != snapshot;
        if (changed || !m_densityPending.empty()) {
            size_t keep = 0;
            for (size_t i = 0; i < m_batch.size(); ++i) {
                const BatchChunk& chunk = m_batch[i];
                bool incomplete = changed && contentRevision(chunk.key) != chunk.contentRevision;
                if (!m_densityPending.empty()) {
                    // A composition preflight can succeed and the shared RAM sector
                    // can still leave before dispatch. Withhold all users of that page.
                    gatherResidencyNeighbourhood(chunk, m_residencyScratch);
                    const auto lod = coarseAt(chunk.lod) ? chunk.lod : 0u;
                    for (const auto& n : m_residencyScratch) {
                        if (m_densityPending.count(makePageKey(n[0], n[1], n[2], lod))) {
                            incomplete = true;
                            break;
                        }
                    }
                }
                if (incomplete) {
                    if (chunk.match.refresh) ++m_stats.refreshDeferred;
                    withhold(m_committed[i]);
                    continue;
                }
                m_batch[keep] = m_batch[i];
                m_committed[keep++] = m_committed[i];
            }
            m_batch.resize(keep);
            m_committed.resize(keep);
        }

        // Filtering preserves the shared plan's exact order, including
        // fine-to-coarse refresh slices interleaved with admissions.

        m_stats.batchedChunks += m_batch.size();
        if (!m_batch.empty()) m_stats.schedulingLod = m_batch.front().lod;
    }

    void VirtualGeometryManager::noteBudgetEviction(uint32_t macroIdx, uint32_t lod) {
        if (lod >= SVO_MAX_LODS) return;

        ++m_stats.chunksBudgetEvicted;

        uint32_t cx = 0, cy = 0, cz = 0;
        chunkOf(macroIdx, cx, cy, cz);
        if (!inGrid((int32_t)cx, (int32_t)cy, (int32_t)cz)) return;

        const auto key = makePageKey((int32_t)cx, (int32_t)cy, (int32_t)cz, lod);
        // A camera root can also depend on a hidden ancestor inside the
        // finer cascade cutout. Losing it to the governor leaves the same
        // sibling group incomplete, even though holdsUnit excludes it.
        const auto cameraDependency = [&] {
            if (!adaptiveTraversal() || m_vista.holdsUnit(lod,cx,cy,cz)) return true;
            if (!lod) return false;
            for (const auto& c : m_vista.needed()) {
                const auto k = c.key;
                if (pageKeyLod(k) < lod && (pageKeyX(k) >> lod) == (cx >> lod) &&
                    (pageKeyY(k) >> lod) == (cy >> lod) && (pageKeyZ(k) >> lod) == (cz >> lod))
                    return true;
            }
            return false;
        };
        if (m_vistaEnabled && m_hasViewer && m_neededSeen.count(key) && cameraDependency()) {
            for (uint32_t next = lod+1; next < SVO_MAX_LODS; ++next) {
                if (!bakeableAt(next) || !coarseAt(next)) continue;
                m_pendingMinimum = std::max(m_pendingMinimum, next);
                break;
            }
        }
        if (traceDecisions()) traceMesh("evictBudget",key,bakedRevision(key));
        if (wave41Tracing()) {
            traceMesh("meshGovernor",key,m_ping->liveVertices());
            traceMesh("evict", key, bakedRevision(key));
        }
        m_bakedRevisions.erase(key);
        noteJournal(makePageKey((int32_t)cx, (int32_t)cy, (int32_t)cz, lod),
                    [](BakeJournalEntry& e) { ++e.budgetEvicted; });
    }

    UnitQueueStatus VirtualGeometryManager::queueStatusOf(uint32_t lod, int32_t ux,
                                                          int32_t uy, int32_t uz) const {
        UnitQueueStatus out;
        if (lod >= SVO_MAX_LODS || !inUnitGrid(lod, ux, uy, uz)) return out;

        const uint32_t span = coarseGroupSpan(lod);
        const int32_t  cx = ux * static_cast<int32_t>(span);
        const int32_t  cy = uy * static_cast<int32_t>(span);
        const int32_t  cz = uz * static_cast<int32_t>(span);
        if (!inGrid(cx, cy, cz)) return out;

        const PageKey key = makePageKey(cx, cy, cz, lod);

        out.valid         = true;
        out.measuredEmpty = m_emptyPairs.count(key) != 0;

        for (const NeededChunk& chunk : m_needed) {
            if (chunk.key != key) continue;
            out.needed     = true;
            out.guaranteed = chunk.guaranteed;
            out.distSq     = chunk.distSq;
            break;
        }

        for (const AdditionCandidate& candidate : m_frame.additions()) {
            if (candidate.key == key) { out.adding = true; break; }
        }

        for (const auto& candidate : m_frame.refreshes()) {
            if (candidate.key == key) { out.refreshing = true; break; }
        }

        for (const EvictionCandidate& candidate : m_frame.evictions()) {
            if (candidate.key == key) { out.evicting = true; break; }
        }

        for (const BatchChunk& chunk : m_batch) {
            if (chunk.key == key) { out.batching = true; break; }
        }

        const auto journalled = m_journal.find(key);
        if (journalled != m_journal.end()) {
            out.journalKnown = true;
            out.journal      = journalled->second;
        }

        return out;
    }

    bool VirtualGeometryManager::probeUnit(uint32_t lod, int32_t ux, int32_t uy, int32_t uz,
                                           UnitDensityProbe& out) {
        out = UnitDensityProbe{};

        if (!m_cuda || !m_svo || lod >= SVO_MAX_LODS) return false;
        if (!inUnitGrid(lod, ux, uy, uz)) return false;

        out.lod = lod;
        out.ux = ux; out.uy = uy; out.uz = uz;
        out.unitIdx = unitIndex(lod, ux, uy, uz);
        out.coarse  = coarseAt(lod);

        const SvoWorldConfig config = m_svo->getWorldConfig();
        const float baseVoxel = config.getVoxelSizeX();

        out.voxelStep  = coarseWorldStep(baseVoxel, lod);
        out.spanMetres = out.voxelStep * static_cast<float>(kCoarsePageDim);
        out.bandMetres = kDensityBandVoxels * out.voxelStep;

        out.originWorld[0] = coarsePageWorldOrigin(config.worldMin.x, ux, baseVoxel, lod);
        out.originWorld[1] = coarsePageWorldOrigin(config.worldMin.y, uy, baseVoxel, lod);
        out.originWorld[2] = coarsePageWorldOrigin(config.worldMin.z, uz, baseVoxel, lod);

        const uint32_t span = coarseGroupSpan(lod);
        out.anchorCx = ux * static_cast<int32_t>(span);
        out.anchorCy = uy * static_cast<int32_t>(span);
        out.anchorCz = uz * static_cast<int32_t>(span);

        const auto stateNow = [&]() -> uint32_t {
            if (out.coarse) return m_svo->coarsePageState(lod, out.unitIdx);

            const uint32_t* table = m_svo->getHostPageTable();
            if (!table) return SVO_PAGE_EMPTY;
            return table[macroIndex(out.anchorCx, out.anchorCy, out.anchorCz)];
        };

        out.pageStateBefore = stateNow();
        out.pageState       = out.pageStateBefore;
        out.residentBefore  = svoPageIsResident(out.pageStateBefore);

        // Observation cannot grant a slot, promote a ghost, or trigger streaming.
        out.residentAfter = out.residentBefore;
        out.pageIndex = out.residentAfter ? out.pageState : UINT32_MAX;
        if (!out.residentAfter) {
            out.valid = true;
            return true;
        }

        const auto s = m_svo->samplingFor(lod);

        std::vector<uint8_t> density;
        if (out.residentAfter && s.pool != 0 && s.dim == kCoarsePageDim) {
            density.resize(kCoarsePageBytes);
            const CUdeviceptr src = s.pool
                                  + static_cast<size_t>(out.pageIndex) * kCoarsePageBytes;
            out.pageRead = traffic::d2h(traffic::Density, 107, density.data(), src, kCoarsePageBytes, m_stream)
                               == CUDA_SUCCESS && traffic::streamSync(traffic::Mesh, 108, m_stream) == CUDA_SUCCESS;
        }

        if (out.pageRead) {
            const uint32_t dim = kCoarsePageDim;
            const auto at = [&](uint32_t lx, uint32_t ly, uint32_t lz) -> uint8_t {
                return density[(size_t)ly * dim * dim + (size_t)lz * dim + lx];
            };

            out.samples = kCoarsePageBytes;

            uint64_t total = 0;
            for (uint32_t ly = 0; ly < dim; ++ly) {
                for (uint32_t lz = 0; lz < dim; ++lz) {
                    for (uint32_t lx = 0; lx < dim; ++lx) {
                        const uint8_t d = at(lx, ly, lz);
                        total += d;

                        if (d < out.minDensity) out.minDensity = d;
                        if (d > out.maxDensity) {
                            out.maxDensity = d;
                            out.maxAt[0] = (int32_t)lx;
                            out.maxAt[1] = (int32_t)ly;
                            out.maxAt[2] = (int32_t)lz;
                        }

                        if (d > kDensityIsovalue) {
                            ++out.aboveIso;

                            const int32_t at[3] = { (int32_t)lx, (int32_t)ly, (int32_t)lz };
                            for (int axis = 0; axis < 3; ++axis) {
                                if (out.occupiedMin[axis] < 0 || at[axis] < out.occupiedMin[axis]) {
                                    out.occupiedMin[axis] = at[axis];
                                }
                                if (at[axis] > out.occupiedMax[axis]) out.occupiedMax[axis] = at[axis];
                            }
                        }
                        if (d == kDensityIsovalue) ++out.atIso;
                        if (d == 0)                ++out.saturatedEmpty;
                        if (d == 255)              ++out.saturatedSolid;
                    }
                }
            }
            out.meanDensity = static_cast<double>(total) / static_cast<double>(out.samples);

            // Quantization limits distance estimates to the stored band. The
            // maximum sample cannot measure a surface between lattice points.
            out.nearestSurfaceMetres =
                (out.maxDensity > kDensityIsovalue)
                    ? 0.0f
                    : (static_cast<float>(kDensityIsovalue) - static_cast<float>(out.maxDensity))
                      / static_cast<float>(kDensityIsovalue) * out.bandMetres;

            // Restrict this count to edges and cells wholly inside the page.
            for (uint32_t ly = 0; ly < dim; ++ly) {
                for (uint32_t lz = 0; lz < dim; ++lz) {
                    for (uint32_t lx = 0; lx < dim; ++lx) {
                        const bool inA = at(lx, ly, lz) > kDensityIsovalue;

                        if (lx + 1 < dim) {
                            ++out.interiorEdges;
                            if (inA != (at(lx + 1, ly, lz) > kDensityIsovalue)) ++out.crossingEdges;
                        }
                        if (ly + 1 < dim) {
                            ++out.interiorEdges;
                            if (inA != (at(lx, ly + 1, lz) > kDensityIsovalue)) ++out.crossingEdges;
                        }
                        if (lz + 1 < dim) {
                            ++out.interiorEdges;
                            if (inA != (at(lx, ly, lz + 1) > kDensityIsovalue)) ++out.crossingEdges;
                        }
                    }
                }
            }

            for (uint32_t ly = 0; ly + 1 < dim; ++ly) {
                for (uint32_t lz = 0; lz + 1 < dim; ++lz) {
                    for (uint32_t lx = 0; lx + 1 < dim; ++lx) {
                        ++out.interiorCells;

                        uint32_t inside = 0;
                        for (uint32_t c = 0; c < 8; ++c) {
                            const uint32_t cx = lx + (c & 1u);
                            const uint32_t cy = ly + ((c >> 1) & 1u);
                            const uint32_t cz = lz + ((c >> 2) & 1u);
                            if (at(cx, cy, cz) > kDensityIsovalue) ++inside;
                        }
                        if (inside != 0 && inside != 8) ++out.crossingCells;
                    }
                }
            }
        }

        // Keep diagnostic estimates on separate buffers from any in-flight batch.
        if (s.pool != 0 && s.pageTable != 0 && s.dim != 0) {
            CUdeviceptr dRequest = 0, dCells = 0, dVertices = 0;
            if (cuMemAlloc(&dRequest, sizeof(McChunkRequest)) == CUDA_SUCCESS &&
                cuMemAlloc(&dCells, sizeof(uint32_t)) == CUDA_SUCCESS &&
                cuMemAlloc(&dVertices, sizeof(uint32_t)) == CUDA_SUCCESS) {

                const McChunkRequest request = {
                    static_cast<uint16_t>(ux), static_cast<uint16_t>(uy),
                    static_cast<uint16_t>(uz), static_cast<uint16_t>(lod)
                };

                CUDA_CHECK(traffic::h2d(traffic::Mesh, 109, dRequest, &request, sizeof(request), m_stream));
                CUDA_CHECK(cuMemsetD32Async(dCells, 0, 1, m_stream));
                CUDA_CHECK(cuMemsetD32Async(dVertices, 0, 1, m_stream));

                const uint32_t block = (s.dim < 16) ? s.dim : 16;
                m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                    1, 1, 1,  block, block, 1,  m_stream,
                    dRequest, 0u, 1u,
                    s.pageTable, s.pool,
                    s.gridX, s.gridY, s.gridZ, static_cast<int>(s.dim),
                    dCells, dVertices,
                    s.parents, s.parentCount);

                CUDA_CHECK(traffic::d2h(traffic::Mesh, 110, &out.kernelCells, dCells, sizeof(uint32_t), m_stream));
                CUDA_CHECK(traffic::d2h(traffic::Mesh, 111, &out.kernelVertices, dVertices, sizeof(uint32_t), m_stream));
                CUDA_CHECK(traffic::streamSync(traffic::Mesh, 112, m_stream));
                out.kernelRan = true;
            }

            if (dRequest)  cuMemFree(dRequest);
            if (dCells)    cuMemFree(dCells);
            if (dVertices) cuMemFree(dVertices);
        }

        out.valid = true;
        return true;
    }

    void VirtualGeometryManager::flipTables() {
        if (meshEnabled()) m_ping->publishTable(m_stream);
        if (m_svo) {
            m_svo->flipPageTables(m_stream);
            // Resolve the new front and its parent pointers before Phase 4 reads it.
            m_svo->refreshParentChains(m_stream);
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod)
                m_sampling[lod] = m_svo->samplingFor(lod);
        }
    }

    void VirtualGeometryManager::dispatchEstimate() {
        const uint32_t entries = static_cast<uint32_t>(m_batch.size());
        if (entries == 0) return;

        if (!m_hostRequests || entries > m_batchCapacity) return;

        // Estimate and mesh must use the same sampling views from the latest table flip.
        uploadLodSampling();

        {
            PROFILE_CPU("est: build requests");
            for (uint32_t i = 0; i < entries; ++i) {
                const BatchChunk& chunk = m_batch[i];
                m_hostRequests[i] = {
                    static_cast<uint16_t>(chunk.ux), static_cast<uint16_t>(chunk.uy),
                    static_cast<uint16_t>(chunk.uz), static_cast<uint16_t>(chunk.lod)
                };
            }
        }

        // Start device timing after the host request array is ready.
        PROFILE_GPU_CUDA(&m_gpuProfiler, "MC Estimate", m_stream);

        {
            PROFILE_CPU("est: upload requests");
            CUDA_CHECK(traffic::h2d(traffic::Mesh, 113, m_dRequests, m_hostRequests,
                                         entries * sizeof(McChunkRequest), m_stream));
            CUDA_CHECK(cuMemsetD32Async(m_dCells,    0, entries, m_stream));
            CUDA_CHECK(cuMemsetD32Async(m_dVertices, 0, entries, m_stream));
        }

        {
            // One launch reads per-LOD sampling views for the full batch.
            PROFILE_CPU("est: launches");

            // Threads outside smaller cascade dimensions contribute zero.
            constexpr uint32_t kEstimateBlock = 16;

            // mc.cu carries its own copy of this bound (kMcMaxLodSamplings) because the
            // batched kernel indexes the sampling table on the DEVICE. If the two ever
            // disagree the kernel silently drops the cascades past its own limit.
            static_assert(SVO_MAX_LODS == 11,
                          "kMcMaxLodSamplings in src/kernels/mc.cu must match SVO_MAX_LODS");

            m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_batched_kernel",
                entries, 1, 1,  kEstimateBlock, kEstimateBlock, 1,  m_stream,
                m_dRequests, m_dLodSampling, entries,
                m_dCells, m_dVertices);
            if (traceDecisions())
                for (const auto& c : m_batch)
                    traceMesh(c.match.refresh ? "dispatchRefresh" : "dispatchAdd", c.key, c.contentRevision);
        }

        {
            PROFILE_CPU("est: readback");
            CUDA_CHECK(traffic::d2h(traffic::Mesh, 114, m_hostCells,    m_dCells,
                                         entries * sizeof(uint32_t), m_stream));
            CUDA_CHECK(traffic::d2h(traffic::Mesh, 115, m_hostVertices, m_dVertices,
                                         entries * sizeof(uint32_t), m_stream));
            CUDA_CHECK(cuEventRecord(m_estimateDone, m_stream));
        }
    }

    void VirtualGeometryManager::uploadLodSampling() {
        if (!m_hostSampling) return;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const SvoManager::LodSampling& s = m_sampling[lod];
            m_hostSampling[lod].pageTable   = s.pageTable;
            m_hostSampling[lod].pool        = s.pool;
            m_hostSampling[lod].parents     = s.parents;
            m_hostSampling[lod].gridX       = s.gridX;
            m_hostSampling[lod].gridY       = s.gridY;
            m_hostSampling[lod].gridZ       = s.gridZ;
            m_hostSampling[lod].dim         = s.dim;
            m_hostSampling[lod].parentCount = s.parentCount;
        }

        CUDA_CHECK(traffic::h2d(traffic::Mesh, 116, m_dLodSampling, m_hostSampling,
                                     SVO_MAX_LODS * sizeof(McLodSampling), m_stream));
    }

    void VirtualGeometryManager::flushMeshWave() {
        if (m_batchChunks.empty()) return;

        const uint32_t chunkCount = static_cast<uint32_t>(m_batchChunks.size());
        const uint32_t totalCells =
            m_batchChunks.back().cellBase + m_batchChunks.back().cellCapacity;


        // chunkCount+1 entries so the owner search has an upper bound to stop against.
        m_cellBase.clear();
        for (const McBatchChunk& c : m_batchChunks) m_cellBase.push_back(c.cellBase);
        m_cellBase.push_back(totalCells);

        // Measure one wave after constructing the host offsets.
        PROFILE_GPU_CUDA(&m_gpuProfiler, "MC Wave", m_stream);

        CUDA_CHECK(traffic::h2d(traffic::Mesh, 117, m_dBatchChunks, m_batchChunks.data(),
                                     (size_t)chunkCount * sizeof(McBatchChunk), m_stream));
        CUDA_CHECK(traffic::h2d(traffic::Mesh, 118, m_dCellBase, m_cellBase.data(),
                                     m_cellBase.size() * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuMemsetD32Async(m_dCellCounts, 0, chunkCount, m_stream));

        // 16x16 whatever the cascade's dim: the extract strides its own loops, so a block
        // wider than the chunk idles the surplus threads rather than reading out of bounds.
        {
            PROFILE_GPU_CUDA(&m_gpuProfiler, "Extract cells", m_stream);
            m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_batched_kernel",
                chunkCount, 1, 1,  16, 16, 1,  m_stream,
                m_dBatchChunks, chunkCount, m_dLodSampling, m_dCellList, m_dCellCounts);
        }

        uint64_t meshLaunches = 0;
        {
            PROFILE_GPU_CUDA(&m_gpuProfiler, "Count + scan + generate", m_stream);
            meshLaunches = m_mesher.generateBatchAsync(
                m_dCellList, totalCells, m_dCellBase, m_dCellCounts,
                m_dBatchChunks, chunkCount, m_dLodSampling, m_stream);
        }

        for (const auto& entry : m_waveTrace) {
            tracePage(entry.refresh ? "meshDispatchRefresh" : "meshDispatchAdd",
                      entry.key,entry.slot,entry.revision);
            m_meshTrace.push_back(entry);
        }
        m_waveTrace.clear();

        // memset + extract here; the count, the scan and the generate are the mesher's count.
        m_stats.meshLaunches += 2 + meshLaunches;
        m_stats.meshWaveCells = std::max(m_stats.meshWaveCells, (uint64_t)totalCells);
        ++m_stats.meshWaves;

        m_batchChunks.clear();
    }

    void VirtualGeometryManager::meshOperations(const std::vector<GeometryOperation>&) {
        if (m_batch.empty()) return;

        // A failed pinned allocation leaves the estimate arrays unavailable.
        if (!m_hostRequests || !m_hostCells || !m_hostVertices) {
            m_batch.clear();
            return;
        }

        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Dispatch estimate");
            if (wave41Tracing())
                for (const auto& c : m_batch)
                    if (c.match.refresh) traceMesh("refresh", c.key, c.contentRevision);
            dispatchEstimate();
        }

        // This batch retains the sampling table and its pinned request/count
        // storage until a later update observes the event. No new residency
        // writes or page-table flips may overtake the continuation.
        if (!m_pages && !m_pager && !m_coarsePager) {
            // The standalone unpaged bake API owns no residency continuation.
            // Its caller may replace the source on return. Wait only for this
            // batch's counts. The streaming editor always uses the event poll.
            CUDA_CHECK(traffic::eventSync(traffic::Mesh, 119, m_estimateDone));
            finishEstimate();
        } else m_estimateInFlight = true;
    }

    void VirtualGeometryManager::traceCompletedMesh() {
        for (const auto& entry : m_meshTrace)
            tracePage(entry.refresh ? "meshCompleteRefresh" : "meshCompleteAdd",
                      entry.key,entry.slot,entry.revision);
        m_meshTrace.clear();
    }

    void VirtualGeometryManager::finishEstimate() {
        // All previous mesh waves preceded this estimate on m_stream.
        traceCompletedMesh();
        if (traceDecisions())
            for (const auto& c : m_batch)
                traceMesh(c.match.refresh ? "completeRefresh" : "completeAdd",c.key,c.contentRevision);
        // The estimate event is complete. Order its validation and promotion
        // against authoring publications. No device completion wait here.
        const auto* provider = m_pager ? m_pager->provider() : nullptr;
        const auto start = wave41Tracing() ? wave41Micros() : 0;
        auto gate = provider ? provider->terrain().holdPublication() : std::unique_lock<std::mutex>{};
        if (start) tracePage("publicationWait", {}, 0, wave41Micros()-start);
        const auto frame = std::move(m_refreshFrame);
        // Consume counts by original index before compacting the surviving
        // entries. A moving camera may have dropped the addition or regained
        // its intended victim. A provider commit can supersede individual halos.
        size_t keep = 0;
        for (size_t i = 0; i < m_batch.size(); ++i) {
            BatchChunk& chunk = m_batch[i];
            // The density bindings and the retained preview belong to one
            // camera packet. A later input on the same stroke is already queued
            // for the next packet. Withdrawal or commit revokes the frame.
            const auto* sampled = frame && canLatchPreview(chunk.match, bakedRevision(chunk.key),
                                                          chunk.contentRevision) ? frame.get() : nullptr;
            if ((chunk.match.refresh && !needsRefresh(chunk.key)) ||
                ((chunk.match.refresh || sampled) && !checkRefreshSlots(chunk, false)) ||
                !estimateStillWanted(chunk.match, m_neededSeen,
                                     chunk.generation, generationOf(chunk.macroIdx, chunk.lod),
                                     chunk.contentRevision, contentRevision(chunk.key, sampled))) {
                if (chunk.match.evicts()) ++m_stats.evictionsWithheld;
                if (chunk.match.refresh) ++m_stats.refreshDeferred;
                ++m_stats.estimateDiscardedChunks;
                if (traceDecisions()) {
                    traceMesh("estimateReject", chunk.key, chunk.contentRevision);
                    traceMesh("estimateCurrent", chunk.key, contentRevision(chunk.key));
                }
                continue;
            }

            chunk.cells    = std::min(m_hostCells[i], m_config.maxCellsPerChunk);
            chunk.vertices = m_hostVertices[i];
            if (chunk.vertices) {
                chunk.pending = m_ping->appendMesh(chunk.macroIdx, chunk.lod, chunk.vertices);
                if (wave41Tracing()) traceMesh(!chunk.pending.valid() ? "scratchDenied" :
                    chunk.match.refresh ? "scratchRefresh" : "scratchAdd", chunk.key, chunk.vertices);
                if (!chunk.pending.valid()) {
                    ++m_stats.allocFailures;
                    if (chunk.match.evicts()) ++m_stats.evictionsWithheld;
                }
            }
            if (keep != i) m_batch[keep] = chunk;
            ++keep;
        }
        m_batch.resize(keep);
        if (!keep) return;
        const uint32_t entries = static_cast<uint32_t>(keep);

        // Poll the previous batch's events before reusing them.
        if (m_meshBegin && m_meshEnd && traffic::poll(traffic::Mesh, 120, m_meshEnd) == CUDA_SUCCESS) {
            float ms = 0.0f;
            if (cuEventElapsedTime(&ms, m_meshBegin, m_meshEnd) == CUDA_SUCCESS) {
                const uint64_t micros = static_cast<uint64_t>(ms * 1000.0f);
                m_stats.meshGpuMicros = micros;
                if (micros > m_stats.meshGpuMicrosPeak) {
                    m_stats.meshGpuMicrosPeak = micros;
                    m_stats.meshGpuPeakChunks = m_prevBatchChunks;
                    m_stats.meshGpuPeakCells  = m_prevBatchCells;
                }
                m_stats.meshGpuMicrosTotal += micros;
            }
        }
        if (m_meshBegin) CUDA_CHECK(cuEventRecord(m_meshBegin, m_stream));

        const auto issueStart = std::chrono::steady_clock::now();

        uint32_t batchChunks = 0, batchCells = 0;
        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Issue mesh waves");

            m_batchChunks.clear();
            uint32_t placed = 0;

            for (uint32_t i = 0; i < entries; ++i) {
                BatchChunk& chunk = m_batch[i];
                if (chunk.cells == 0) continue;

                const CUdeviceptr writeAddress  = chunk.pending.writeAddress;
                const uint32_t    writeCapacity = chunk.pending.vertexCount;

                // A failed reservation must consume no cell slice or vertex writes.
                if (writeAddress == 0 || writeCapacity == 0) continue;

                const SvoManager::LodSampling& s = m_sampling[chunk.lod];
                if (!s.pageTable || !s.pool || s.dim == 0) continue;

                const bool arenaFull = placed + chunk.cells > m_cellArenaCells;
                const bool waveFull   = m_config.maxChunksPerWave != 0
                                     && m_batchChunks.size() >= m_config.maxChunksPerWave;

                if (arenaFull || waveFull) {
                    flushMeshWave();
                    placed = 0;
                }

                if (!unitDensityReadable(chunk)) chunk.plugged = true;

                McBatchChunk entry;
                entry.writeVertices = writeAddress;
                entry.writeCapacity = writeCapacity;
                entry.cellBase      = placed;
                entry.cellCapacity  = chunk.cells;
                entry.cx  = static_cast<uint16_t>(chunk.ux);
                entry.cy  = static_cast<uint16_t>(chunk.uy);
                entry.cz  = static_cast<uint16_t>(chunk.uz);
                entry.lod = static_cast<uint16_t>(chunk.lod);

                if (wave41Tracing())
                    traceMesh(chunk.match.refresh ? "bakeRefresh" : "bakeAdd",chunk.key,chunk.contentRevision);
                m_batchChunks.push_back(entry);
                if (traceDecisions()) {
                    const auto density=makePageKey(chunk.ux,chunk.uy,chunk.uz,coarseAt(chunk.lod)?chunk.lod:0u);
                    m_waveTrace.push_back({{chunk.lod,int32_t(chunk.ux),int32_t(chunk.uy),int32_t(chunk.uz)},
                                          m_pages ? m_pages->pageOf(density) : UINT32_MAX,
                                          chunk.contentRevision,chunk.match.refresh});
                }
                placed += chunk.cells;

                ++batchChunks;
                batchCells += chunk.cells;
                ++m_stats.meshedChunks;
            }

            flushMeshWave();
        }

        m_prevBatchChunks = batchChunks;
        m_prevBatchCells  = batchCells;

        if (m_meshEnd) CUDA_CHECK(cuEventRecord(m_meshEnd, m_stream));

        const uint64_t issueMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - issueStart).count());

        m_stats.meshIssueMicros += issueMicros;
        m_stats.meshIssuePeakMicros = std::max(m_stats.meshIssuePeakMicros, issueMicros);

        ++m_stats.meshingDispatches;

        const render::PromoteResult promoted = m_ping->promoteScratch(m_stream);
        m_stats.allocFailures += promoted.meshesRefused;

        // A live slice keeps its offset until pressure promotion needs the
        // tail. Reclaim holes there, once the new run sizes are known.
        m_ping->sampleCompactTiming();

        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Publish batch");
            publishBatch();
        }

        m_ping->publishTable(m_stream);
    }

    void VirtualGeometryManager::publishBatch() {
        m_publishOrder.clear();
        m_publishing.clear();

        for (const BatchChunk& chunk : m_batch) {
            auto [it, fresh] = m_publishing.try_emplace(chunk.macroIdx);
            if (fresh) {
                it->second.macroIdx = chunk.macroIdx;
                it->second.cx       = chunk.cx;
                it->second.cy       = chunk.cy;
                it->second.cz       = chunk.cz;
                it->second.lodMask  = 0;

                // Publish the generation observed when the batch was assembled.
                it->second.generation = chunk.generation;
                m_publishOrder.push_back(chunk.macroIdx);
            }

            const uint16_t bit = static_cast<uint16_t>(1u << chunk.lod);

            const render::MeshRun published =
                m_ping->publishedRun(chunk.pending, chunk.macroIdx, chunk.lod);
            if (wave41Tracing() && published.valid()) {
                const auto l=chunk.lod;
                tracePage(chunk.match.refresh ? "runRefresh" : "runAdd",
                          {l,int(chunk.ux),int(chunk.uy),int(chunk.uz)},published.storageTag,chunk.vertices);
            }

            if (m_config.traceHoles) {
                TraceBatched outcome;
                outcome.addKey    = chunk.key;
                outcome.vertices  = chunk.vertices;
                outcome.published = published.valid() ? 1u : 0u;

                for (const GeometryOperation& op : m_committed) {
                    if (op.addKey == chunk.key) { outcome.evictKey = op.evictKey; break; }
                }
                m_batchOutcome.push_back(outcome);
            }

            noteJournal(chunk.key, [&chunk, &published](BakeJournalEntry& e) {
                ++e.batched;
                e.lastCells    = chunk.cells;
                e.lastVertices = chunk.vertices;
                e.plugged      = e.plugged || chunk.plugged;
                if (chunk.vertices == 0)         ++e.measuredEmpty;
                else if (!chunk.pending.valid()) ++e.allocFailed;
                if (published.valid())           ++e.published;
            });

            // Only an estimate of zero vertices establishes an empty result.
            if (chunk.vertices == 0) {
                m_emptyPairs.insert(chunk.key);
                if (traceDecisions()) traceMesh("installEmpty",chunk.key,chunk.contentRevision);
            }

            if (wave41Tracing()) traceMesh(published.valid() ? "meshCommit" :
                !chunk.vertices ? "meshEmpty" : "meshDenied",chunk.key,chunk.vertices);
            // Omit refused replacements from the mask to preserve the existing run.
            if (!published.valid() && chunk.vertices != 0) {
                noteJournal(chunk.key, [](BakeJournalEntry& e) { ++e.withheld; });
                if (chunk.match.refresh) ++m_stats.refreshDeferred;
                ++m_stats.publishesWithheld;
                continue;
            }

            if (published.valid()) m_emptyPairs.erase(chunk.key);
            // The camera and the physical load can change during the estimate.
            // A proposed exchange is not authority to revoke a newly needed run.
            if (chunk.match.evicts() && published.valid() &&
                requiresMeshVictim(m_ping->capacityVertices(),m_ping->liveVertices(),
                                   m_neededSeen.count(chunk.match.evictKey) != 0))
                evictOne(chunk.match);
            if (chunk.match.refresh) ++m_stats.refreshed;
            if (wave41Tracing() && (chunk.match.refresh || published.valid()))
                traceMesh(chunk.match.refresh ? "publish" : "add", chunk.key, chunk.contentRevision);
            if (chunk.contentRevision) m_bakedRevisions[chunk.key] = chunk.contentRevision;
            else m_bakedRevisions.erase(chunk.key);
            it->second.lodMask |= bit;
            it->second.lod[chunk.lod] = published;
            if (chunk.plugged) it->second.fallbackMask |= bit;

            ++m_stats.bakedAtLod[chunk.lod];
        }

        for (const uint32_t macroIdx : m_publishOrder) {
            // An all-withheld batch must not publish an empty record.
            if (m_publishing[macroIdx].lodMask == 0) continue;

            m_released.clear();
            m_resolution->publish(m_publishing[macroIdx], m_released);

            for (const render::ReleasedRun& stale : m_released) {
                const auto& replacement = m_publishing.at(macroIdx).lod[stale.lod];
                if (replacement.valid() && replacement.storageTag == stale.run.storageTag) continue;
                m_ping->releaseRun(stale.macroIdx, stale.lod, stale.run.storageTag);
            }

            if (m_resolution->find(macroIdx)) ++m_stats.chunksBaked;
            else                              ++m_stats.chunksEmpty;
        }
    }

    void VirtualGeometryManager::reconcileMeshPressure() {
        // Rebuild the partition when the coverage floor changes. A parent
        // must not overlap a partial set of children.
        auto floor = std::max(m_minimumLod, m_pendingMinimum);
        if (adaptiveTraversal()) {
            // The allocator can also saturate without triggering a sweep.
            // Back off only for sustained, uncovered Vista demand.
            const bool starved = m_frame.stats().bound == MatchBound::Supply &&
                m_vistaRender.stats().holes && m_frame.batch().empty();
            m_starvedFrames = starved ? m_starvedFrames+1 : 0;
            if (m_starvedFrames >= 8) {
                for (auto l=floor+1; l<SVO_MAX_LODS; ++l)
                    if (bakeableAt(l) && coarseAt(l)) { floor=l; break; }
                m_starvedFrames = 0;
            } else if (!m_pendingMinimum && floor && m_adaptive.recoverFloor()) {
                for (auto l=floor; l-- > 0;)
                    if (bakeableAt(l)) { floor=l; break; }
            }
        } else if (!m_pendingMinimum && floor && m_ping &&
            uint64_t(m_ping->liveVertices()) * 2 < m_ping->capacityVertices()) floor = 0;
        m_pendingMinimum = 0;
        if (floor == m_minimumLod) return;
        m_minimumLod = floor;
        m_vistaRender.clear();
        m_vista.setLiveLodMask(m_liveLodMask & (~0u << floor));
        if (m_hasViewer) m_vista.update(m_viewerX, m_viewerY, m_viewerZ);
        LOG_INFO("[VirtualGeometry] Camera mesh coverage floor L{} after capacity reconciliation", floor);
    }

    void VirtualGeometryManager::update() {
        if (!isReady()) return;

        PROFILE_CPU_LANE(core::ProfileLane::MainThread, "VirtualGeometry::update");

        // Poll completed zones before opening this frame's profiling block.
        m_gpuProfiler.collect();
        m_gpuProfiler.beginFrame(core::Profiler::get().currentFrame(), m_stream);

        // Cleared by the frame: the trace is a frame-level record of what Phase 4 did.
        m_batchOutcome.clear();

        ++m_stats.updateTicks;
        const auto previousChecks = m_stats.refreshSlotChecks;
        const auto previousDeferred = m_stats.refreshDeferred;

        const auto tickStart = std::chrono::steady_clock::now();

        if (!m_meshTrace.empty() && m_meshEnd && cuEventQuery(m_meshEnd)==CUDA_SUCCESS)
            traceCompletedMesh();
        uint64_t continuationMicros = 0;
        if (m_estimateInFlight) {
            const CUresult state = traffic::poll(traffic::Mesh, 121, m_estimateDone);
            if (state != CUDA_SUCCESS) {
                if (state != CUDA_ERROR_NOT_READY) CUDA_CHECK(state);
                // One bounded batch in flight. Preserve the previous front and
                // avoid writing either the pinned block or sampled pages.
                tracePage("feedbackDeferred",{},uint32_t(m_visibleScratch.size()),m_stats.updateTicks);
                ++m_stats.estimateDeferredFrames;
                m_stats.updateCpuMicros = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - tickStart).count());
                m_gpuProfiler.endFrame();
                return;
            }
        }
        reconcileMeshPressure();
        if (adaptiveTraversal()) {
            const auto& w=m_svo->getWorldConfig();
            const auto pitch=w.getVoxelSizeX();
            selectAdaptiveSplits((m_viewerX-w.worldMin.x)/pitch,(m_viewerY-w.worldMin.y)/pitch,
                                 (m_viewerZ-w.worldMin.z)/pitch);
        }
        m_ping->beginFrame();
        if (m_estimateInFlight) {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Phase 4: finish estimate");
            m_estimateInFlight = false;
            buildNeeded();
            finishEstimate();
            continuationMicros = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - tickStart).count());
        }

        const auto phase1Start = std::chrono::steady_clock::now();
        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Phase 1: build queues");
            buildNeeded();
            m_frame.phase1(m_needed, *this);
            if (traceDecisions()) {
                // Include dormant dirty runs and measured-empty pages even
                // when the camera does not request them. Diagnostic only.
                std::vector<ResidentPageView> resident;
                collectResidentPages(resident);
                for (const auto& r : resident)
                    if (needsRefresh(r.key)) traceMesh("dirty", r.key, contentRevision(r.key));
                for (auto k : m_emptyPairs)
                    if (needsRefresh(k)) traceMesh("dirty", k, contentRevision(k));
                for (const auto& c : m_frame.refreshes())
                    traceMesh("dirtyNeed", c.key, contentRevision(c.key));
                for (const auto& c : m_needed) traceMesh("need", c.key, 0);
                for (const auto& c : m_frame.additions()) traceMesh("request", c.key, 0);
            }
        }
        m_stats.phase1CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase1Start).count());

        const auto phase2Start = std::chrono::steady_clock::now();
        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Phase 2: zip the batch");
            collectFreeSlots();
            VoxelChunkKey tip;
            const auto* provider = m_pager ? m_pager->provider() : nullptr;
            const auto focus = provider && provider->terrain().previewFocus(tip)
                ? makePageKey(tip.x, tip.y, tip.z, 0) : kInvalidPageKey;
            uint32_t grouped = m_pages ? 0u : UINT32_MAX;
            if (m_pages)
                for (uint32_t l=0; l<SVO_MAX_LODS; ++l)
                    if (coarseAt(l)) grouped |= 1u << l;
            // One camera admission is a logical mesh. The density adapter
            // separately acquires the format-specific border dependencies.
            const auto admissions = adaptiveTraversal()
                ? std::min(m_config.maxChunksPerBatch, kCameraAdmissionsPerFrame)
                : m_config.maxChunksPerBatch;
            m_frame.phase2(m_freeSlots, admissions, requestCapacity(), focus, grouped,
                           m_pages ? kRefreshesPerFrame : SIZE_MAX, adaptiveTraversal() ? &m_selected : nullptr);
            if (traceDecisions()) traceVistaPlan(m_frame, grouped);
            if (traceDecisions()) {
                // Both phases have run, but no ledger mutations have been issued.
                const auto record = [&](const char* event, PageKey k, uint32_t cost, uint64_t value) {
                    const auto l = pageKeyLod(k);
                    const auto shift = coarseAt(l) ? l : 0u;
                    tracePage(event, {l,pageKeyX(k)>>shift,pageKeyY(k)>>shift,pageKeyZ(k)>>shift},cost,value);
                };
                tracePage("replayStart",{},admissions,m_stats.updateTicks);
                unsigned mask=0;
                for (unsigned l=0; l<SVO_MAX_LODS; ++l)
                    if (coarseAt(l)) mask |= 1u << l;
                tracePage("replayGrouped",{},mask);
                tracePage("replayFree",{},uint32_t(m_freeSlots.size()),requestCapacity());
                tracePage("replayClock",{},!m_minimumLod && m_ping->liveVertices() < .80f*m_ping->capacityVertices(),
                          m_resolution->selectionTick());
                if (focus != kInvalidPageKey) record("replayFocus",focus,0,0);
                for (auto c : m_needed) {
                    uint32_t distance;
                    std::memcpy(&distance,&c.distSq,sizeof(distance));
                    record("replayNeed",c.key,c.guaranteed,distance);
                }
                std::vector<ResidentPageView> live;
                collectResidentPages(live);
                for (const auto& r : live) {
                    const auto& run = m_resolution->find(r.slot)->lod[pageKeyLod(r.key)];
                    record("replayLive",r.key,run.vertexCount,r.lastVisibleFrame);
                    if (needsRefresh(r.key)) record("replayDirty",r.key,0,contentRevision(r.key));
                }
                for (auto k : m_emptyPairs) {
                    record("replayEmpty",k,0,bakedRevision(k));
                    if (needsRefresh(k)) record("replayDirty",k,0,contentRevision(k));
                }
                for (auto k : m_selected)
                    tracePage("replaySelected",{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)});
                unsigned order=0;
                for (const auto& op : m_frame.batch())
                    record(op.refresh ? "replayRefresh" : "replayAdmit",op.addKey,order++,0);
            }
            buildDensityNeeded();
        }
        m_stats.phase2CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase2Start).count());

        const auto phase3Start = std::chrono::steady_clock::now();
        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Phase 3: residency");
            m_frame.phase3(*this);
            // Capture readiness only after the pagers and revision guards
            // have run. The replay consumes it as input, never as priority.
            if (traceDecisions()) {
                for (const auto& op : m_frame.batch())
                    if (std::none_of(m_committed.begin(),m_committed.end(),
                                     [&](const auto& ready){ return ready.addKey == op.addKey; }))
                        traceMesh("replayPending",op.addKey,contentRevision(op.addKey));
                tracePage("replayEnd");
            }
        }
        m_stats.phase3CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase3Start).count());

        const auto phase4Start = std::chrono::steady_clock::now();
        {
            PROFILE_CPU_LANE(core::ProfileLane::MainThread, "Phase 4: mesh");
            m_frame.phase4(*this);
        }
        m_stats.phase4CpuMicros = continuationMicros + static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase4Start).count());

        const VirtualGeometryFrameStats& frame = m_frame.stats();
        m_stats.neededChunks = frame.neededChunks;
        m_stats.additions    = frame.additions;
        m_stats.refreshes    = frame.refreshes;
        m_stats.evictions    = frame.evictions;
        m_stats.matched      = frame.matched;
        m_stats.bound        = frame.bound;
        if (previousChecks != m_stats.refreshSlotChecks || previousDeferred != m_stats.refreshDeferred)
            tracePage("refreshStats", {}, static_cast<uint32_t>(m_stats.refreshSlotChecks - previousChecks),
                      m_stats.refreshDeferred - previousDeferred);

        m_stats.updateCpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - tickStart).count());
        m_stats.updateCpuMicrosPeak = std::max(m_stats.updateCpuMicrosPeak, m_stats.updateCpuMicros);

        // Closes the block. Everything recorded on the stream between beginFrame() and
        // here belongs to this frame's row of the GPU Compute lane.
        m_gpuProfiler.endFrame();
    }

    void VirtualGeometryManager::fillTrace(GeometryTraceFrame& out) const {
        out.needed.clear();
        out.needed.reserve(m_needed.size());
        for (const NeededChunk& chunk : m_needed) {
            out.needed.push_back({ chunk.key, chunk.distSq, chunk.guaranteed ? 1u : 0u });
        }

        const std::vector<AdditionCandidate>& additions = m_frame.additions();
        out.additions.clear();
        out.additions.reserve(additions.size());
        for (const AdditionCandidate& candidate : additions) {
            out.additions.push_back({ candidate.key, candidate.distSq,
                                      candidate.guaranteed ? 1u : 0u });
        }

        const std::vector<EvictionCandidate>& evictions = m_frame.evictions();
        out.evictions.clear();
        out.evictions.reserve(evictions.size());
        for (const EvictionCandidate& candidate : evictions) {
            out.evictions.push_back({ candidate.key, candidate.slot });
        }

        out.batched = m_batchOutcome;
    }

    uint32_t VirtualGeometryManager::auditHoles(uint32_t maxReported) const {
        const std::vector<render::VistaHole>& holes = m_vistaRender.holes();
        if (holes.empty()) { auditDrawHoles(maxReported); return 0; }

        const std::vector<AdditionCandidate>& additions = m_frame.additions();

        uint32_t noRecord = 0, noRunHere = 0, unresolved = 0;
        for (const render::VistaHole& hole : holes) {
            if (!hole.recordFound)     ++noRecord;
            else if (!hole.storedRun)  ++noRunHere;
            else if (!hole.resolved)   ++unresolved;
        }

        LOG_INFO("[HoleAudit] {} hole(s) recorded of {} reported | {} with no record at all, "
                 "{} with a record but no run at that cascade, {} whose run the pool no "
                 "longer holds (resolveRun failed)",
                 holes.size(), m_vistaRender.stats().holes, noRecord, noRunHere, unresolved);

        uint32_t lines = 0;
        for (const render::VistaHole& hole : holes) {
            if (lines >= maxReported) break;
            ++lines;

            const uint32_t lod = hole.lod;
            const int32_t  cx  = pageKeyX(hole.key);
            const int32_t  cy  = pageKeyY(hole.key);
            const int32_t  cz  = pageKeyZ(hole.key);

            bool queued = false;
            for (const AdditionCandidate& candidate : additions) {
                if (candidate.key == hole.key) { queued = true; break; }
            }

            BakeJournalEntry entry;
            const auto journalled = m_journal.find(hole.key);
            if (journalled != m_journal.end()) entry = journalled->second;

            LOG_INFO("[HoleAudit]   L{} chunk ({},{},{}) unit {} | AST {} | measuredEmpty {} | "
                     "record {}{} storedRun {} resolved {} | queued {} | plugSource {} | "
                     "journal batched {} vtx {} cells {} allocFail {} withheld {} published {} "
                     "empty {} evicted {} residencyRefused {}{}",
                     lod, cx, cy, cz, hole.unitIdx,
                     m_vistaRender.isOccupied(lod, hole.unitIdx) ? "SOLID" : "empty",
                     (m_emptyPairs.count(hole.key) != 0) ? "yes" : "no",
                     hole.recordFound ? "yes" : "NO",
                     hole.recordFound ? (hole.recordResident ? " (resident)" : " (not resident)") : "",
                     hole.storedRun ? "yes" : "no",
                     hole.resolved ? "yes" : "no",
                     queued ? "yes" : "no",
                     hole.sourceLod < SVO_MAX_LODS ? std::to_string(hole.sourceLod)
                                                   : std::string("none"),
                     entry.batched, entry.lastVertices, entry.lastCells, entry.allocFailed,
                     entry.withheld, entry.published, entry.measuredEmpty, entry.evicted,
                     entry.residencyRefused,
                     bakeableAt(lod) ? "" : " | CASCADE NOT BAKEABLE");
        }

        auditDrawHoles(maxReported);

        return lines;
    }

    void VirtualGeometryManager::auditDrawHoles(uint32_t maxReported) const {
        if (!m_resolution) return;

        const std::vector<render::MeshResolution::DrawHole>& holes = m_resolution->drawHoles();
        if (holes.empty()) return;

        const std::vector<AdditionCandidate>& additions = m_frame.additions();

        uint32_t noRunAnywhere = 0, storedButUnresolved = 0;
        for (const render::MeshResolution::DrawHole& hole : holes) {
            if (hole.storedMask == 0)                    ++noRunAnywhere;
            else if (hole.resolvedMask != hole.storedMask) ++storedButUnresolved;
        }

        LOG_INFO("[HoleAudit] Draw resolution: {} hole(s) recorded of {} | {} whose record "
                 "names no run at any cascade, {} naming a run the pool no longer holds",
                 holes.size(), m_resolution->drawResolution().holeUnits,
                 noRunAnywhere, storedButUnresolved);

        uint32_t lines = 0;
        for (const render::MeshResolution::DrawHole& hole : holes) {
            if (lines >= maxReported) break;
            ++lines;

            std::string history;
            bool vistaWants = false, queued = false;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                const PageKey key = makePageKey((int32_t)hole.cx, (int32_t)hole.cy,
                                                (int32_t)hole.cz, lod);

                if (m_neededSeen.count(key) != 0) vistaWants = true;
                for (const AdditionCandidate& candidate : additions) {
                    if (candidate.key == key) { queued = true; break; }
                }

                const auto journalled = m_journal.find(key);
                if (journalled == m_journal.end()) continue;

                const BakeJournalEntry& e = journalled->second;
                history += " L" + std::to_string(lod) + "[bake " + std::to_string(e.batched)
                         + " vtx " + std::to_string(e.lastVertices)
                         + " pub " + std::to_string(e.published)
                         + " evict " + std::to_string(e.evicted)
                         + " empty " + std::to_string(e.measuredEmpty)
                         + " allocFail " + std::to_string(e.allocFailed)
                         + " withheld " + std::to_string(e.withheld) + "]";
            }
            if (history.empty()) history = " never batched at any cascade";

            uint32_t unitIdx = UINT32_MAX;
            bool     astSolid = false;
            if (hole.desired < SVO_MAX_LODS) {
                const GroupRef group = coarseGroupOf((int32_t)hole.cx, (int32_t)hole.cy,
                                                     (int32_t)hole.cz, hole.desired,
                                                     m_gridX, m_gridY, m_gridZ);
                if (group.valid) {
                    unitIdx  = group.index;
                    astSolid = m_vistaRender.isOccupied(hole.desired, unitIdx);
                }
            }

            LOG_INFO("[HoleAudit]   chunk ({},{},{}) macro {} desired L{} finest L{} | "
                     "state {} | stored 0x{:X} resolved 0x{:X} fallback 0x{:X} | "
                     "coarse 0x{:X} group 0x{:X} needsFiner 0x{:X} anchorRun 0x{:X} | "
                     "AST {} | vistaWants {} | queued {} | journal{}",
                     hole.cx, hole.cy, hole.cz, hole.macroIdx,
                     hole.desired < SVO_MAX_LODS ? std::to_string(hole.desired)
                                                 : std::string("none"),
                     hole.finestMesh < SVO_MAX_LODS ? std::to_string(hole.finestMesh)
                                                    : std::string("none"),
                     static_cast<uint32_t>(hole.state),
                     hole.storedMask, hole.resolvedMask, hole.fallbackMask,
                     hole.coarseMask, hole.groupValidMask, hole.needsFinerMask,
                     hole.anchorRunMask,
                     unitIdx == UINT32_MAX ? "?" : (astSolid ? "SOLID" : "empty"),
                     vistaWants ? "yes" : "NO",
                     queued ? "yes" : "no",
                     history);
        }
    }


    void VirtualGeometryManager::drain() {
        if (!m_cuda || !m_stream) return;

        for (uint32_t guard = 0; guard < 4096; ++guard) {
            update();
            // Explicit tools/tests drain only. Normal updates never wait.
            if (m_estimateInFlight) CUDA_CHECK(traffic::eventSync(traffic::Mesh, 122, m_estimateDone));
            else if (m_stats.matched == 0) break;
        }

        traffic::streamSync(traffic::Mesh, 123, m_stream);
    }

}
