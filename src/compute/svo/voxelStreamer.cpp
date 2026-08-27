#include "compute/svo/voxelStreamer.h"
#include "core/profiler.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/rockModifierSystem.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace compute::svo {
namespace {
    float distanceSqToChunkCentre(const SvoWorldConfig& config,
                                  int32_t cx, int32_t cy, int32_t cz,
                                  const DirectX::XMFLOAT3& p) {
        const float sizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
        const float sizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
        const float sizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

        const float centreX = config.worldMin.x + (cx + 0.5f) * sizeX;
        const float centreY = config.worldMin.y + (cy + 0.5f) * sizeY;
        const float centreZ = config.worldMin.z + (cz + 0.5f) * sizeZ;

        const float dx = centreX - p.x;
        const float dy = centreY - p.y;
        const float dz = centreZ - p.z;
        return dx * dx + dy * dy + dz * dz;
    }

}

bool VoxelStreamer::initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* modifiers) {
    m_cuda      = cuda;
    m_svo       = svo;
    m_modifiers = modifiers;

    if (!m_cuda || !m_svo || !m_modifiers) {
        LOG_ERROR("[VoxelStreamer] initialize() needs CUDA, the SVO and the modifier system");
        return false;
    }

    int lowestPriority = 0, highestPriority = 0;
    cuCtxGetStreamPriorityRange(&lowestPriority, &highestPriority);
    if (cuStreamCreateWithPriority(&m_stream, CU_STREAM_NON_BLOCKING, lowestPriority) != CUDA_SUCCESS) {
        LOG_ERROR("[VoxelStreamer] could not create the streaming stream");
        return false;
    }

    if (cuEventCreate(&m_pageClearEvent, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
        cuEventCreate(&m_tickDoneEvent,  CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        LOG_ERROR("[VoxelStreamer] could not create the ordering events");
        if (m_pageClearEvent) { cuEventDestroy(m_pageClearEvent); m_pageClearEvent = nullptr; }
        cuStreamDestroy(m_stream);
        m_stream = nullptr;
        return false;
    }

    LOG_INFO("[VoxelStreamer] initialized (load {} m, evict {} m, {} chunk ops per tick)",
             m_config.loadRadius, m_config.evictRadius, m_config.maxChunkOpsPerTick);
    return true;
}

void VoxelStreamer::fenceAgainst(CUstream target) {
    if (!m_stream || !m_tickDoneEvent || target == m_stream) return;

    CUDA_CHECK(cuEventRecord(m_tickDoneEvent, m_stream));
    CUDA_CHECK(cuStreamWaitEvent(target, m_tickDoneEvent, 0));
}

void VoxelStreamer::destroy() {
    if (m_stream) cuStreamSynchronize(m_stream);

    if (m_tickDoneEvent)  { cuEventDestroy(m_tickDoneEvent);  m_tickDoneEvent = nullptr; }
    if (m_pageClearEvent) { cuEventDestroy(m_pageClearEvent); m_pageClearEvent = nullptr; }
    if (m_stream)         { cuStreamDestroy(m_stream);        m_stream = nullptr; }
    if (m_dChunkList)     { cuMemFree(m_dChunkList);          m_dChunkList = 0; }

    m_capacity = 0;
    reset();
}

void VoxelStreamer::reset() {
    m_resident.clear();
    m_desired.clear();
    m_loadQueue.clear();
    m_visibleQueue.clear();
    m_evictQueue.clear();
    m_retired.clear();
    m_stats = {};

    m_pinnedThisTick.clear();

    m_lastCamCx = m_lastCamCy = m_lastCamCz = INT32_MIN;
    m_warnedPoolExhausted = false;

    m_activeLoadRadius = 0.0f;
}

bool VoxelStreamer::ensureChunkCapacity(uint32_t count) {
    if (count <= m_capacity) return true;

    uint32_t newCapacity = m_capacity ? m_capacity : 64u;
    while (newCapacity < count) newCapacity *= 2u;

    if (m_dChunkList) { cuMemFree(m_dChunkList); m_dChunkList = 0; }

    if (cuMemAlloc(&m_dChunkList, (size_t)newCapacity * sizeof(RockChunkParams)) != CUDA_SUCCESS) {
        LOG_ERROR("[VoxelStreamer] out of VRAM growing the tick chunk list to {} entries", newCapacity);
        m_capacity = 0;
        return false;
    }

    m_capacity = newCapacity;
    return true;
}

bool VoxelStreamer::isChunkResident(uint32_t macroIdx) const {
    if (m_pager) return m_pager->arena().isResident(macroIdx);
    return m_resident.find(macroIdx) != m_resident.end();
}

void VoxelStreamer::update(const DirectX::XMFLOAT3& cameraWorldPos) {
    if (!m_cuda || !m_svo || !m_modifiers) return;

    ++m_tick;

    // THE TIER IS NOT THE RADIUS. Servicing the ticket queue happens before, and
    // independently of, m_config.enabled: that flag turns the radial PREFETCH off, and it
    // used to return from here, which stopped every read off disk including the ones the
    // render path was blocked on. A world larger than `loadRadius` then had no way to get
    // its coarse bytes at all, which is what "coarse LODs never arrive in large scenes"
    // looks like from the outside.
    if (m_streamQueue) {
        PROFILE_CPU("stream: service queue");
        m_streamQueue->beginTick(m_config.maxDemandReadsPerTick);

        m_stats.readsThisTick  = m_streamQueue->service(m_config.maxSectorReadsPerTick);
        m_stats.queuedDemand   = m_streamQueue->stats().queuedDemand;
        m_stats.queuedPrefetch = m_streamQueue->stats().queuedPrefetch;
    }

    if (!m_config.enabled) return;

    { PROFILE_CPU("stream: drainRetired"); drainRetired(); }

    const SvoWorldConfig config = m_svo->getWorldConfig();
    const float chunkSizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
    const float chunkSizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
    const float chunkSizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

    if (!(chunkSizeX > 0.0f) || !(chunkSizeY > 0.0f) || !(chunkSizeZ > 0.0f)) return;

    const int32_t camCx = static_cast<int32_t>(std::floor((cameraWorldPos.x - config.worldMin.x) / chunkSizeX));
    const int32_t camCy = static_cast<int32_t>(std::floor((cameraWorldPos.y - config.worldMin.y) / chunkSizeY));
    const int32_t camCz = static_cast<int32_t>(std::floor((cameraWorldPos.z - config.worldMin.z) / chunkSizeZ));

    const bool crossedBoundary = (camCx != m_lastCamCx) || (camCy != m_lastCamCy) || (camCz != m_lastCamCz);

    const float targetRadius = std::max(0.0f, m_config.loadRadius);
    if (m_activeLoadRadius <= 0.0f) {
        m_activeLoadRadius = std::min(targetRadius, std::max(1.0f, m_config.primingStartRadius));
    }

    const bool firstBuild = (m_lastCamCx == INT32_MIN);

    bool ramped = false;
    if (!firstBuild && m_activeLoadRadius < targetRadius
        && m_loadQueue.empty() && m_stats.deferredThisTick == 0) {
        m_activeLoadRadius = std::min(targetRadius,
                                      m_activeLoadRadius + std::max(1.0f, m_config.primingGrowthPerTick));
        ramped = true;
    }

    if (crossedBoundary || ramped) {
        PROFILE_CPU("stream: rebuildDesiredSet");
        m_lastCamCx = camCx;
        m_lastCamCy = camCy;
        m_lastCamCz = camCz;
        rebuildDesiredSet(camCx, camCy, camCz);
    }

    uint32_t budget = m_config.maxChunkOpsPerTick;

    uint32_t evicted = 0;
    { PROFILE_CPU("stream: evictChunks"); evicted = evictChunks(budget); }
    budget -= std::min(budget, evicted);

    m_stats.deferredThisTick = 0;
    m_stats.sectorsRequested = 0;
    m_stats.sectorsFaulted = 0;
    m_stats.sectorsAlreadyResident = 0;

    uint32_t loaded = 0;
    if (!m_pager) {
        loaded = loadChunks(budget);
    } else if (m_config.target == StreamTarget::DensityL1) {
        loaded = loadChunksPaged(m_loadQueue, budget);
    } else {
        // Two queues, same shape as the vista's two ways in: the radial prefetch says
        // what the camera could turn towards, PageID feedback says what it is looking at
        // now. The prefetch takes a divisor's share so a stationary camera cannot starve
        // it, and whatever it leaves unspent falls through to the visible set.
        const uint32_t divisor = std::max(1u, m_config.prefetchBudgetDivisor);
        const uint32_t prefetchBudget = std::max(1u, budget / divisor);

        m_stats.prefetchRequested = static_cast<uint32_t>(m_loadQueue.size());
        uint32_t prefetchLoaded = 0;
        { PROFILE_CPU("stream: load prefetch"); prefetchLoaded = loadChunksPaged(m_loadQueue, prefetchBudget); }

        const uint32_t prefetchSpent = std::min(prefetchBudget, prefetchLoaded);
        { PROFILE_CPU("stream: rebuildVisibleQueue"); rebuildVisibleQueue(); }
        uint32_t visibleLoaded = 0;
        { PROFILE_CPU("stream: load visible"); visibleLoaded = loadChunksPaged(m_visibleQueue, budget - prefetchSpent); }

        m_stats.visibleLoaded  = visibleLoaded;
        m_stats.prefetchLoaded = prefetchLoaded;
        loaded = prefetchLoaded + visibleLoaded;

        // Push, not pull: guesses about where the camera could turn, filed at the priority
        // a guess deserves. The reads themselves happen at the top of the next tick, after
        // whatever the render path has asked for.
        { PROFILE_CPU("stream: queuePrefetchL2"); queuePrefetchL2(m_config.maxSectorReadsPerTick * kPagesPerSector); }
        { PROFILE_CPU("stream: queueCoarsePrefetch"); queueCoarsePrefetch(camCx, camCy, camCz); }
    }

    m_stats.residentChunks  = static_cast<uint32_t>(m_resident.size());
    m_stats.desiredChunks   = static_cast<uint32_t>(m_desired.size());
    m_stats.pendingLoads    = static_cast<uint32_t>(m_loadQueue.size());
    m_stats.pendingEvicts   = static_cast<uint32_t>(m_evictQueue.size());
    m_stats.loadedThisTick  = loaded;
    m_stats.evictedThisTick = evicted;
    m_stats.retiredHeld     = static_cast<uint32_t>(m_retired.size());
    m_stats.activeLoadRadius = m_activeLoadRadius;
}

size_t VoxelStreamer::desiredChunkCap() const {
    if (m_config.maxDesiredChunks > 0) return m_config.maxDesiredChunks;
    if (!m_pager) return SIZE_MAX;

    if (m_config.target == StreamTarget::BitstreamL2) {
        return size_t(kPagesPerSector) * 64;
    }

    const size_t slots = m_pager->arena().config().slotCount;
    return std::max<size_t>(1, slots * 3 / 4);
}

void VoxelStreamer::rebuildDesiredSet(int32_t camCx, int32_t camCy, int32_t camCz) {
    const SvoWorldConfig config = m_svo->getWorldConfig();

    const int32_t gridX = static_cast<int32_t>(m_svo->getGridX());
    const int32_t gridY = static_cast<int32_t>(m_svo->getGridY());
    const int32_t gridZ = static_cast<int32_t>(m_svo->getGridZ());
    if (gridX <= 0 || gridY <= 0 || gridZ <= 0) return;

    const float chunkSizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
    const float chunkSizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
    const float chunkSizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

    const DirectX::XMFLOAT3 anchor{
        config.worldMin.x + (camCx + 0.5f) * chunkSizeX,
        config.worldMin.y + (camCy + 0.5f) * chunkSizeY,
        config.worldMin.z + (camCz + 0.5f) * chunkSizeZ
    };

    const float loadRadius = (m_activeLoadRadius > 0.0f)
                           ? std::min(m_activeLoadRadius, m_config.loadRadius)
                           : m_config.loadRadius;

    const int32_t radiusX = static_cast<int32_t>(std::ceil(loadRadius / chunkSizeX));
    const int32_t radiusY = static_cast<int32_t>(std::ceil(loadRadius / chunkSizeY));
    const int32_t radiusZ = static_cast<int32_t>(std::ceil(loadRadius / chunkSizeZ));

    const float loadRadiusSq  = loadRadius * loadRadius;
    const float evictRadiusSq = m_config.evictRadius * m_config.evictRadius;

    m_desired.clear();

    std::vector<ChunkRef> candidates;

    for (int32_t cy = std::max(0, camCy - radiusY); cy <= std::min(gridY - 1, camCy + radiusY); ++cy) {
        for (int32_t cz = std::max(0, camCz - radiusZ); cz <= std::min(gridZ - 1, camCz + radiusZ); ++cz) {
            for (int32_t cx = std::max(0, camCx - radiusX); cx <= std::min(gridX - 1, camCx + radiusX); ++cx) {
                if (distanceSqToChunkCentre(config, cx, cy, cz, anchor) > loadRadiusSq) continue;

                ChunkRef ref{};
                ref.cx = cx; ref.cy = cy; ref.cz = cz;
                ref.macroIdx = static_cast<uint32_t>(cy) * gridX * gridZ
                             + static_cast<uint32_t>(cz) * gridX
                             + static_cast<uint32_t>(cx);
                candidates.push_back(ref);
            }
        }
    }

    std::vector<ChunkRef> wanted = m_modifiers->chunksCoveredByPlacements(candidates);

    if (m_layers && !m_layers->empty()) {
        std::unordered_set<uint32_t> already;
        already.reserve(wanted.size() * 2);
        for (const ChunkRef& ref : wanted) already.insert(ref.macroIdx);

        for (const ChunkRef& ref : candidates) {
            if (already.count(ref.macroIdx)) continue;
            if (!m_layers->anyCovers(ref.cx, ref.cy, ref.cz)) continue;
            wanted.push_back(ref);
        }
    }

    std::sort(wanted.begin(), wanted.end(),
              [&](const ChunkRef& a, const ChunkRef& b) {
                  return distanceSqToChunkCentre(config, a.cx, a.cy, a.cz, anchor)
                       < distanceSqToChunkCentre(config, b.cx, b.cy, b.cz, anchor);
              });

    const size_t cap = desiredChunkCap();
    m_stats.desiredChunksCapped = 0;
    if (wanted.size() > cap) {
        m_stats.desiredChunksCapped = static_cast<uint32_t>(wanted.size() - cap);
        wanted.resize(cap);
    }

    if (m_pager) {
        for (auto it = m_resident.begin(); it != m_resident.end(); ) {
            it = m_pager->arena().isResident(*it) ? std::next(it) : m_resident.erase(it);
        }
    }

    m_loadQueue.clear();
    for (const ChunkRef& ref : wanted) {
        m_desired.insert(ref.macroIdx);
        if (!isChunkResident(ref.macroIdx)) {
            m_loadQueue.push_back(ref);
        }
    }

    m_evictQueue.clear();
    if (m_pager) return;

    for (uint32_t macroIdx : m_resident) {
        const int32_t cy = static_cast<int32_t>(macroIdx / (gridX * gridZ));
        const int32_t cz = static_cast<int32_t>((macroIdx / gridX) % gridZ);
        const int32_t cx = static_cast<int32_t>(macroIdx % gridX);

        if (distanceSqToChunkCentre(config, cx, cy, cz, anchor) <= evictRadiusSq) continue;

        ChunkRef ref{};
        ref.cx = cx; ref.cy = cy; ref.cz = cz;
        ref.macroIdx = macroIdx;
        m_evictQueue.push_back(ref);
    }
}

uint32_t VoxelStreamer::loadChunks(uint32_t budget) {
    if (budget == 0 || m_loadQueue.empty()) return 0;

    const uint32_t take = std::min<uint32_t>(budget, static_cast<uint32_t>(m_loadQueue.size()));

    m_tickChunks.clear();
    m_tickParams.clear();

    bool allocatedAny = false;
    uint32_t failed   = 0;

    for (uint32_t i = 0; i < take; ++i) {
        const ChunkRef& ref = m_loadQueue[i];

        PageHandle* page = m_svo->getPage(ref.cx, ref.cy, ref.cz);
        if (!page) {
            page = m_svo->allocPage(ref.cx, ref.cy, ref.cz);
            if (page) allocatedAny = true;
        }

        if (!page) { ++failed; continue; }

        RockChunkParams params{};
        params.cx        = static_cast<uint16_t>(ref.cx);
        params.cy        = static_cast<uint16_t>(ref.cy);
        params.cz        = static_cast<uint16_t>(ref.cz);
        params._pad      = 0;
        params.pageIndex = page->pageIndex;
        params._pad2     = 0;

        m_tickParams.push_back(params);
        m_tickChunks.push_back(ref);
    }

    m_loadQueue.erase(m_loadQueue.begin(), m_loadQueue.begin() + take);

    if (failed > 0 && !m_warnedPoolExhausted) {
        LOG_WARN("[VoxelStreamer] {} chunk(s) could not be materialised -- the page pool is full "
                 "({} of {} in use). Reduce the streaming radius or raise maxPages.",
                 failed, m_svo->pagesInUse(), m_svo->getMaxPages());
        m_warnedPoolExhausted = true;
    } else if (failed == 0) {
        m_warnedPoolExhausted = false;
    }

    const uint32_t chunkCount = static_cast<uint32_t>(m_tickParams.size());
    if (chunkCount == 0) return 0;
    if (!ensureChunkCapacity(chunkCount)) return 0;

    {
        std::vector<uint32_t> order(chunkCount);
        for (uint32_t i = 0; i < chunkCount; ++i) order[i] = i;

        std::sort(order.begin(), order.end(), [this](uint32_t a, uint32_t b) {
            return m_tickChunks[a].macroIdx < m_tickChunks[b].macroIdx;
        });

        std::vector<RockChunkParams> params(chunkCount);
        std::vector<ChunkRef>        refs(chunkCount);
        for (uint32_t i = 0; i < chunkCount; ++i) {
            params[i] = m_tickParams[order[i]];
            refs[i]   = m_tickChunks[order[i]];
        }
        m_tickParams.swap(params);
        m_tickChunks.swap(refs);
    }

    if (allocatedAny) {
        CUDA_CHECK(cuEventRecord(m_pageClearEvent, m_cuda->getAsyncStream()));
        CUDA_CHECK(cuStreamWaitEvent(m_stream, m_pageClearEvent, 0));
    }

    m_svo->flushTableToGPU(m_stream);

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, m_tickParams.data(),
                                 (size_t)chunkCount * sizeof(RockChunkParams), m_stream));

    m_modifiers->stampPlacementsInto(m_dChunkList, m_tickParams, m_tickChunks, m_stream);

    for (const ChunkRef& ref : m_tickChunks) m_resident.insert(ref.macroIdx);

    return chunkCount;
}

uint32_t VoxelStreamer::loadChunksPaged(std::vector<ChunkRef>& queue, uint32_t budget) {
    if (budget == 0 || queue.empty()) return 0;

    const uint32_t take = std::min<uint32_t>(budget, static_cast<uint32_t>(queue.size()));

    m_tickChunks.clear();
    m_tickParams.clear();
    m_pinnedThisTick.clear();

    struct PinScope {
        VoxelStreamer* self;
        ~PinScope() {
            for (const ChunkRef& ref : self->m_pinnedThisTick) {
                self->m_pager->unpin(ref.cx, ref.cy, ref.cz);
            }
            self->m_pinnedThisTick.clear();
        }
    } pinScope{ this };

    uint32_t served = 0;
    uint32_t deferred = 0;
    uint32_t residentNow = 0;

    for (uint32_t i = 0; i < take; ++i) {
        const ChunkRef& ref = queue[i];

        uint32_t pageIndex = UINT32_MAX;
        const ResidencyStatus st = m_pager->makeResident(
            ref.cx, ref.cy, ref.cz, pageIndex, m_stream, DensityPager::ResidencyMode::NonBlocking);

        if (st == ResidencyStatus::ArenaFull) {
            deferred = take - i;
            break;
        }

        ++served;

        if (st == ResidencyStatus::Invalid) continue;

        m_pager->pin(ref.cx, ref.cy, ref.cz);
        m_pinnedThisTick.push_back(ref);

        m_resident.insert(ref.macroIdx);
        ++residentNow;

        if (st != ResidencyStatus::Cleared) continue;

        RockChunkParams params{};
        params.cx        = static_cast<uint16_t>(ref.cx);
        params.cy        = static_cast<uint16_t>(ref.cy);
        params.cz        = static_cast<uint16_t>(ref.cz);
        params._pad      = 0;
        params.pageIndex = pageIndex;
        params._pad2     = 0;

        m_tickParams.push_back(params);
        m_tickChunks.push_back(ref);
    }

    queue.erase(queue.begin(), queue.begin() + served);
    m_stats.deferredThisTick += deferred;

    const uint32_t chunkCount = static_cast<uint32_t>(m_tickParams.size());
    if (chunkCount == 0) return residentNow;
    if (!ensureChunkCapacity(chunkCount)) return residentNow;

    {
        std::vector<uint32_t> order(chunkCount);
        for (uint32_t i = 0; i < chunkCount; ++i) order[i] = i;

        std::sort(order.begin(), order.end(), [this](uint32_t a, uint32_t b) {
            return m_tickChunks[a].macroIdx < m_tickChunks[b].macroIdx;
        });

        std::vector<RockChunkParams> params(chunkCount);
        std::vector<ChunkRef>        refs(chunkCount);
        for (uint32_t i = 0; i < chunkCount; ++i) {
            params[i] = m_tickParams[order[i]];
            refs[i]   = m_tickChunks[order[i]];
        }
        m_tickParams.swap(params);
        m_tickChunks.swap(refs);
    }

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, m_tickParams.data(),
                                 (size_t)chunkCount * sizeof(RockChunkParams), m_stream));

    m_modifiers->stampPlacementsInto(m_dChunkList, m_tickParams, m_tickChunks, m_stream);

    return residentNow;
}

uint32_t VoxelStreamer::queuePrefetchL2(uint32_t maxScan) {
    if (m_loadQueue.empty()) return 0;

    if (!m_layers || m_layers->empty() || !m_streamQueue) {
        const uint32_t retired = static_cast<uint32_t>(m_loadQueue.size());
        m_loadQueue.clear();
        return retired;
    }

    const uint32_t take = std::min<uint32_t>(maxScan, static_cast<uint32_t>(m_loadQueue.size()));

    uint32_t served = 0;

    for (uint32_t i = 0; i < take; ++i) {
        const ChunkRef& ref = m_loadQueue[i];

        for (const std::unique_ptr<VoxelLayer>& owned : m_layers->layers()) {
            VoxelLayer* layer = owned.get();
            if (!layer || !layer->covers(ref.cx, ref.cy, ref.cz)) continue;

            const uint32_t sector = layer->sectorOfChunk(ref.macroIdx);
            if (sector == kInvalidSector) continue;

            ++m_stats.sectorsRequested;

            if (m_streamQueue->requestPrefetch(layer->uuid(), 0, sector)) {
                ++m_stats.sectorsAlreadyResident;
            } else {
                ++m_stats.sectorsFaulted;
            }
        }

        ++served;
    }

    m_loadQueue.erase(m_loadQueue.begin(), m_loadQueue.begin() + served);
    return served;
}

void VoxelStreamer::queueCoarsePrefetch(int32_t camCx, int32_t camCy, int32_t camCz) {
    if (!m_streamQueue || !m_layers || m_layers->empty()) return;

    const uint32_t gridX = m_svo->getGridX();
    const uint32_t gridY = m_svo->getGridY();
    const uint32_t gridZ = m_svo->getGridZ();
    if (gridX == 0 || gridY == 0 || gridZ == 0) return;

    // A coarse sector covers 4x4x4 GROUPS, and a group at cascade `lod` is 2^lod chunks
    // per axis -- so the camera's group and its 26 neighbours land in a handful of sectors
    // at the fine cascades and in exactly one from about LOD5 up. The queue coalesces the
    // duplicates, so asking about all 27 costs a lookup each and files almost nothing.
    for (const std::unique_ptr<VoxelLayer>& owned : m_layers->layers()) {
        VoxelLayer* layer = owned.get();
        if (!layer || !layer->isReady()) continue;

        const uint32_t cascades = layer->cascadeMask();

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if ((cascades & (1u << lod)) == 0) continue;

            const SectorSpace* space = layer->cascades().cascade(lod);
            if (!space || !space->isValid()) continue;

            const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

            for (int32_t dz = -1; dz <= 1; ++dz) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const GroupRef group = coarseGroupOf(camCx + dx * span,
                                                             camCy + dy * span,
                                                             camCz + dz * span,
                                                             lod, gridX, gridY, gridZ);
                        if (!group.valid) continue;

                        const uint32_t sector = space->sectorOf(group.index);
                        if (sector == kInvalidSector) continue;

                        ++m_stats.sectorsRequested;
                        if (m_streamQueue->requestPrefetch(layer->uuid(), lod, sector)) {
                            ++m_stats.sectorsAlreadyResident;
                        }
                    }
                }
            }
        }
    }
}

void VoxelStreamer::rebuildVisibleQueue() {
    m_visibleQueue.clear();
    m_stats.visibleRequested = 0;
    if (!m_pager) return;

    const int32_t gridX = static_cast<int32_t>(m_svo->getGridX());
    const int32_t gridY = static_cast<int32_t>(m_svo->getGridY());
    const int32_t gridZ = static_cast<int32_t>(m_svo->getGridZ());
    if (gridX <= 0 || gridY <= 0 || gridZ <= 0) return;

    const uint32_t taken = m_pager->takeVisibilityRequests(m_visibleScratch,
                                                           m_config.maxChunkOpsPerTick);
    if (taken == 0) return;

    m_visibleQueue.reserve(taken);
    for (const uint32_t macroIdx : m_visibleScratch) {
        const int32_t cy = static_cast<int32_t>(macroIdx / (uint32_t)(gridX * gridZ));
        const int32_t cz = static_cast<int32_t>((macroIdx / (uint32_t)gridX) % (uint32_t)gridZ);
        const int32_t cx = static_cast<int32_t>(macroIdx % (uint32_t)gridX);

        if (cx >= gridX || cy >= gridY || cz >= gridZ) continue;

        ChunkRef ref{};
        ref.cx = cx; ref.cy = cy; ref.cz = cz;
        ref.macroIdx = macroIdx;
        m_visibleQueue.push_back(ref);
    }

    m_stats.visibleRequested = static_cast<uint32_t>(m_visibleQueue.size());
}

uint32_t VoxelStreamer::evictChunks(uint32_t budget) {
    if (budget == 0 || m_evictQueue.empty()) return 0;

    const uint32_t take = std::min<uint32_t>(budget, static_cast<uint32_t>(m_evictQueue.size()));
    uint32_t evicted = 0;

    for (uint32_t i = 0; i < take; ++i) {
        const ChunkRef& ref = m_evictQueue[i];

        const uint32_t pageIndex = m_svo->retirePage(ref.cx, ref.cy, ref.cz);

        m_resident.erase(ref.macroIdx);

        if (pageIndex != UINT32_MAX) {
            m_retired.push_back({ pageIndex, m_tick + m_config.pageReuseDelayTicks });
        }
        ++evicted;
    }

    m_evictQueue.erase(m_evictQueue.begin(), m_evictQueue.begin() + take);

    if (evicted > 0) {
        m_svo->flushTableToGPU(m_stream);
    }

    return evicted;
}

void VoxelStreamer::drainRetired() {
    while (!m_retired.empty() && m_retired.front().releaseTick <= m_tick) {
        m_svo->releasePageIndex(m_retired.front().pageIndex);
        m_retired.pop_front();
    }
}

}
