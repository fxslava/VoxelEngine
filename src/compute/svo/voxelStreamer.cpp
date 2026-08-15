#include "compute/svo/voxelStreamer.h"

#include "compute/svo/rockModifierSystem.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {

namespace {

    /// Squared distance from a point to a macro-chunk's centre, in metres.
    /// Squared throughout: the comparison is against a radius that can be
    /// squared once per tick, and a sqrt per chunk over tens of thousands of
    /// candidates is the one piece of arithmetic here that would actually show
    /// up in a profile.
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

} // namespace

bool VoxelStreamer::initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* modifiers) {
    m_cuda      = cuda;
    m_svo       = svo;
    m_modifiers = modifiers;

    if (!m_cuda || !m_svo || !m_modifiers) {
        LOG_ERROR("[VoxelStreamer] initialize() needs CUDA, the SVO and the modifier system");
        return false;
    }

    // Its own stream, at a lower priority than the default. Streaming is by
    // definition the work that can wait: an edit the user is dragging and the
    // extraction the current frame draws from must both overtake it.
    int lowestPriority = 0, highestPriority = 0;
    cuCtxGetStreamPriorityRange(&lowestPriority, &highestPriority);
    if (cuStreamCreateWithPriority(&m_stream, CU_STREAM_NON_BLOCKING, lowestPriority) != CUDA_SUCCESS) {
        LOG_ERROR("[VoxelStreamer] could not create the streaming stream");
        return false;
    }

    // CU_EVENT_DISABLE_TIMING: this event exists to order two streams, never to
    // be measured, and the timing machinery costs a synchronisation the whole
    // design is built to avoid.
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

    // Recorded unconditionally rather than only when the last tick did work: an
    // event recorded on an idle stream completes immediately, so the wait costs
    // nothing, and tracking "did I queue anything" separately is one more piece
    // of state to get wrong in the direction that silently drops the ordering.
    CUDA_CHECK(cuEventRecord(m_tickDoneEvent, m_stream));
    CUDA_CHECK(cuStreamWaitEvent(target, m_tickDoneEvent, 0));
}

void VoxelStreamer::destroy() {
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
    m_evictQueue.clear();
    m_retired.clear();
    m_stats = {};

    m_lastCamCx = m_lastCamCy = m_lastCamCz = INT32_MIN;
    m_warnedPoolExhausted = false;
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

// ===========================================================================
// THE TICK
// ===========================================================================
void VoxelStreamer::update(const DirectX::XMFLOAT3& cameraWorldPos) {
    if (!m_cuda || !m_svo || !m_modifiers || !m_config.enabled) return;

    ++m_tick;

    // Retired indices come back first, so a page freed by an eviction is
    // available to a load in the same tick rather than a tick later. Matters
    // when the camera is moving fast enough that loads and evictions balance.
    drainRetired();

    const SvoWorldConfig config = m_svo->getWorldConfig();
    const float chunkSizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
    const float chunkSizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
    const float chunkSizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

    if (!(chunkSizeX > 0.0f) || !(chunkSizeY > 0.0f) || !(chunkSizeZ > 0.0f)) return;

    const int32_t camCx = static_cast<int32_t>(std::floor((cameraWorldPos.x - config.worldMin.x) / chunkSizeX));
    const int32_t camCy = static_cast<int32_t>(std::floor((cameraWorldPos.y - config.worldMin.y) / chunkSizeY));
    const int32_t camCz = static_cast<int32_t>(std::floor((cameraWorldPos.z - config.worldMin.z) / chunkSizeZ));

    // POINT 1 OF THE THREE THINGS THAT KEEP THIS SMOOTH (see the header): the
    // desired set is a function of the camera's CHUNK, not its position, so
    // flying down the middle of one costs three integer comparisons.
    const bool crossedBoundary = (camCx != m_lastCamCx) || (camCy != m_lastCamCy) || (camCz != m_lastCamCz);
    if (crossedBoundary) {
        m_lastCamCx = camCx;
        m_lastCamCy = camCy;
        m_lastCamCz = camCz;
        rebuildDesiredSet(camCx, camCy, camCz);
    }

    // POINT 2: one budget, split between the two directions. Eviction is served
    // first and its unspent share rolls into loading -- freeing pages before
    // asking for them is what lets a fast camera keep moving through a pool that
    // is nearly full.
    uint32_t budget = m_config.maxChunkOpsPerTick;

    const uint32_t evicted = evictChunks(budget);
    budget -= std::min(budget, evicted);

    const uint32_t loaded = loadChunks(budget);

    m_stats.residentChunks  = static_cast<uint32_t>(m_resident.size());
    m_stats.desiredChunks   = static_cast<uint32_t>(m_desired.size());
    m_stats.pendingLoads    = static_cast<uint32_t>(m_loadQueue.size());
    m_stats.pendingEvicts   = static_cast<uint32_t>(m_evictQueue.size());
    m_stats.loadedThisTick  = loaded;
    m_stats.evictedThisTick = evicted;
    m_stats.retiredHeld     = static_cast<uint32_t>(m_retired.size());
}

// ===========================================================================
// WHAT SHOULD BE RESIDENT
// ===========================================================================
void VoxelStreamer::rebuildDesiredSet(int32_t camCx, int32_t camCy, int32_t camCz) {
    const SvoWorldConfig config = m_svo->getWorldConfig();

    const int32_t gridX = static_cast<int32_t>(m_svo->getGridX());
    const int32_t gridY = static_cast<int32_t>(m_svo->getGridY());
    const int32_t gridZ = static_cast<int32_t>(m_svo->getGridZ());
    if (gridX <= 0 || gridY <= 0 || gridZ <= 0) return;

    const float chunkSizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
    const float chunkSizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
    const float chunkSizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

    // The camera's position recovered from its chunk rather than passed in: the
    // set has to be stable for as long as the camera is inside one chunk, and
    // measuring from the true position would make it wobble frame to frame and
    // defeat point 1 entirely.
    const DirectX::XMFLOAT3 anchor{
        config.worldMin.x + (camCx + 0.5f) * chunkSizeX,
        config.worldMin.y + (camCy + 0.5f) * chunkSizeY,
        config.worldMin.z + (camCz + 0.5f) * chunkSizeZ
    };

    const int32_t radiusX = static_cast<int32_t>(std::ceil(m_config.loadRadius / chunkSizeX));
    const int32_t radiusY = static_cast<int32_t>(std::ceil(m_config.loadRadius / chunkSizeY));
    const int32_t radiusZ = static_cast<int32_t>(std::ceil(m_config.loadRadius / chunkSizeZ));

    const float loadRadiusSq  = m_config.loadRadius * m_config.loadRadius;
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

    // Only chunks something would actually write to. In a world built from
    // modifiers most of space is empty, and materialising a page for a chunk no
    // placement reaches into would spend the pool on guaranteed air -- which is
    // what the page table's EMPTY state already represents for free.
    std::vector<ChunkRef> wanted = m_modifiers->chunksCoveredByPlacements(candidates);

    // Nearest first. The budget means only part of the queue is served this
    // tick, so the order decides what the user sees appear first, and it should
    // be what they are closest to.
    std::sort(wanted.begin(), wanted.end(),
              [&](const ChunkRef& a, const ChunkRef& b) {
                  return distanceSqToChunkCentre(config, a.cx, a.cy, a.cz, anchor)
                       < distanceSqToChunkCentre(config, b.cx, b.cy, b.cz, anchor);
              });

    m_loadQueue.clear();
    for (const ChunkRef& ref : wanted) {
        m_desired.insert(ref.macroIdx);
        if (m_resident.find(ref.macroIdx) == m_resident.end()) {
            m_loadQueue.push_back(ref);
        }
    }

    // Eviction is against evictRadius, NOT against the desired set. The gap
    // between the two radii is the hysteresis band: a chunk that has drifted out
    // of loadRadius but not yet past evictRadius stays resident, so a camera
    // hovering on the boundary does not load and evict the same chunk on
    // alternate frames.
    m_evictQueue.clear();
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

// ===========================================================================
// LOADING
// ===========================================================================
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

    // Served entries leave the queue whether or not they materialised. A chunk
    // that failed for want of a page is not retried on the next tick -- it is
    // picked up by the next rebuildDesiredSet(), by which time an eviction may
    // have made room. Retrying here instead would spin the whole budget on the
    // same doomed chunks every tick for as long as the pool stayed full.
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

    // ======================================================================
    // BOTH LISTS, SORTED TOGETHER.
    //
    // stampPlacementsInto() needs macro order for the placement overlap test,
    // and it needs the params and the refs to stay entry-for-entry parallel --
    // the AST evaluator compiles chunk i's program from the ref and runs it over
    // the param's page. Sorting a *copy* of the refs, which is what this used to
    // do, satisfied the first and broke the second: every chunk in the tick got
    // some other chunk's field written into it, and the result is geometry
    // standing in a chunk nothing was ever authored in. It survives a delete for
    // the same reason -- no node's dirty rect covers it.
    //
    // The queue is built distance-ordered, so this is a genuine permutation
    // rather than a no-op, and it is applied before the upload so the device
    // copy is in the same order as everything else.
    // ======================================================================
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

    // POINT 3: ordering without blocking.
    //
    // allocPage() zeroes each new page on the ASYNC stream. Those memsets have
    // to land before the stamp kernels below, which run on the streaming stream
    // -- otherwise the clear arrives after the stamp and blanks the chunk that
    // was just filled. The edit path solves this with a cuStreamSynchronize
    // (fenceAgainstPageClears); doing that here would stall the frame, which is
    // the one thing this type exists not to do. An event and a stream wait
    // express the same ordering entirely on the device.
    if (allocatedAny) {
        CUDA_CHECK(cuEventRecord(m_pageClearEvent, m_cuda->getAsyncStream()));
        CUDA_CHECK(cuStreamWaitEvent(m_stream, m_pageClearEvent, 0));
    }

    // The page table changed, so the GPU copy has to catch up before any kernel
    // that resolves a chunk through it runs.
    m_svo->flushTableToGPU(m_stream);

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, m_tickParams.data(),
                                 (size_t)chunkCount * sizeof(RockChunkParams), m_stream));

    // A freshly allocated page is already zeroed by the allocator, so there is
    // no base field to restore -- the world is air until a placement says
    // otherwise. That is only true because the base world is unconditionally
    // empty; a heightmap that still lived outside the registry would have to be
    // rebuilt into these chunks here.
    m_modifiers->stampPlacementsInto(m_dChunkList, m_tickParams, m_tickChunks, m_stream);

    for (const ChunkRef& ref : m_tickChunks) m_resident.insert(ref.macroIdx);

    return chunkCount;
}

// ===========================================================================
// EVICTION
// ===========================================================================
uint32_t VoxelStreamer::evictChunks(uint32_t budget) {
    if (budget == 0 || m_evictQueue.empty()) return 0;

    const uint32_t take = std::min<uint32_t>(budget, static_cast<uint32_t>(m_evictQueue.size()));
    uint32_t evicted = 0;

    for (uint32_t i = 0; i < take; ++i) {
        const ChunkRef& ref = m_evictQueue[i];

        // retirePage(), not freePage(). The cell goes EMPTY immediately -- which
        // is safe, because no launch issued from now on can resolve to the page
        // -- but the INDEX is held back. Launches from earlier frames still hold
        // it, and handing it straight to allocPage() would put the next chunk's
        // zeroing memset in the middle of a read that is still running.
        const uint32_t pageIndex = m_svo->retirePage(ref.cx, ref.cy, ref.cz);

        m_resident.erase(ref.macroIdx);

        if (pageIndex != UINT32_MAX) {
            m_retired.push_back({ pageIndex, m_tick + m_config.pageReuseDelayTicks });
        }
        ++evicted;
    }

    m_evictQueue.erase(m_evictQueue.begin(), m_evictQueue.begin() + take);

    if (evicted > 0) {
        // The table changed; the GPU copy has to follow or extraction keeps
        // resolving these chunks to indices that are on their way out.
        m_svo->flushTableToGPU(m_stream);
    }

    return evicted;
}

void VoxelStreamer::drainRetired() {
    // The deque is in release-tick order because pageReuseDelayTicks is
    // constant within a run, so this stops at the first entry that is not ready
    // rather than scanning the whole queue.
    while (!m_retired.empty() && m_retired.front().releaseTick <= m_tick) {
        m_svo->releasePageIndex(m_retired.front().pageIndex);
        m_retired.pop_front();
    }
}

} // namespace compute::svo
