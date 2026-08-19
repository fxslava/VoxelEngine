#include "compute/svo/voxelStreamer.h"

#include "compute/svo/densityPager.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/rockModifierSystem.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>
#include <iterator>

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
    // The tick issues stamps that read m_dChunkList and never waits on them --
    // that is the whole design (point 3 in the header). So at teardown there is
    // almost always a launch in flight naming the buffer freed below, and on the
    // streamer's own low-priority stream, which is the one nobody else has any
    // reason to have synchronised.
    if (m_stream) cuStreamSynchronize(m_stream);

    // Before the stream it dispatched on is destroyed: the scout holds an event
    // recorded on that stream and a pinned host buffer a copy on it may still be
    // writing into. Freeing pinned memory a queued DMA still names is a driver
    // error at exit that looks like a CUDA bug and is not one -- the same
    // ordering EditorVoxelWorld::shutdownWaterfall() exists for.
    m_scout.destroy();

    if (m_tickDoneEvent)  { cuEventDestroy(m_tickDoneEvent);  m_tickDoneEvent = nullptr; }
    if (m_pageClearEvent) { cuEventDestroy(m_pageClearEvent); m_pageClearEvent = nullptr; }
    if (m_stream)         { cuStreamDestroy(m_stream);        m_stream = nullptr; }
    if (m_dChunkList)     { cuMemFree(m_dChunkList);          m_dChunkList = 0; }

    m_capacity = 0;
    reset();
}

// ===========================================================================
// THE SCOUT, BROUGHT UP SEPARATELY FROM THE STREAMER
//
// Optional and after the fact, unlike the pager, because it costs device memory
// and a PTX module and a streamer without one is a supported configuration --
// the tests run in it, and so does any build whose owner has not published a
// camera basis. initialize() therefore does not take it, and a failure here is
// not a failure of the streamer.
//
// ⚠️ AND IT IS NOT AN ERROR TO NEVER CALL THIS. What the engine loses is the
// ability to ask for a page nothing is drawing -- see the header's section on
// the empty-world fixed point -- which is exactly what the bootstrap shell used
// to provide and is why that shell existed at all.
// ===========================================================================
bool VoxelStreamer::bringUpScout(const SvoScoutConfig& config) {
    if (!m_cuda || !m_svo) return false;
    if (m_scout.isReady()) { m_scout.setConfig(config); return true; }

    if (!m_scout.initialize(m_cuda, m_svo, config)) {
        LOG_WARN("[VoxelStreamer] The scout would not initialise. The world will still stream "
                 "-- the screen-space feedback and the radius are untouched -- but nothing can "
                 "now ask for a page that is not already being drawn, so a cold start has no "
                 "way to begin. See svoScout.h.");
        return false;
    }
    return true;
}

void VoxelStreamer::reset() {
    m_resident.clear();
    m_desired.clear();
    m_loadQueue.clear();
    m_scoutQueue.clear();
    m_visibleQueue.clear();
    m_evictQueue.clear();
    m_retired.clear();
    m_stats = {};

    // Not unpinned, because there is nothing to unpin: the list is empty
    // outside loadChunksPaged(), whose scope guard drains it before returning.
    // Cleared anyway so that a reset() called from inside a pathological
    // teardown cannot leave a stale ref behind for the next tick to unpin twice.
    m_pinnedThisTick.clear();

    m_lastCamCx = m_lastCamCy = m_lastCamCz = INT32_MIN;
    m_warnedPoolExhausted = false;

    // The ramp restarts with the world. reset() is a wipe or a grid change, so
    // the arena is about to be empty again and the near field has to be built
    // from nothing -- which is exactly the cold start the ramp exists for.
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
    // The arena, not m_resident, whenever there is one. A chunk this streamer
    // asked for can be evicted by the arena for capacity at any moment, and
    // there is no callback saying so -- reading our own set here would mean a
    // chunk that flew out of the arena and back into the load radius was never
    // asked for again, and the world would grow a hole exactly where the user
    // had been.
    if (m_pager) return m_pager->arena().isResident(macroIdx);
    return m_resident.find(macroIdx) != m_resident.end();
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

    // ========================================================================
    // POINT 4, AND IT IS ABOUT THE SIZE OF THE QUEUE RATHER THAN ITS RATE
    //
    // maxChunkOpsPerTick bounds how fast the queue is served and says nothing
    // about how big it is allowed to become. Tick zero used to enumerate the
    // whole load sphere at once -- tens of thousands of chunks at the editor's
    // defaults -- and every one of them reached the bake as a chunk-LOD pair,
    // which is the backlog that climbed to 59,000 with the camera standing
    // still.
    //
    // The radius therefore ramps outward, and the two conditions on growing are
    // both load-bearing:
    //
    //   * THE QUEUE MUST BE EMPTY, so a shell is complete before the next one
    //     is asked for. This is what "near field first" means concretely, and
    //     it is stronger than sorting the queue by distance -- a sorted queue
    //     of 60,000 entries is still 60,000 entries in the bake's dirty map.
    //
    //   * THE ARENA MUST NOT BE REFUSING. deferredThisTick is last tick's
    //     count of loads the pager turned away, and it is what makes the ramp
    //     CONVERGE rather than merely start slowly: a world whose load radius
    //     wants more chunks than the arena holds stops growing at the radius
    //     the arena can actually serve, instead of cycling the whole sphere
    //     through 8,192 slots forever.
    // ========================================================================
    const float targetRadius = std::max(0.0f, m_config.loadRadius);
    if (m_activeLoadRadius <= 0.0f) {
        m_activeLoadRadius = std::min(targetRadius, std::max(1.0f, m_config.primingStartRadius));
    }

    // ⚠️ NOT ON THE FIRST BUILD. The queue is trivially empty before the desired
    // set has ever been computed, so without this the very tick that is supposed
    // to establish the start radius would immediately widen past it -- and the
    // ramp would begin one step out for no reason anybody reading it could see.
    const bool firstBuild = (m_lastCamCx == INT32_MIN);

    bool ramped = false;
    if (!firstBuild && m_activeLoadRadius < targetRadius
        && m_loadQueue.empty() && m_stats.deferredThisTick == 0) {
        m_activeLoadRadius = std::min(targetRadius,
                                      m_activeLoadRadius + std::max(1.0f, m_config.primingGrowthPerTick));
        ramped = true;
    }

    if (crossedBoundary || ramped) {
        m_lastCamCx = camCx;
        m_lastCamCy = camCy;
        m_lastCamCz = camCz;
        rebuildDesiredSet(camCx, camCy, camCz);
    }

    // ══ THE SCOUT, EVERY TICK AND NOT ON A BOUNDARY CROSSING ════════════════
    //
    // The shell it replaced was rebuilt on a chunk crossing because it was a
    // function of the camera's CHUNK. The scout is a function of the camera's
    // VIEW, and a camera can rotate through a whole new half of the world
    // without leaving the chunk it is standing in -- which is precisely the
    // "fast rotation" case the shell was supposed to cover and covered only by
    // already being everywhere near the viewer.
    //
    // Dispatched on this type's own stream, and never waited on: what it
    // publishes here is the PREVIOUS tick's march. See SvoScout::update().
    if (m_config.scoutEnabled && m_scout.isReady()) {
        m_scout.update(m_scoutView, m_stream);
    }

    // POINT 2: one budget, split between the two directions. Eviction is served
    // first and its unspent share rolls into loading -- freeing pages before
    // asking for them is what lets a fast camera keep moving through a pool that
    // is nearly full.
    uint32_t budget = m_config.maxChunkOpsPerTick;

    // Under the pager evictChunks() returns 0 because the evict queue is never
    // built -- see rebuildDesiredSet(). The whole budget therefore goes to
    // loading, which is the right shape for a prefetcher: what it can spend the
    // budget on is asking for chunks, and giving chunks back is not its call.
    const uint32_t evicted = evictChunks(budget);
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
        // ══ THREE SOURCES, ONE STREAM, ONE PIN SCOPE EACH ═══════════════════
        //
        // ⚠️ THE SCOUT IS SERVED FIRST AND OUT OF ITS OWN SHARE OF THE BUDGET.
        // It is the only thing here that can ask for a page NOTHING IS DRAWING
        // -- the raster feedback reads the G-buffer and can only ever confirm
        // what is already on screen -- so it is what stands between the engine
        // and the empty-world fixed point, and it must not be starvable by the
        // very screen it is bootstrapping. Same argument the bootstrap shell
        // made, and the only part of it that survived the shell.
        //
        // A quarter (scoutBudgetDivisor) drains a full readback in a handful of
        // ticks and never becomes the dominant cost of a tick.
        const uint32_t divisor = std::max(1u, m_config.scoutBudgetDivisor);
        const uint32_t scoutBudget = m_config.scoutEnabled ? std::max(1u, budget / divisor) : 0u;

        rebuildScoutQueue();
        const uint32_t scoutLoaded = loadChunksPaged(m_scoutQueue, scoutBudget);

        // ...and the rest goes to what the SCREEN asked for, which is what
        // REFINES a page the scout brought in coarsely. The scout's unspent
        // share rolls in, exactly as the evict budget rolls into loading above.
        const uint32_t scoutSpent = std::min(scoutBudget, scoutLoaded);
        rebuildVisibleQueue();
        const uint32_t visibleLoaded = loadChunksPaged(m_visibleQueue, budget - scoutSpent);

        m_stats.visibleLoaded = visibleLoaded;
        m_stats.scoutLoaded   = scoutLoaded;
        loaded = scoutLoaded + visibleLoaded;

        // ⚠️ AND L2 GETS ITS OWN BUDGET RATHER THAN THE LEFTOVERS. It bounds
        // DISK READS, not arena slots or launches, so a tick that spent all of
        // maxChunkOpsPerTick on residency must not thereby stop the radius
        // prefetching -- the two do not compete for anything.
        streamSectorsL2(m_config.maxSectorReadsPerTick);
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

// ===========================================================================
// HOW MUCH MAY BE WANTED AT ONCE
//
// Under a pager the arena is the hard limit on what can be resident, and a
// desired set larger than it is not a slow load: it is a treadmill. The chunk
// at the back of the queue can only be made resident by evicting one from the
// front, and the next boundary crossing puts the evicted one straight back in
// the queue. Nothing converges and nothing is wrong-looking enough to point at.
//
// Three quarters rather than all of it, because the arena is not the
// streamer's: the bake queue pins up to 11 slots per chunk it is meshing and
// the edit path takes what it needs by force. A prefetcher that filled the
// arena would be refused for as long as anything else was working.
// ===========================================================================
size_t VoxelStreamer::desiredChunkCap() const {
    if (m_config.maxDesiredChunks > 0) return m_config.maxDesiredChunks;
    if (!m_pager) return SIZE_MAX;   // no arena, no ceiling -- the historical behaviour

    // ⚠️ UNDER L2 TARGETING THE ARENA IS NOT THE CEILING, AND USING IT WOULD BE
    // THE OLD REASONING APPLIED TO THE WRONG TIER. The treadmill the cap exists
    // to prevent is about L1 slots, which this no longer asks for; what the
    // radius now costs is sector reads into a budgeted pool that is allowed to
    // forget, and 64 chunks share each one. So the cap here is about the QUEUE
    // -- how much work may be outstanding -- rather than about residency.
    //
    // 64 sectors' worth. Past that the sphere is being enumerated faster than
    // any camera moves through it and the surplus would be re-derived on the
    // next boundary crossing anyway.
    if (m_config.target == StreamTarget::BitstreamL2) {
        return size_t(kPagesPerSector) * 64;
    }

    const size_t slots = m_pager->arena().config().slotCount;
    return std::max<size_t>(1, slots * 3 / 4);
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

    // THE RAMP'S RADIUS, NOT THE CONFIGURED ONE. See the block in update():
    // this is the shell the near field has actually reached, and it is what
    // keeps tick zero from enumerating the whole sphere. It equals
    // m_config.loadRadius once priming has finished, which is the steady state
    // every existing test and every moving camera is in.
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

    // Only chunks something would actually write to. In a world built from
    // modifiers most of space is empty, and materialising a page for a chunk no
    // placement reaches into would spend the pool on guaranteed air -- which is
    // what the page table's EMPTY state already represents for free.
    std::vector<ChunkRef> wanted = m_modifiers->chunksCoveredByPlacements(candidates);

    // ══ AND THE LAYERS, WHICH THE PLACEMENT FILTER CANNOT SEE ═══════════════
    //
    // `chunksCoveredByPlacements()` answers from the CSG registry, and a
    // voxelized layer is precisely the thing that is NOT in it -- its primitives
    // were destroyed when it was baked (§0.13.6). So a layer-only region would be
    // filtered out of the desired set entirely and its sectors would never be
    // asked for, which is the same class of bug as §0.14's disappearing layer,
    // reached from the streamer instead of from the compositor.
    //
    // A second pass rather than a merged filter: the two coverage sources are
    // genuinely different questions and `chunksCoveredByPlacements()` belongs to
    // a system that has no business knowing layers exist.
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

    // Nearest first. The budget means only part of the queue is served this
    // tick, so the order decides what the user sees appear first, and it should
    // be what they are closest to.
    std::sort(wanted.begin(), wanted.end(),
              [&](const ChunkRef& a, const ChunkRef& b) {
                  return distanceSqToChunkCentre(config, a.cx, a.cy, a.cz, anchor)
                       < distanceSqToChunkCentre(config, b.cx, b.cy, b.cz, anchor);
              });

    // ...and then the cap, which is why the sort has to come first: what is
    // dropped has to be the FURTHEST chunks and not an arbitrary tail of
    // whatever order the placement filter happened to produce. See
    // desiredChunkCap().
    const size_t cap = desiredChunkCap();
    m_stats.desiredChunksCapped = 0;
    if (wanted.size() > cap) {
        m_stats.desiredChunksCapped = static_cast<uint32_t>(wanted.size() - cap);
        wanted.resize(cap);
    }

    // The mirror is trued up against the arena before it is consulted. An arena
    // eviction is silent by design -- it happens inside somebody else's
    // makeResident() -- so this is the one place that can notice a chunk left.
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

    // ========================================================================
    // DISTANCE DOES NOT EVICT ANYTHING WHEN THE ARENA OWNS THE PAGES.
    //
    // The band below is hysteresis around a guess, and the guess is "far away
    // means not needed". With a bounded arena and a visibility heatmap behind
    // it, that guess is strictly worse than the truth: a chunk past evictRadius
    // that nothing needs the slot for costs nothing to keep and a decode or a
    // full CSG re-evaluation to get back. Capacity is what should evict, and
    // the coldest chunk is what it should take -- neither of which is a
    // question this type is in a position to answer.
    //
    // So the queue stays empty and evictChunks() has nothing to do. Note this
    // is not merely "skip the retirePage call": leaving the queue populated and
    // guarding the call site would still have the streamer drop chunks out of
    // m_resident and re-request them on the next boundary crossing, which is the
    // same churn wearing a different hat.
    // ========================================================================
    m_evictQueue.clear();
    if (m_pager) return;

    // Eviction is against evictRadius, NOT against the desired set. The gap
    // between the two radii is the hysteresis band: a chunk that has drifted out
    // of loadRadius but not yet past evictRadius stays resident, so a camera
    // hovering on the boundary does not load and evict the same chunk on
    // alternate frames.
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
// LOADING, THROUGH THE PAGER
//
// The same queue and the same budget, and almost nothing else in common with
// the function above. Three things are different and each of them is the point:
//
//   1. NOTHING ALLOCATES. makeResident() moves the chunk into an arena slot
//      whose page was reserved at startup, so there is no allocPage(), no
//      zeroing memset on somebody else's stream, and therefore no page-clear
//      event to fence against -- the memset the pager does issue is on OUR
//      stream, ordered ahead of everything below by construction.
//
//   2. ONLY THE CHUNKS THE PAGER LEFT EMPTY GET STAMPED. A chunk that came back
//      Decoded holds a user's sculpt, restored from its bitstream; one that came
//      back Regenerated has already had the identical restore-and-stamp run over
//      it from inside the pager. Stamping either again is at best redundant work
//      and at worst a second application of a subtractive placement over density
//      that already had it taken out. `Cleared` is the only status that means
//      "this page is zero and somebody has to fill it".
//
//   3. A REFUSAL IS NOT A DROP. The detached path erases served entries whether
//      or not they materialised, because a chunk that lost the race for a page
//      would be picked up by the next rebuildDesiredSet(). Under the pager
//      ArenaFull is ordinary back-pressure that clears within a tick or two, and
//      the next rebuild only happens when the camera crosses a chunk boundary --
//      which it may never do again. So the queue keeps them.
//
// EVERY CHUNK THIS TICK TOUCHES IS PINNED UNTIL THE STAMP IS ISSUED. Without
// that, the makeResident() for the fortieth chunk is free to evict the third one
// -- whose page index is already sitting in m_tickParams, and whose stamp would
// then be written into a page the arena has given to somebody else. That is the
// same class of bug as shift 14's, and it is invisible: the geometry lands in a
// real page, for a real chunk, that nothing ever authored.
// ===========================================================================
uint32_t VoxelStreamer::loadChunksPaged(std::vector<ChunkRef>& queue, uint32_t budget) {
    if (budget == 0 || queue.empty()) return 0;

    const uint32_t take = std::min<uint32_t>(budget, static_cast<uint32_t>(queue.size()));

    m_tickChunks.clear();
    m_tickParams.clear();
    m_pinnedThisTick.clear();

    // Released on every path out, including the two early returns below. A pin
    // leaked here strands an arena slot for the rest of the session, and the
    // symptom is chunks that stop streaming in some minutes later.
    struct PinScope {
        VoxelStreamer* self;
        ~PinScope() {
            for (const ChunkRef& ref : self->m_pinnedThisTick) {
                self->m_pager->unpin(ref.cx, ref.cy, ref.cz);
            }
            self->m_pinnedThisTick.clear();
        }
    } pinScope{ this };

    uint32_t served = 0;      ///< entries that leave the queue
    uint32_t deferred = 0;
    uint32_t residentNow = 0; ///< chunks that have density behind them after this

    for (uint32_t i = 0; i < take; ++i) {
        const ChunkRef& ref = queue[i];

        uint32_t pageIndex = UINT32_MAX;
        const ResidencyStatus st = m_pager->makeResident(
            ref.cx, ref.cy, ref.cz, pageIndex, m_stream, DensityPager::ResidencyMode::NonBlocking);

        if (st == ResidencyStatus::ArenaFull) {
            // Stop rather than skip. Every later entry in the queue is further
            // from the camera, so if the nearest one cannot be served none of
            // them should be, and asking anyway would spend the rest of the
            // budget collecting the same answer.
            deferred = take - i;
            break;
        }

        ++served;

        if (st == ResidencyStatus::Invalid) continue;   // outside the grid; never loadable

        m_pager->pin(ref.cx, ref.cy, ref.cz);
        m_pinnedThisTick.push_back(ref);

        m_resident.insert(ref.macroIdx);
        ++residentNow;

        // Already filled, by the decoder or by the regenerator. See point 2.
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

    // Both lists together, for the reason spelled out in loadChunks(): the AST
    // evaluator compiles chunk i's program from the ref and runs it over the
    // param's page, so a permutation applied to one and not the other writes
    // every chunk's field into some other chunk.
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

    // No page-clear fence and no separate table flush: makeResident() issued
    // both the zeroing memset and the table upload on m_stream, ahead of this.
    CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, m_tickParams.data(),
                                 (size_t)chunkCount * sizeof(RockChunkParams), m_stream));

    m_modifiers->stampPlacementsInto(m_dChunkList, m_tickParams, m_tickChunks, m_stream);

    // AFTER the stamp is issued, and tagged Procedural because it is: every byte
    // of it came from re-evaluating placements the registry already holds. The
    // arena needs telling or it thinks these slots still match a bitstream that
    // does not exist, and evicts one without arranging for anything to put it
    // back. The tag is only believed when a regenerator is installed to make
    // good on it -- see DensityPager::markWritten.
    for (const ChunkRef& ref : m_tickChunks) {
        m_pager->markWritten(ref.cx, ref.cy, ref.cz, WriteSource::Procedural);
    }

    return residentNow;
}

// ===========================================================================
// THE L2 TARGET -- WHAT THE RADIUS ACTUALLY ASKS FOR NOW
//
// One queue entry is a CHUNK and one read is a SECTOR of 64 of them, so this
// loop is mostly a hash lookup that says "already have it". That ratio is the
// whole argument for aiming the radius here: the same sphere that cost tens of
// thousands of 32 KiB residency requests costs a few hundred reads of ~126 KiB
// containers, into a pool that is allowed to forget them again.
//
// ⚠️ AND NOTHING HERE TOUCHES L1, WHICH IS THE POINT AND ALSO THE RISK. A
// sector in L2 is not a chunk anybody can draw; it becomes drawable when
// something asks the compositor for it, and under this shift the only things
// that ask are the screen-space feedback and the scout. If the world
// is streaming (sectorsFaulted climbing) and the picture is empty, the fault is
// downstream of here -- see DensityPager::notePageVisibility().
// ===========================================================================
uint32_t VoxelStreamer::streamSectorsL2(uint32_t budget) {
    if (m_loadQueue.empty()) return 0;

    // No compressed density in this world at all. Retiring the queue rather than
    // carrying it is deliberate: it would be rebuilt identically on the next
    // boundary crossing, and leaving it non-empty would hold the priming ramp
    // shut forever -- the ramp grows only while the queue is drained, so a queue
    // nothing can serve would pin the active radius at its starting value.
    if (!m_layers || m_layers->empty()) {
        const uint32_t retired = static_cast<uint32_t>(m_loadQueue.size());
        m_loadQueue.clear();
        return retired;
    }

    // The scan bound. See the declaration: the BUDGET counts reads, but a queue
    // whose sectors are all resident would otherwise be walked end to end in one
    // tick, and after a teleport that is tens of thousands of entries.
    const uint32_t maxScan = budget * kPagesPerSector;
    const uint32_t take = std::min<uint32_t>(maxScan, static_cast<uint32_t>(m_loadQueue.size()));

    uint32_t served = 0;
    uint32_t reads = 0;

    for (uint32_t i = 0; i < take && reads < budget; ++i) {
        const ChunkRef& ref = m_loadQueue[i];

        for (const std::unique_ptr<VoxelLayer>& owned : m_layers->layers()) {
            VoxelLayer* layer = owned.get();
            if (!layer || !layer->covers(ref.cx, ref.cy, ref.cz)) continue;

            const uint32_t sector = layer->sectorOfChunk(ref.macroIdx);
            if (sector == kInvalidSector) continue;

            ++m_stats.sectorsRequested;

            // The cheap question first, and it is the one that is asked 63 times
            // out of 64. `ensureSectorResident()` would answer it identically;
            // asking here is what lets the read budget mean reads.
            if (layer->store().hasSector(0, sector)) {
                ++m_stats.sectorsAlreadyResident;
                continue;
            }

            if (layer->ensureSectorResident(0, sector)) {
                ++m_stats.sectorsFaulted;
                ++reads;
            }
        }

        ++served;
    }

    m_loadQueue.erase(m_loadQueue.begin(), m_loadQueue.begin() + served);
    return served;
}

// ===========================================================================
// WHAT THE SCREEN ASKED FOR
//
// The pager receives the PageID readback and knows exactly which chunks the
// frame drew and does not have resident. It hands them here rather than faulting
// them in itself, and the reason is not layering -- read the section in this
// file's header, and DensityPager::takeVisibilityRequests(). In one line: a
// fault-in runs the CSG evaluator, whose single scratch buffers are safe only
// per stream, and the pager's tick is on a different one.
//
// Served through loadChunksPaged() like everything else here, so these chunks
// get the same pin scope, the same announcement (`Requested`, which is what
// puts them in front of the bake) and the same stream as the shell.
// ===========================================================================
void VoxelStreamer::rebuildVisibleQueue() {
    m_visibleQueue.clear();
    m_stats.visibleRequested = 0;
    if (!m_pager) return;

    const int32_t gridX = static_cast<int32_t>(m_svo->getGridX());
    const int32_t gridY = static_cast<int32_t>(m_svo->getGridY());
    const int32_t gridZ = static_cast<int32_t>(m_svo->getGridZ());
    if (gridX <= 0 || gridY <= 0 || gridZ <= 0) return;

    // The whole tick budget as the ceiling. The pager applies its own
    // maxRequestsPerTick on top, so the smaller of the two wins and neither has
    // to know about the other.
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

// ===========================================================================
// WHAT THE SCOUT ASKED FOR
//
// Read voxelStreamer.h's section on this and then svoScout.h. In one sentence:
// screen-space feedback reads the G-buffer, so it can only ask for chunks that
// are ALREADY drawn, so a purely feedback-driven L1 has "empty world" as a
// fixed point -- and the scout is the pass that can ask for something nothing
// is drawing yet.
//
// ⚠️ THIS SERVES THE CASCADE-0 HALF ONLY, and the split was made inside the
// scout rather than here. A cascade-0 request is a MACRO CHUNK index and needs
// no translation; a deeper one is a GROUP into a coarse cascade's own table and
// belongs to CoarsePager and the bake. Taking one list and filtering it here
// would put the index-space rule in a second place, which is how
// DensityPager::notePageVisibility() once fed a LOD2 group index to an arena
// keyed by chunks and held an unrelated region of the world resident.
//
// Served through loadChunksPaged() like everything else here, so these chunks
// get the same pin scope, the same announcement and the same stream.
// ===========================================================================
void VoxelStreamer::rebuildScoutQueue() {
    m_scoutQueue.clear();
    m_stats.scoutRequested = 0;

    if (!m_pager || !m_config.scoutEnabled || !m_scout.isReady()) return;

    const int32_t gridX = static_cast<int32_t>(m_svo->getGridX());
    const int32_t gridY = static_cast<int32_t>(m_svo->getGridY());
    const int32_t gridZ = static_cast<int32_t>(m_svo->getGridZ());
    if (gridX <= 0 || gridY <= 0 || gridZ <= 0) return;

    if (m_scout.takeFineRequests(m_scoutScratch) == 0) return;

    m_scoutQueue.reserve(m_scoutScratch.size());
    for (const uint32_t macroIdx : m_scoutScratch) {
        const int32_t cy = static_cast<int32_t>(macroIdx / (uint32_t)(gridX * gridZ));
        const int32_t cz = static_cast<int32_t>((macroIdx / (uint32_t)gridX) % (uint32_t)gridZ);
        const int32_t cx = static_cast<int32_t>(macroIdx % (uint32_t)gridX);

        // The bound test also covers a readback recorded against a DIFFERENT
        // world, which is what a scene load looks like from here: the ring
        // still holds a tick of the old grid's indices.
        if (cx >= gridX || cy >= gridY || cz >= gridZ) continue;

        // Already resident is the COMMON case rather than an edge one: the
        // march reports what was missing a tick ago, and the screen's own
        // requests may well have brought it in since. Filtered here so
        // `scoutRequested` reads as "how much of what the camera can see is
        // still missing" rather than as "how many ids the readback carried".
        if (m_pager->arena().isResident(macroIdx)) continue;

        ChunkRef ref{};
        ref.cx = cx; ref.cy = cy; ref.cz = cz;
        ref.macroIdx = macroIdx;
        m_scoutQueue.push_back(ref);
    }

    m_stats.scoutRequested = static_cast<uint32_t>(m_scoutQueue.size());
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
