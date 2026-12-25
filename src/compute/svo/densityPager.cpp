#include "compute/svo/densityPager.h"
#include "core/profiler.h"

#include "compute/streaming/packetContainer.h"
#include "core/logger.h"
#include "core/pageIdFeedback.h"

#include <algorithm>

namespace compute::svo {
void HostBitstreamStore::put(uint32_t macroIdx, const uint8_t* data, size_t bytes) {
    auto& slot = m_streams[macroIdx];
    m_bytes -= slot.size();
    slot.assign(data, data + bytes);
    m_bytes += slot.size();
}

const std::vector<uint8_t>* HostBitstreamStore::get(uint32_t macroIdx) const {
    const auto it = m_streams.find(macroIdx);
    return it == m_streams.end() ? nullptr : &it->second;
}

bool HostBitstreamStore::has(uint32_t macroIdx) const {
    return m_streams.find(macroIdx) != m_streams.end();
}

const char* toString(ResidencyStatus status) {
    switch (status) {
        case ResidencyStatus::AlreadyResident: return "AlreadyResident";
        case ResidencyStatus::Decoded:         return "Decoded";
        case ResidencyStatus::Cleared:         return "Cleared";
        case ResidencyStatus::Regenerated:     return "Regenerated";
        case ResidencyStatus::ArenaFull:       return "ArenaFull";
        case ResidencyStatus::Invalid:         return "Invalid";
        case ResidencyStatus::Missing:         return "Missing";
    }
    return "?";
}

bool DensityPager::initialize(CudaManager* cuda, SvoManager* svo,
                              const DensityArenaConfig& config,
                              IBitstreamStore* store) {
    if (!cuda || !cuda->isAvailable() || !svo) return false;

    m_cuda = cuda;
    m_svo  = svo;
    m_store = store ? store : &m_ownedStore;

    m_gridX = svo->getGridX();
    m_gridY = svo->getGridY();
    m_gridZ = svo->getGridZ();

    if (!m_pages) {
        memory::UnifiedPagePool* pool = svo->unifiedPool();
        if (pool && pool->isReady()) {
            CascadeBudgetConfig budget;
            budget.maxLod = 1;

            m_ownedPages = std::make_unique<GlobalPageManager>();
            if (m_ownedPages->initialize(svo, pool, budget)) {
                m_pages = m_ownedPages.get();
                LOG_INFO("[DensityPager] No global page manager was injected; this pager owns a "
                         "private one over the same pool, spanning cascade 0 alone. A LOD0 page "
                         "is a root there, so it implies no ancestor chain to fund.");
            } else {
                m_ownedPages.reset();
            }
        }
    }

    if (!m_pages) {
        LOG_ERROR("[DensityPager] there is no page ledger to allocate from.");
        return false;
    }

    DensityArenaConfig arenaConfig = config;
    arenaConfig.slotCount = svo->mipCapacityPages();
    m_arena.initialize(arenaConfig);

    if (m_residencyPolicy.initialize(&m_arena, m_pages, m_gridX, m_gridY, m_gridZ)) {
        m_arena.setResidencyPolicy(&m_residencyPolicy);

        if (m_pages->registerCascade(0, &m_residencyPolicy, &m_residencyPolicy)) {
            CascadePageOwner* owner = m_pages->owner(0);
            m_pages->setEvictionStateResolver(0, [this, owner](PageKey key) {
                const uint32_t macroIdx = owner->unitIndexOf(key);
                const bool inL2 = m_sectorStore && macroIdx != UINT32_MAX
                               && m_sectorStore->hasPage(0, macroIdx);
                return inL2 ? SVO_PAGE_L2_AVAILABLE : SVO_PAGE_COMPRESSED;
            });
            owner->setRevokeObserver([this](PageKey key, uint32_t pageIndex) {
                m_residencyPolicy.onPageRevoked(key, pageIndex);
            });
        } else {
            LOG_ERROR("[DensityPager] LOD0 has no page-table owner; an evicted entry would keep "
                      "pointing at a page the ledger has already handed to somebody else.");
        }
    } else {
        LOG_ERROR("[DensityPager] the coordinator could not take LOD0 residency; "
                  "falling back to the arena's own LRU");
    }

    if (!m_encoder.initialize(cuda)) {
        LOG_ERROR("[DensityPager] SectorEncoder init failed");
        return false;
    }
    if (!m_decoder.initialize(cuda)) {
        LOG_ERROR("[DensityPager] SectorDecoder init failed");
        return false;
    }

    m_slotOwesAnnounce.assign(m_arena.config().slotCount, 0u);

    CUDA_CHECK(cuMemAlloc(&m_dMipChunk, sizeof(RockChunkParams) * kPagesPerSector));
    m_mipParams.reserve(kPagesPerSector);

    m_faultSlots.reserve(kPagesPerSector);
    m_faultPages.reserve(kPagesPerSector);
    m_faultMacros.reserve(kPagesPerSector);

    LOG_INFO("[DensityPager] Ready: {} arena slots ({:.1f} MiB of density) against one "
             "unpartitioned pool. The cache holds no truth -- every slot is derived output and "
             "an eviction is a pure drop.",
             m_arena.config().slotCount,
             m_arena.arenaBytes() / (1024.0 * 1024.0));
    return true;
}

void DensityPager::destroy() {
    if (m_cuda && m_cuda->isAvailable()) {
        CUDA_CHECK(cuCtxSynchronize());
    }

    if (m_dMipChunk)  { cuMemFree(m_dMipChunk);  m_dMipChunk  = 0; }

    m_encoder.destroy();
    m_decoder.destroy();
    m_arena.reset();
    m_slotOwesAnnounce.clear();
    m_residencyPolicy.destroy();
    m_pages = nullptr;
    m_ownedPages.reset();
    m_ownedStore.clear();

    m_regenerate = nullptr;

    m_cuda = nullptr;
    m_svo  = nullptr;
    m_store = nullptr;
}

void DensityPager::macroToCoord(uint32_t macroIdx, int32_t& cx, int32_t& cy, int32_t& cz) const {
    const uint32_t perLayer = m_gridX * m_gridZ;
    cy = static_cast<int32_t>(macroIdx / perLayer);
    const uint32_t rem = macroIdx % perLayer;
    cz = static_cast<int32_t>(rem / m_gridX);
    cx = static_cast<int32_t>(rem % m_gridX);
}

ResidencyStatus DensityPager::makeResident(int32_t cx, int32_t cy, int32_t cz,
                                           uint32_t& outPageIndex, CUstream stream,
                                           ResidencyMode mode, ResidencyPurpose purpose) {
    // Forced is a debug affordance (probeUnit) that predates the window and never meant
    // anything to the composer either; it is kept in the signature so probeUnit still
    // reads as intent.
    (void)mode;

    outPageIndex = UINT32_MAX;
    if (!m_cuda || !inGrid(cx, cy, cz)) return ResidencyStatus::Invalid;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    PROFILE_CPU("pager: makeResident");

    // THE WINDOW FIRST, AND ON A HIT NOTHING ELSE RUNS. It answers Missing rather than
    // falling through when the chunk is inside a baked footprint -- there the read is in
    // flight and a hole is the honest answer; rebuilding from CSG would be correct and
    // would put the cost this shift deleted straight back into the frame.
    if (streamed()) {
        const ResidencyStatus st =
            makeResidentStreamed(cx, cy, cz, macroIdx, outPageIndex, stream, purpose);
        if (st != ResidencyStatus::Missing) return st;

        // Inside a baked footprint the window owns the answer. Outside it -- a live CSG
        // tree, a scene never baked -- there is no window to wait for.
        if (m_bakedCoverage && m_bakedCoverage(cx, cy, cz)) return ResidencyStatus::Missing;
    }

    return makeResidentComposed(cx, cy, cz, macroIdx, outPageIndex, stream, purpose);
}

DensityPager::BatchedResidency DensityPager::makeResidentBatched(
        int32_t cx, int32_t cy, int32_t cz, uint32_t& outPageIndex,
        DeferredPageCopy& outCopy, ResidencyPurpose purpose) {
    outPageIndex = UINT32_MAX;
    outCopy = DeferredPageCopy{};

    if (!m_cuda || !inGrid(cx, cy, cz)) return BatchedResidency::Invalid;

    // No window at all -- an unbaked world, or a test with no streamer. Nothing here can
    // be deferred, because there is nothing to copy FROM.
    if (!streamed()) return BatchedResidency::NeedsComposer;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    // ALREADY IN THE ARENA. Same reasoning as the immediate path: the page holds a copy the
    // streamer handed over, and the window dropping the source does not make that copy
    // wrong. Nothing is owed, so this costs the batch neither a pair nor a table write.
    if (m_arena.isResident(macroIdx)) {
        uint32_t slot = 0, evicted = UINT32_MAX;
        const AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evicted);
        if (acquired == AcquireStatus::Full) {
            ++m_stats.arenaFull;
            return BatchedResidency::ArenaFull;
        }

        outPageIndex = slot;

        if (purpose == ResidencyPurpose::Requested && m_slotOwesAnnounce[slot]) {
            m_slotOwesAnnounce[slot] = 0;
            m_svo->announceChunkMeshable(cx, cy, cz);
            ++m_stats.deferredAnnouncements;
        }
        return BatchedResidency::AlreadyResident;
    }

    CUdeviceptr source = 0;
    const ToroidalPageCache::WindowResidency found =
        m_toroidal->findChunk(0, cx, cy, cz, source);

    if (found != ToroidalPageCache::WindowResidency::Page) {
        ++m_stats.streamMisses;
        if (found == ToroidalPageCache::WindowResidency::Outside) ++m_stats.streamOutside;

        // Inside a baked footprint the window owns the answer and a hole is honest.
        // Outside it -- a live CSG tree, a scene never baked, a RAW layer on path B --
        // there is no window to wait for and only the composer can answer.
        if (m_bakedCoverage && m_bakedCoverage(cx, cy, cz)) return BatchedResidency::Missing;
        return BatchedResidency::NeedsComposer;
    }

    uint32_t slot = 0, evictedMacro = UINT32_MAX;

    m_residencyPolicy.setDemandGrants(purpose != ResidencyPurpose::BoundarySample);
    const AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro);
    m_residencyPolicy.setDemandGrants(true);

    if (acquired == AcquireStatus::Full) {
        ++m_stats.arenaFull;
        return BatchedResidency::ArenaFull;
    }

    outPageIndex = slot;
    (void)evictedMacro;
    syncEvictionStats();

    // THE COPY, HANDED BACK RATHER THAN ISSUED. Both ends are resolved here because both
    // addressings live here: `source` came out of the toroidal window and the destination
    // is this arena's slot. Nothing downstream has to understand either.
    outCopy.src = source;
    outCopy.dst = m_svo->getVoxelPool(0) + (size_t)slot * SVO_PAGE_VOXELS;

    const bool announceNow = purpose == ResidencyPurpose::Requested;
    m_slotOwesAnnounce[slot] = announceNow ? 0u : 1u;
    if (!announceNow) ++m_stats.boundarySampleFaults;

    // The host page table is written NOW and uploaded LATER. The dirty range accumulates
    // across the whole batch, so the caller's single flush covers every grant in it --
    // which is the second half of what this call defers and the larger half in a frame
    // where the grants are scattered across the table.
    m_svo->setPageIndexForChunk(cx, cy, cz, slot, announceNow);

    ++m_stats.streamHits;
    return BatchedResidency::Deferred;
}

// THE COMPOSER. Preserved deliberately: a bake cannot contain a live CSG tree or an edit
// made after it, and this is the only path that can produce either. It is LOD0 only --
// CoarsePager has no equivalent any more, by design.
ResidencyStatus DensityPager::makeResidentComposed(int32_t cx, int32_t cy, int32_t cz,
                                                   uint32_t macroIdx, uint32_t& outPageIndex,
                                                   CUstream stream,
                                                   ResidencyPurpose purpose) {
    uint32_t slot = 0, evictedMacro = UINT32_MAX;

    m_residencyPolicy.setDemandGrants(purpose != ResidencyPurpose::BoundarySample);
    AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro);
    m_residencyPolicy.setDemandGrants(true);

    if (acquired == AcquireStatus::Full) {
        ++m_stats.arenaFull;
        return ResidencyStatus::ArenaFull;
    }

    outPageIndex = slot;

    if (acquired == AcquireStatus::AlreadyResident) {
        if (purpose == ResidencyPurpose::Requested && m_slotOwesAnnounce[slot]) {
            m_slotOwesAnnounce[slot] = 0;
            m_svo->announceChunkMeshable(cx, cy, cz);
            ++m_stats.deferredAnnouncements;
        }
        return ResidencyStatus::AlreadyResident;
    }

    (void)evictedMacro;
    syncEvictionStats();

    CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)outPageIndex * SVO_PAGE_VOXELS;
    CUDA_CHECK(cuMemsetD8Async(page0, 0, SVO_PAGE_VOXELS, stream));

    bool decoded = false;
    {
        PROFILE_CPU("pager: decodeInto");
        decoded = decodeInto(macroIdx, outPageIndex, stream);
    }

    if (!decoded && m_sectorStore && m_sectorStore->hasPage(0, macroIdx)) {
        PROFILE_CPU("pager: faultInSector");
        decoded = faultInSector(macroIdx, slot, outPageIndex, stream);
    }

    bool regenerated = false;
    if (!decoded && m_regenerate) {
        PROFILE_CPU("pager: regenerate");
        regenerated = m_regenerate(cx, cy, cz, outPageIndex, stream);
        if (regenerated) regenerateMips(macroIdx, outPageIndex, stream);

    }

    const uint32_t* table = m_svo->getHostPageTable();
    const bool gainedDensity = !table || table[macroIdx] != SVO_PAGE_COMPRESSED;

    const bool wantsMesh   = gainedDensity || decoded;
    const bool announceNow = wantsMesh && purpose == ResidencyPurpose::Requested;

    m_slotOwesAnnounce[slot] = (wantsMesh && !announceNow) ? 1u : 0u;
    if (m_slotOwesAnnounce[slot]) ++m_stats.boundarySampleFaults;

    m_svo->setPageIndexForChunk(cx, cy, cz, outPageIndex, announceNow);

    if (announceNow && !gainedDensity) {
        m_svo->announceChunkMeshable(cx, cy, cz);
        ++m_stats.deferredAnnouncements;
    }

    {
        PROFILE_CPU("pager: flushTable");
        m_svo->flushTableToGPU(stream);
    }

    if (decoded || regenerated) ++m_stats.composerFallbacks;

    if (decoded)     { ++m_stats.decodes;       return ResidencyStatus::Decoded; }
    if (regenerated) { ++m_stats.regenerations; return ResidencyStatus::Regenerated; }
    ++m_stats.clears;
    return ResidencyStatus::Cleared;
}

ResidencyStatus DensityPager::makeResidentStreamed(int32_t cx, int32_t cy, int32_t cz,
                                                   uint32_t macroIdx,
                                                   uint32_t& outPageIndex, CUstream stream,
                                                   ResidencyPurpose purpose) {
    // ALREADY IN THE ARENA. The page holds a copy the streamer handed over; the window
    // dropping the source does not make that copy wrong, it makes it the last thing that
    // was true there, and the ledger's own eviction is what retires it.
    if (m_arena.isResident(macroIdx)) {
        uint32_t slot = 0, evicted = UINT32_MAX;
        const AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evicted);
        if (acquired == AcquireStatus::Full) {
            ++m_stats.arenaFull;
            return ResidencyStatus::ArenaFull;
        }

        outPageIndex = slot;

        if (purpose == ResidencyPurpose::Requested && m_slotOwesAnnounce[slot]) {
            m_slotOwesAnnounce[slot] = 0;
            m_svo->announceChunkMeshable(cx, cy, cz);
            ++m_stats.deferredAnnouncements;
        }
        return ResidencyStatus::AlreadyResident;
    }

    // THE LOOKUP. Three modulos and a compare, and a miss costs exactly that -- no arena
    // slot is taken, no page is cleared, and no work is scheduled to change the answer.
    // The streamer is already sweeping for this cell; asking twice would not make the disk
    // faster, and taking a page for it would evict something that IS resident to hold air.
    //
    // findChunk rather than find, so the two kinds of miss are separable here as they
    // already were on the coarse side: a cell the window does not REACH is not waiting on
    // the disk, and counting it as one hid a mis-sized window behind a healthy-looking
    // hole count.
    CUdeviceptr source = 0;
    const ToroidalPageCache::WindowResidency found =
        m_toroidal->findChunk(0, cx, cy, cz, source);

    if (found != ToroidalPageCache::WindowResidency::Page) {
        ++m_stats.streamMisses;
        if (found == ToroidalPageCache::WindowResidency::Outside) ++m_stats.streamOutside;
        return ResidencyStatus::Missing;
    }

    uint32_t slot = 0, evictedMacro = UINT32_MAX;

    m_residencyPolicy.setDemandGrants(purpose != ResidencyPurpose::BoundarySample);
    const AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro);
    m_residencyPolicy.setDemandGrants(true);

    if (acquired == AcquireStatus::Full) {
        ++m_stats.arenaFull;
        return ResidencyStatus::ArenaFull;
    }

    outPageIndex = slot;
    (void)evictedMacro;
    syncEvictionStats();

    // ONE 32 KiB VRAM-TO-VRAM COPY, AND THAT IS THE WHOLE FILL. No memset first: the copy
    // covers the page exactly, and clearing it beforehand was 32 KiB of write bandwidth
    // spent on bytes that were about to be overwritten.
    const CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)slot * SVO_PAGE_VOXELS;
    CUDA_CHECK(cuMemcpyDtoDAsync(page0, source, SVO_PAGE_VOXELS, stream));

    // NO MIP BUILD. The bake writes every cascade, so the pyramid over this chunk arrives
    // from disk as coarse pages rather than being rebuilt from the fine one on arrival --
    // two generate_brick_mip_kernel launches per chunk, deleted.

    const bool announceNow = purpose == ResidencyPurpose::Requested;
    m_slotOwesAnnounce[slot] = announceNow ? 0u : 1u;
    if (!announceNow) ++m_stats.boundarySampleFaults;

    m_svo->setPageIndexForChunk(cx, cy, cz, slot, announceNow);
    m_svo->flushTableToGPU(stream);

    ++m_stats.streamHits;
    return ResidencyStatus::Decoded;
}

void DensityPager::setRegenerator(Regenerator regenerator) {
    const bool was = allowsDiscard();
    m_regenerate = std::move(regenerator);

    if (was != allowsDiscard()) {
        LOG_INFO("[DensityPager] Procedural density may now be {} on eviction.",
                 allowsDiscard() ? "DISCARDED and rebuilt from the scene"
                                 : "kept (no regenerator; every write counts as user data)");
    }
}

bool DensityPager::decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream) {
    // UNCACHED ON PURPOSE. This is the per-chunk durable tier, and it is the one store in
    // the engine that is rewritten IN PLACE: writeDurableChunk() re-encodes an edited
    // chunk under the same macroIdx, and an edit that happens to compress to the same
    // length would be indistinguishable in VRAM from the bytes it replaced. It is also the
    // cold path -- only edited chunks are here, at ~11 KiB each against a sector's ~700 KiB
    // -- so naming it would buy a few hundred KiB of bus traffic and cost the only tier
    // where staleness is reachable.
    const std::vector<uint8_t>* blob = m_store ? m_store->get(macroIdx) : nullptr;
    if (!blob || blob->empty()) return false;

    if (!m_decoder.decode(blob->data(), blob->size(), m_svo->getVoxelPool(0),
                          &pageIndex, 1, stream)) {
        return false;
    }

    regenerateMips(macroIdx, pageIndex, stream);
    return true;
}

bool DensityPager::faultInSector(uint32_t macroIdx, uint32_t slot, uint32_t pageIndex,
                                 CUstream stream) {
    const SectorSpace* space = m_sectorSpace ? m_sectorSpace->cascade(0) : nullptr;
    if (!space) return false;

    const uint32_t sectorIndex = space->sectorOf(macroIdx);
    if (sectorIndex == kInvalidSector) return false;


    const uint64_t occupancy = m_sectorStore->occupancyOf(0, sectorIndex);
    if (occupancy == 0) return false;

    const uint32_t wantedSlot = space->slotOf(macroIdx);

    m_faultSlots.clear();
    m_faultPages.clear();
    m_faultMacros.clear();

    uint64_t taken = 0;
    const uint32_t budget = m_arena.config().sectorPrefetchPages;
    bool refused = false;

    for (uint32_t s = 0; s < kPagesPerSector; ++s) {
        if ((occupancy & (1ull << s)) == 0) continue;

        const uint32_t sibMacro = space->pageAt(sectorIndex, s);
        if (sibMacro == UINT32_MAX) continue;

        if (s == wantedSlot) {
            m_faultSlots.push_back(slot);
            m_faultPages.push_back(pageIndex);
            m_faultMacros.push_back(sibMacro);
            taken |= (1ull << s);
            continue;
        }

        if (m_faultSlots.size() >= budget) { refused = true; continue; }

        if (m_arena.isResident(sibMacro)) continue;

        if (!m_pages || !m_pages->hasHeadroom()) { refused = true; continue; }

        uint32_t sibSlot = 0, evicted = UINT32_MAX;
        const AcquireStatus got = m_arena.acquire(sibMacro, sibSlot, evicted);
        if (got == AcquireStatus::Full) { refused = true; continue; }
        if (got == AcquireStatus::AlreadyResident) continue;

        (void)evicted;
        syncEvictionStats();

        const uint32_t sibPage = sibSlot;
        CUDA_CHECK(cuMemsetD8Async(m_svo->getVoxelPool(0) + (size_t)sibPage * SVO_PAGE_VOXELS,
                                   0, SVO_PAGE_VOXELS, stream));

        m_faultSlots.push_back(sibSlot);
        m_faultPages.push_back(sibPage);
        m_faultMacros.push_back(sibMacro);
        taken |= (1ull << s);
    }

    if (m_faultSlots.empty() || (taken & (1ull << wantedSlot)) == 0) return false;

    const std::vector<uint8_t>* held = m_sectorStore->getSector(0, sectorIndex);
    if (!held || held->empty()) return false;

    // TOC INDEX, NOT SECTOR SLOT. The container packs its chunks densely in slot order, so
    // the chunk for slot s sits at TOC index popcount(occupancy below s). One pass builds
    // the mask against the container's OWN occupancy -- the header these bytes carry is
    // what the TOC is laid out against, and the store's index of it is not.
    //
    // This replaces a rewrite of the container on the CPU, one parse-and-rebuild of the
    // whole sector per unwanted sibling. The decoder skips those chunks itself now, which
    // is the only form of the operation that survives the bytes arriving straight in VRAM.
    const uint64_t containerOccupancy =
        compute::streaming::containerOccupancy(held->data(), held->size());
    if (containerOccupancy == 0) return false;

    uint64_t chunkMask = 0;
    uint32_t tocIndex = 0;
    for (uint32_t s = 0; s < kPagesPerSector; ++s) {
        if ((containerOccupancy & (1ull << s)) == 0) continue;
        if (taken & (1ull << s)) chunkMask |= (1ull << tocIndex);
        ++tocIndex;
    }

    if (taken != containerOccupancy) ++m_stats.sectorPartials;

    const uint32_t count = static_cast<uint32_t>(m_faultPages.size());

    SectorDecodeRequest request;
    request.hostContainer   = held->data();
    request.bytes           = held->size();
    // NAMES THE SECTOR IN VRAM, and this is the whole of the change: the decoder does the
    // upload itself, out of its own pinned ring, so the second fault into this sector
    // crosses the bus with nothing but its page indices. The host pointer stays -- it is
    // the source for the FIRST upload, and it is also what routes a RAW-format container
    // down decodeRaw(), which has no cache and needs none.
    //
    // The key carries the store as well as the sector: one ring is shared with the coarse
    // pager, whose containers are named by the same makeSectorKey() numbers at LOD >= 1.
    request.cacheKey        = makeBitstreamCacheKey(kEngineSectorStoreTag,
                                                    makeSectorKey(0, sectorIndex));
    request.chunkMask       = chunkMask;
    request.poolBase        = m_svo->getVoxelPool(0);
    request.pageIndices     = m_faultPages.data();
    request.count           = count;
    request.containerChunks = tocIndex;

    if (!m_decoder.decode(request, stream)) {
        return false;
    }

    regenerateMipsBatch(m_faultPages.data(), count, stream);

    for (uint32_t i = 0; i < count; ++i) {
        if (m_faultMacros[i] == macroIdx) continue;

        int32_t sx = 0, sy = 0, sz = 0;
        macroToCoord(m_faultMacros[i], sx, sy, sz);

        m_svo->setPageIndexForChunk(sx, sy, sz, m_faultPages[i],  false);
        m_slotOwesAnnounce[m_faultSlots[i]] = 1u;
        ++m_stats.boundarySampleFaults;
    }

    ++m_stats.sectorFaultIns;
    m_stats.sectorPrefetched += count;
    m_stats.decodes += (count - 1);
    (void)refused;
    return true;
}

void DensityPager::regenerateMips(uint32_t macroIdx, uint32_t pageIndex, CUstream stream) {
    (void)macroIdx;
    regenerateMipsBatch(&pageIndex, 1, stream);
}

void DensityPager::regenerateMipsBatch(const uint32_t* pageIndices, uint32_t count,
                                       CUstream stream) {
    if (!pageIndices || count == 0 || count > kPagesPerSector) return;

    m_mipParams.clear();
    m_mipParams.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        m_mipParams.push_back(RockChunkParams{ 0u, 0u, 0u, 0u, pageIndices[i], 0u });
    }

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dMipChunk, m_mipParams.data(),
                                 sizeof(RockChunkParams) * count, stream));

    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        count, 1, 1,  16, 8, 8,  stream,
        m_dMipChunk, count, m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u);

    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        count, 1, 1,  8, 8, 8,  stream,
        m_dMipChunk, count, m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u);
}

bool DensityPager::pin(int32_t cx, int32_t cy, int32_t cz) {
    return inGrid(cx, cy, cz) && m_arena.pin(macroIndex(cx, cy, cz));
}

bool DensityPager::unpin(int32_t cx, int32_t cy, int32_t cz) {
    return inGrid(cx, cy, cz) && m_arena.unpin(macroIndex(cx, cy, cz));
}

void DensityPager::resetResidency() {
    m_arena.reset();

    std::fill(m_slotOwesAnnounce.begin(), m_slotOwesAnnounce.end(), (uint8_t)0);
}

void DensityPager::notePageVisibility(const uint32_t* packedIds, uint32_t count) {
    for (uint32_t& n : m_visibleByLod) n = 0;

    m_visibleWanted.clear();

    m_lastVisiblePacked.assign(packedIds, packedIds + (packedIds ? count : 0u));

    if (!packedIds) return;

    const uint32_t gridCells = m_gridX * m_gridY * m_gridZ;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t packed = packedIds[i];

        if (!core::pageIdIsValid(packed)) continue;

        const uint32_t macroIdx = core::pageIdChunk(packed);
        const uint32_t lod = core::pageIdLod(packed);
        if (lod < SVO_MAX_LODS) ++m_visibleByLod[lod];

        if (lod != 0 && m_coarseKeyed) continue;

        if (macroIdx >= gridCells) continue;

        m_arena.noteVisible(macroIdx);

        m_residencyPolicy.noteVisible(macroIdx);

        if (m_visibility.enabled && !m_arena.isResident(macroIdx)) {
            m_visibleWanted.push_back(macroIdx);
        }
    }
}

uint32_t DensityPager::takeVisibilityRequests(std::vector<uint32_t>& outMacroIdx, uint32_t max) {
    outMacroIdx.clear();
    if (!m_visibility.enabled || m_visibleWanted.empty() || max == 0) return 0;

    const uint32_t take = std::min<uint32_t>(
        std::min<uint32_t>(max, m_visibility.maxRequestsPerTick),
        static_cast<uint32_t>(m_visibleWanted.size()));

    outMacroIdx.assign(m_visibleWanted.begin(), m_visibleWanted.begin() + take);
    m_visibleWanted.erase(m_visibleWanted.begin(), m_visibleWanted.begin() + take);

    m_stats.visibilityRequests += take;
    return take;
}

bool DensityPager::writeDurableChunk(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                    CUstream stream) {
    if (!m_cuda || !m_store || !inGrid(cx, cy, cz) || pageIndex == UINT32_MAX) return false;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    SectorEncodeRequest request;
    request.poolBase    = m_svo->getVoxelPool(0);
    request.lod         = 0;
    request.sectorIndex = sectorKeyIndex(sectorKeyOfChunk(macroIdx));
    request.pageIndices = { pageIndex };
    request.occupancy   = 1ull;
    request.cls         = BitstreamClass::Durable;

    if (!m_encoder.begin(request, stream)) {
        ++m_stats.encodeFailures;
        return false;
    }

    if (m_encoder.drain() != SectorEncoder::Poll::Completed) {
        m_encoder.finish();
        ++m_stats.encodeFailures;
        return false;
    }

    m_store->put(macroIdx, m_encoder.container(), m_encoder.containerBytes(),
                 BitstreamClass::Durable);
    m_encoder.finish();

    if (m_sectorStore) m_sectorStore->erasePage(0, macroIdx);

    ++m_stats.encodes;
    m_stats.storedBytes = m_store->totalBytes();
    return true;
}

DensityInvalidation DensityPager::invalidateChunk(int32_t cx, int32_t cy, int32_t cz) {
    DensityInvalidation out;
    if (!inGrid(cx, cy, cz)) return out;

    out.inWorld  = true;
    out.macroIdx = macroIndex(cx, cy, cz);

    if (m_sectorStore) out.erasedSector = m_sectorStore->erasePage(0, out.macroIdx);

    const uint32_t slot = m_arena.slotOf(out.macroIdx);
    if (slot != kInvalidSlot) {
        if (slot < m_slotOwesAnnounce.size()) m_slotOwesAnnounce[slot] = 0;

        m_arena.releaseSlotFor(out.macroIdx);
        if (m_pages) m_pages->releasePage(m_residencyPolicy.keyOf(out.macroIdx));

        out.droppedPage = true;
        syncEvictionStats();
    }

    if (m_svo) m_svo->revokePageEntry(0, out.macroIdx, SVO_PAGE_COMPRESSED);

    return out;
}

void DensityPager::update(CUstream stream) {
    (void)stream;
    if (!m_cuda) return;

    m_arena.tick();

    m_residencyPolicy.beginFrame();
}

bool DensityPager::encodeSectorNow(const SectorEncodeRequest& request, CUstream stream,
                                   SectorBitstreamStore* destination) {
    SectorBitstreamStore* store = destination ? destination : m_sectorStore;
    if (!m_cuda || !store) return false;

    if (!m_encoder.begin(request, stream)) return false;

    const SectorEncoder::Poll state = m_encoder.drain();
    if (state != SectorEncoder::Poll::Completed) {
        m_encoder.finish();
        ++m_stats.encodeFailures;
        return false;
    }

    const bool stored = store->putSector(request.lod, request.sectorIndex,
                                                 m_encoder.container(),
                                                 m_encoder.containerBytes(),
                                                 request.cls);
    m_encoder.finish();

    if (stored) {
        ++m_stats.sectorEncodes;
        m_stats.sectorChunks += request.pageIndices.size();
        m_stats.encodes += request.pageIndices.size();
    } else {
        ++m_stats.encodeFailures;
    }
    return stored;
}

}
