#include "compute/svo/wave41Trace.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/cudaTransferTrace.h"
#include "compute/streaming/windowLayerSource.h"
#include "compute/svo/voxelLayer.h"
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
    m_stats = {};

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

    if (!m_decoder.initialize(cuda, compute::svo::SectorDecoder::Pressure::Defer)) {
        LOG_ERROR("[DensityPager] SectorDecoder init failed");
        return false;
    }

    m_slotOwesAnnounce.assign(m_arena.config().slotCount, 0u);

    CUDA_CHECK(cuMemAlloc(&m_dMipChunk, sizeof(RockChunkParams) * kPagesPerSector));
    m_mipParams.reserve(kPagesPerSector);

    m_slotRevision.assign(m_arena.config().slotCount, 0);
    m_stale.assign(m_arena.config().slotCount, 0);
    if (!m_uploads.initialize()) {
        LOG_ERROR("[DensityPager] provider staging allocation failed");
        return false;
    }

    LOG_INFO("[DensityPager] Ready: {} arena slots ({:.1f} MiB of density) against one "
             "unpartitioned pool. The cache holds no truth -- every slot is derived output and "
             "an eviction is a pure drop.",
             m_arena.config().slotCount,
             m_arena.arenaBytes() / (1024.0 * 1024.0));
    return true;
}

void DensityPager::destroy() {
    m_terrain.destroy();
    m_uploads.destroy();
    m_provider = nullptr;
    m_layers = nullptr;
    m_hasProcedural = {};
    m_slotRevision.clear();
    m_stale.clear();

    if (m_dMipChunk)  { cuMemFree(m_dMipChunk);  m_dMipChunk  = 0; }

    m_decoder.destroy();
    m_arena.reset();
    m_slotOwesAnnounce.clear();
    m_residencyPolicy.destroy();
    m_pages = nullptr;
    m_ownedPages.reset();
    m_ownedStore.clear();

    m_regenerate = nullptr;
    m_composeLive = nullptr;

    m_cuda = nullptr;
    m_svo  = nullptr;
    m_store = nullptr;
}

bool DensityPager::needsComposition(int32_t x, int32_t y, int32_t z) const {
    // After a delete, a stale page can now lie in a hole of the immutable
    // file. A missing window copy cannot overwrite the previous live bytes.
    const auto slot = m_arena.slotOf(macroIndex(x, y, z));
    if (slot != kInvalidSlot && m_stale[slot]) return true;
    if (m_hasProcedural && m_hasProcedural(x, y, z)) return true;
    if (!m_layers || !m_layers->anyCovers(x, y, z)) return false;
    const auto* cube = streamed() ? m_toroidal->cube(0) : nullptr;
    return !cube || !cube->covers(x, y, z)
        || !streaming::windowLayerSource(m_layers->layers(), 0, x / kSectorEdge,
                                         y / kSectorEdge, z / kSectorEdge);
}

bool DensityPager::layersReady(int32_t x, int32_t y, int32_t z) {
    return !m_layers || m_layers->requestLayersFor(x, y, z, macroIndex(x, y, z));
}

ResidencyStatus DensityPager::makeResident(int32_t cx, int32_t cy, int32_t cz,
                                           uint32_t& outPageIndex, CUstream stream,
                                           ResidencyPurpose purpose) {
    outPageIndex = UINT32_MAX;
    if (!m_cuda || !inGrid(cx, cy, cz)) return ResidencyStatus::Invalid;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    PROFILE_CPU("pager: makeResident");

    const VoxelChunkKey unit{0, cx, cy, cz};
    const uint64_t revision = m_provider ? m_provider->revision(unit) : 0;
    const uint64_t terrain = m_provider ? m_provider->terrain().revision(unit) : 0;
    if (revision) return uploadEdit(cx, cy, cz, outPageIndex, stream, purpose, revision, terrain, false);


    // Window copies are eligible only after checking edits and composition requirements.
    if (!terrain && streamed() && !needsComposition(cx, cy, cz)) {
        const ResidencyStatus st =
            makeResidentStreamed(cx, cy, cz, macroIdx, outPageIndex, stream, purpose);
        if (st != ResidencyStatus::Missing) return st;

        // Do not regenerate a missed window page inside baked coverage.
        if (m_bakedCoverage && m_bakedCoverage(cx, cy, cz)) return ResidencyStatus::Missing;
    }

    if (!layersReady(cx, cy, cz)) return ResidencyStatus::Missing;
    return makeResidentComposed(cx, cy, cz, macroIdx, outPageIndex, stream, purpose, terrain);
}

ResidencyStatus DensityPager::uploadEdit(int32_t cx, int32_t cy, int32_t cz,
                                         uint32_t& page, CUstream stream,
                                         ResidencyPurpose purpose, uint64_t revision, uint64_t terrain,
                                         bool batched) {
    static_assert(VoxelDataProvider::pageBytes == SVO_PAGE_VOXELS);
    const uint32_t macro = macroIndex(cx, cy, cz);
    uint32_t slot = m_arena.slotOf(macro);
    if (slot != kInvalidSlot && !m_stale[slot] && m_slotRevision[slot] == revision + terrain) {
        if (purpose == ResidencyPurpose::Requested && m_slotOwesAnnounce[slot]) {
            m_slotOwesAnnounce[slot] = 0;
            m_svo->announceChunkMeshable(cx, cy, cz);
            ++m_stats.deferredAnnouncements;
        }
        page = slot;
        return ResidencyStatus::AlreadyResident;
    }
    if (terrain && !m_terrain.prepare(*m_cuda, m_provider->terrain(), {0, cx, cy, cz}, terrain))
        return ResidencyStatus::Missing;
    if (!stream || !m_uploads.prepare(*m_provider, {0, cx, cy, cz}, revision))
        return ResidencyStatus::Missing;

    uint32_t evicted = UINT32_MAX;
    m_residencyPolicy.setDemandGrants(purpose == ResidencyPurpose::Requested);
    const auto acquired = m_arena.acquire(macro, slot, evicted);
    m_residencyPolicy.setDemandGrants(true);
    if (acquired == AcquireStatus::Full) {
        ++m_stats.arenaFull;
        return ResidencyStatus::ArenaFull;
    }
    syncEvictionStats();
    m_stale[slot] = 1;
    if (!m_uploads.upload(m_svo->getVoxelPool(0) + size_t(slot) * SVO_PAGE_VOXELS, stream))
        return ResidencyStatus::Missing;
    const auto& world = m_svo->getWorldConfig();
    if (terrain && !m_terrain.apply(m_svo->getVoxelPool(0) + size_t(slot) * SVO_PAGE_VOXELS,
                                   cy, world.worldMin.y, world.getVoxelSizeX(), stream))
        return ResidencyStatus::Missing;
    if (m_composeLive && !m_composeLive(cx, cy, cz, slot, stream))
        return ResidencyStatus::Missing;
    regenerateMips(macro, slot, stream);
    tracePage("fillEdit",{0,cx,cy,cz},slot,revision+terrain);
    m_slotRevision[slot] = revision + terrain;
    m_stale[slot] = 0;
    const bool announce = purpose == ResidencyPurpose::Requested;
    m_slotOwesAnnounce[slot] = announce ? 0u : 1u;
    m_svo->setPageIndexForChunk(cx, cy, cz, slot, announce);
    if (!batched) m_svo->flushTableToGPU(stream);
    page = slot;
    return ResidencyStatus::Decoded;
}

DensityPager::BatchedResidency DensityPager::makeResidentBatched(
        int32_t cx, int32_t cy, int32_t cz, uint32_t& outPageIndex,
        DeferredPageCopy& outCopy, ResidencyPurpose purpose, CUstream consumer) {
    outPageIndex = UINT32_MAX;
    outCopy = DeferredPageCopy{};

    if (!m_cuda || !inGrid(cx, cy, cz)) return BatchedResidency::Invalid;

    const VoxelChunkKey unit{0, cx, cy, cz};
    const uint64_t revision = m_provider ? m_provider->revision(unit) : 0;
    const uint64_t terrain = m_provider ? m_provider->terrain().revision(unit) : 0;
    if (revision) {
        switch (uploadEdit(cx, cy, cz, outPageIndex, consumer, purpose, revision, terrain, true)) {
        case ResidencyStatus::AlreadyResident: return BatchedResidency::AlreadyResident;
        case ResidencyStatus::Decoded: return BatchedResidency::Uploaded;
        case ResidencyStatus::ArenaFull: return BatchedResidency::ArenaFull;
        default: return BatchedResidency::Pending;
        }
    }

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    // A current arena copy can outlive its source in the toroidal window.
    if (m_arena.isResident(macroIdx) && !m_stale[m_arena.slotOf(macroIdx)]
        && m_slotRevision[m_arena.slotOf(macroIdx)] == terrain) {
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

    if (terrain || !streamed() || needsComposition(cx, cy, cz)) {
        return layersReady(cx, cy, cz) ? BatchedResidency::NeedsComposer : BatchedResidency::Pending;
    }

    CUdeviceptr source = 0;
    const ToroidalPageCache::WindowResidency found =
        m_toroidal->findChunk(0, cx, cy, cz, source);

    if (found != ToroidalPageCache::WindowResidency::Page) {
        ++m_stats.streamMisses;
        if (found == ToroidalPageCache::WindowResidency::Outside) ++m_stats.streamOutside;

        if (m_bakedCoverage && m_bakedCoverage(cx, cy, cz)) {
            // A covered footprint may have holes. Only a group whose exact data
            // exists is pending. Publishing empty there would suppress all retries.
            if (m_layers) {
                for (const auto& layer : m_layers->layers()) {
                    if (layer && layer->covers(cx, cy, cz) && layer->holds(macroIdx))
                        return BatchedResidency::Pending;
                }
            }
            return BatchedResidency::Missing;
        }
        return layersReady(cx, cy, cz) ? BatchedResidency::NeedsComposer : BatchedResidency::Pending;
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
    m_slotRevision[slot] = 0;
    m_stale[slot] = 0;
    syncEvictionStats();

    // Return absolute addresses for the deferred window-to-arena copy.
    tracePage("fillWindow",unit,slot,0);
    outCopy.src = source;
    outCopy.dst = m_svo->getVoxelPool(0) + (size_t)slot * SVO_PAGE_VOXELS;

    const bool announceNow = purpose == ResidencyPurpose::Requested;
    m_slotOwesAnnounce[slot] = announceNow ? 0u : 1u;
    if (!announceNow) ++m_stats.boundarySampleFaults;

    // Record the host mapping. The caller must order the copy before the table flush.
    m_svo->setPageIndexForChunk(cx, cy, cz, slot, announceNow);

    ++m_stats.streamHits;
    return BatchedResidency::Deferred;
}

ResidencyStatus DensityPager::makeResidentComposed(int32_t cx, int32_t cy, int32_t cz,
                                                   uint32_t macroIdx, uint32_t& outPageIndex,
                                                   CUstream stream,
                                                   ResidencyPurpose purpose, uint64_t terrain) {
    const auto old = m_arena.slotOf(macroIdx);
    if (terrain && (old == kInvalidSlot || m_stale[old] || m_slotRevision[old] != terrain) &&
        (!stream || !m_terrain.prepare(*m_cuda, m_provider->terrain(), {0, cx, cy, cz}, terrain)))
        return ResidencyStatus::Missing;
    uint32_t slot = 0, evictedMacro = UINT32_MAX;

    m_residencyPolicy.setDemandGrants(purpose != ResidencyPurpose::BoundarySample);
    AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro);
    m_residencyPolicy.setDemandGrants(true);

    if (acquired == AcquireStatus::Full) {
        ++m_stats.arenaFull;
        return ResidencyStatus::ArenaFull;
    }

    outPageIndex = slot;

    if (acquired == AcquireStatus::AlreadyResident && !m_stale[slot] && m_slotRevision[slot] == terrain) {
        if (purpose == ResidencyPurpose::Requested && m_slotOwesAnnounce[slot]) {
            m_slotOwesAnnounce[slot] = 0;
            m_svo->announceChunkMeshable(cx, cy, cz);
            ++m_stats.deferredAnnouncements;
        }
        return ResidencyStatus::AlreadyResident;
    }

    (void)evictedMacro;
    m_slotRevision[slot] = 0;
    m_stale[slot] = 0;
    syncEvictionStats();

    CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)outPageIndex * SVO_PAGE_VOXELS;
    CUDA_CHECK(cuMemsetD8Async(page0, 0, SVO_PAGE_VOXELS, stream));

    const auto pending = [&]() {
        m_stale[slot] = 1;
        outPageIndex = UINT32_MAX;
        return ResidencyStatus::Missing;
    };
    bool decoded = false;
    {
        PROFILE_CPU("pager: decodeInto");
        decoded = decodeInto(macroIdx, outPageIndex, stream);
        if (!decoded && m_store && m_store->has(macroIdx)) return pending();
    }

    if (!decoded && m_sectorStore && m_sectorStore->hasPage(0, macroIdx)) {
        PROFILE_CPU("pager: faultInSector");
        decoded = faultInSector(macroIdx, slot, outPageIndex, stream);
        if (!decoded) return pending();
    }

    bool regenerated = false;
    if (!decoded && m_regenerate) {
        PROFILE_CPU("pager: regenerate");
        regenerated = m_regenerate(cx, cy, cz, outPageIndex, stream);
        if (!regenerated) return pending();
    }

    if (terrain) {
        const auto& world = m_svo->getWorldConfig();
        if (!m_terrain.apply(page0, cy, world.worldMin.y, world.getVoxelSizeX(), stream))
            return pending();
        m_slotRevision[slot] = terrain;
        regenerated = true;
    }
    if (m_composeLive && !m_composeLive(cx, cy, cz, outPageIndex, stream))
        return pending();
    if (regenerated || (decoded && m_composeLive)) regenerateMips(macroIdx, outPageIndex, stream);
    tracePage(regenerated ? "fillComposed" : "fillDecoded",{0,cx,cy,cz},slot,terrain);

    const uint32_t* table = m_svo->getHostPageTable();
    const bool gainedDensity = !table || table[macroIdx] != SVO_PAGE_COMPRESSED;

    const bool wantsMesh   = gainedDensity || decoded || terrain;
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
    // Reuse only an unmodified, current arena copy.
    if (m_arena.isResident(macroIdx) && !m_stale[m_arena.slotOf(macroIdx)]
        && m_slotRevision[m_arena.slotOf(macroIdx)] == 0) {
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

    // Look up the source before binding a slot. Count outside-window misses separately.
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
    m_slotRevision[slot] = 0;
    m_stale[slot] = 0;
    syncEvictionStats();

    // The copy overwrites the full page. Release the window read in stream order.
    const CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)slot * SVO_PAGE_VOXELS;
    CUDA_CHECK(traffic::d2d(traffic::Density, 501, page0, source, SVO_PAGE_VOXELS, stream));
    m_toroidal->releaseRead(stream);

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
    if (!m_regenerate) m_composeLive = nullptr;

    if (was != allowsDiscard()) {
        LOG_INFO("[DensityPager] Procedural density may now be {} on eviction.",
                 allowsDiscard() ? "DISCARDED and rebuilt from the scene"
                                 : "kept (no regenerator; every write counts as user data)");
    }
}

bool DensityPager::decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream) {
    // A legacy per-chunk packet can be replaced under the same key. Decode
    // directly to avoid reusing a stale cache hit for an equal-length packet.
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

    // A sector is an I/O unit only. Its siblings have no grant in this plan.
    if (wantedSlot >= kPagesPerSector || !(occupancy & (1ull << wantedSlot))) return false;
    const uint64_t taken = 1ull << wantedSlot;
    (void)slot;

    const std::vector<uint8_t>* held = m_sectorStore->getSector(0, sectorIndex);
    if (!held || held->empty()) return false;

    // Sector chunks are dense in slot order. Use the occupancy from the container's
    // own header to count occupied slots below the requested one for its TOC index.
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

    if (!chunkMask) return false;

    SectorDecodeRequest request;
    request.hostContainer   = held->data();
    request.bytes           = held->size();
    // Keep the host pointer for initial upload and RAW decoding. A cache entry
    // must identify both the store and the sector in the shared ring.
    request.cacheKey        = makeBitstreamCacheKey(kEngineSectorStoreTag,
                                                    makeSectorKey(0, sectorIndex));
    request.chunkMask       = chunkMask;
    request.poolBase        = m_svo->getVoxelPool(0);
    request.pageIndices     = &pageIndex;
    request.count           = 1;
    request.containerChunks = tocIndex;

    if (!m_decoder.decode(request, stream)) {
        return false;
    }

    regenerateMips(macroIdx, pageIndex, stream);
    ++m_stats.sectorFaultIns;
    ++m_stats.sectorPrefetched; // legacy metric counts the requested page too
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

    CUDA_CHECK(traffic::h2d(traffic::Density, 502, m_dMipChunk, m_mipParams.data(),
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
    // Geometry can have pre-granted an LOD0 slot whose upload was still
    // pending. Such grants never reached the arena and must also leave on reset,
    // otherwise they keep their parent chain alive in the following scene.
    if (m_pages) {
        std::vector<PageKey> awaiting;
        m_pages->coordinatorView().collectResident(0, awaiting);
        for (const PageKey key : awaiting) m_pages->releasePage(key);
    }
    notePageVisibility(nullptr, 0);

    std::fill(m_stale.begin(), m_stale.end(), 0);
    std::fill(m_slotRevision.begin(), m_slotRevision.end(), 0);
    std::fill(m_slotOwesAnnounce.begin(), m_slotOwesAnnounce.end(), (uint8_t)0);
}

void DensityPager::notePageVisibility(const uint32_t* packedIds, uint32_t count, bool selected) {
    for (uint32_t& n : m_visibleByLod) n = 0;

    m_visibleWanted.clear();

    m_lastVisiblePacked.clear();
    if (!packedIds) return;
    m_lastVisiblePacked.assign(packedIds, packedIds + count);

    const uint32_t gridCells = m_gridX * m_gridY * m_gridZ;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t packed = packedIds[i];

        if (!core::pageIdIsValid(packed)) continue;

        const uint32_t macroIdx = core::pageIdChunk(packed);
        const uint32_t lod = core::pageIdLod(packed);
        if (lod >= SVO_MAX_LODS) continue;
        ++m_visibleByLod[lod];
        if (!selected) continue;

        if (lod != 0 && m_coarseKeyed) {
            auto* owner = m_pages ? m_pages->owner(lod) : nullptr;
            if (owner) m_pages->noteVisible(owner->keyOfUnit(macroIdx));
            continue;
        }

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

DensityInvalidation DensityPager::invalidateChunk(int32_t cx, int32_t cy, int32_t cz) {
    DensityInvalidation out;
    if (!inGrid(cx, cy, cz)) return out;

    out.inWorld  = true;
    out.macroIdx = macroIndex(cx, cy, cz);

    // Content invalidation never changes the ledger, table, eviction eligibility or
    // authoritative storage. A later camera request refreshes this slot in place.
    const uint32_t slot = m_arena.slotOf(out.macroIdx);
    if (slot != kInvalidSlot) m_stale[slot] = 1;
    return out;
}

void DensityPager::update(CUstream stream) {
    (void)stream;
    if (!m_cuda) return;

    m_arena.tick();

    m_residencyPolicy.beginFrame();
}

}
