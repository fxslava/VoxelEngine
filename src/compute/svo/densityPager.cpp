#include "compute/svo/densityPager.h"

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

    const uint32_t lod0Quota = config.slotCount;

    if (!m_pages) {
        memory::UnifiedPagePool* pool = svo->unifiedPool();
        if (pool && pool->isReady()) {
            CascadeBudgetConfig budget;
            budget.maxLod                 = SVO_MAX_LODS;
            budget.ruthlessEviction       = true;
            budget.maxPagesPerCascade[0]  = lod0Quota;
            budget.opportunisticReserve   = pool->pageCount() / 8u;

            m_ownedPages = std::make_unique<GlobalPageManager>();
            if (m_ownedPages->initialize(svo, pool, budget)) {
                m_pages = m_ownedPages.get();
                LOG_INFO("[DensityPager] No global page manager was injected; this pager owns a "
                         "private one over the same pool. Only cascade 0 is registered, so "
                         "nothing else can borrow from it.");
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
    m_encoding.reserve(kPagesPerSector);

    LOG_INFO("[DensityPager] Ready: ceiling {} pages over {} arena slots ({:.1f} MiB of "
             "density), debounce {} ticks, {} sector encode(s)/tick of up to {} chunks.",
             lod0Quota, m_arena.config().slotCount,
             m_arena.arenaBytes() / (1024.0 * 1024.0),
             m_arena.config().encodeDebounceTicks,
             m_arena.config().maxEncodesPerTick,
             kPagesPerSector);
    return true;
}

void DensityPager::destroy() {
    if (m_cuda && m_cuda->isAvailable()) {
        while (encodeInFlight()) {
            const SectorEncoder::Poll state = m_encoder.drain();
            if (state == SectorEncoder::Poll::Completed) {
                storeEncoded(m_encoder.container(), m_encoder.containerBytes());
                m_encoder.finish();
                finishEncode(true);
            } else {
                m_encoder.finish();
                finishEncode(false);
            }
        }
        CUDA_CHECK(cuCtxSynchronize());
    }

    m_encoding.clear();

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
    outPageIndex = UINT32_MAX;
    if (!m_cuda || !inGrid(cx, cy, cz)) return ResidencyStatus::Invalid;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    uint32_t slot = 0, evictedMacro = UINT32_MAX;
    bool evictedWasDiscarded = false;

    const bool ignoreLock = (mode == ResidencyMode::Forced);

    AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro,
                                             &evictedWasDiscarded, ignoreLock);

    if (acquired == AcquireStatus::Full && mode == ResidencyMode::Forced) {
        flushDirtyForSpace(stream);
        acquired = m_arena.acquire(macroIdx, slot, evictedMacro, &evictedWasDiscarded, ignoreLock);
        if (acquired != AcquireStatus::Full) ++m_stats.forcedEvictions;
    }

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
    (void)evictedWasDiscarded;
    syncEvictionStats();

    CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)outPageIndex * SVO_PAGE_VOXELS;
    CUDA_CHECK(cuMemsetD8Async(page0, 0, SVO_PAGE_VOXELS, stream));

    bool decoded = decodeInto(macroIdx, outPageIndex, stream);

    if (!decoded && m_sectorStore && m_sectorStore->hasPage(0, macroIdx)) {
        decoded = faultInSector(macroIdx, slot, outPageIndex, stream);
    }

    bool regenerated = false;
    if (!decoded && m_regenerate) {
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

    m_svo->flushTableToGPU(stream);

    if (decoded)     { ++m_stats.decodes;       return ResidencyStatus::Decoded; }
    if (regenerated) { ++m_stats.regenerations; return ResidencyStatus::Regenerated; }
    ++m_stats.clears;
    return ResidencyStatus::Cleared;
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

    AllocationTransaction faultScope(m_pages->coordinator());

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

        uint32_t sibSlot = 0, evicted = UINT32_MAX;
        bool evictedDiscarded = false;
        const AcquireStatus got = m_arena.acquire(sibMacro, sibSlot, evicted,
                                                  &evictedDiscarded,
                                                   false,
                                                  AcquireMode::ReplaceInvisible);
        if (got == AcquireStatus::Full) { refused = true; continue; }
        if (got == AcquireStatus::AlreadyResident) continue;

        (void)evicted;
        (void)evictedDiscarded;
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
    if (!held) return false;

    const uint8_t* container = held->data();
    size_t containerBytes = held->size();

    if (taken != occupancy) {
        m_faultContainer.assign(container, container + containerBytes);
        for (uint32_t s = 0; s < kPagesPerSector; ++s) {
            if ((occupancy & (1ull << s)) == 0) continue;
            if ((taken & (1ull << s)) != 0) continue;

            std::vector<uint8_t> trimmed;
            if (compute::streaming::removeChunk(m_faultContainer.data(), m_faultContainer.size(),
                                                s, trimmed)
                != compute::streaming::ContainerStatus::Ok) {
                return false;
            }
            m_faultContainer.swap(trimmed);
        }
        container = m_faultContainer.data();
        containerBytes = m_faultContainer.size();
        ++m_stats.sectorPartials;
    }

    const uint32_t count = static_cast<uint32_t>(m_faultPages.size());
    if (!m_decoder.decode(container, containerBytes, m_svo->getVoxelPool(0),
                          m_faultPages.data(), count, stream)) {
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
    if (encodeInFlight()) { m_encoder.finish(); finishEncode(false); }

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

void DensityPager::markWritten(int32_t cx, int32_t cy, int32_t cz, WriteSource source) {
    if (!inGrid(cx, cy, cz)) return;

    if (source == WriteSource::Procedural && !allowsDiscard()) {
        source = WriteSource::UserEdit;
    }

    m_arena.markWritten(macroIndex(cx, cy, cz), source);
}

bool DensityPager::beginEncodeAsync(const std::vector<uint32_t>& batch, uint32_t sectorKey,
                                    WriteSource cls, CUstream stream) {
    if (encodeInFlight() || batch.empty()) return false;
    if (sectorKey == kInvalidSector) return false;

    SectorEncodeRequest request;
    request.poolBase    = m_svo->getVoxelPool(0);
    request.lod         = sectorKeyLod(sectorKey);
    request.sectorIndex = sectorKeyIndex(sectorKey);
    request.cls = (cls == WriteSource::UserEdit) ? BitstreamClass::Durable
                                                 : BitstreamClass::Voxelized;

    m_encoding.clear();

    for (const uint32_t macroIdx : batch) {
        const uint32_t slot = m_arena.slotOf(macroIdx);
        if (slot == kInvalidSlot) continue;

        const uint32_t bit = slotOfChunk(macroIdx);
        if (bit >= kPagesPerSector) continue;

        uint64_t generation = 0;
        if (!m_arena.beginEncode(macroIdx, generation)) continue;

        request.pageIndices.push_back(slot);
        request.occupancy |= (1ull << bit);
        m_encoding.push_back(EncodedChunk{ macroIdx, generation });
    }

    if (m_encoding.empty()) return false;

    m_encodingSectorKey = sectorKey;
    m_encodingClass = request.cls;

    if (!m_encoder.begin(request, stream)) {
        finishEncode(false);
        return false;
    }

    ++m_stats.sectorEncodes;
    m_stats.sectorChunks += m_encoding.size();
    return true;
}

void DensityPager::pollEncode() {
    if (!encodeInFlight()) return;

    const SectorEncoder::Poll state = m_encoder.poll();
    if (state == SectorEncoder::Poll::Running) return;

    if (state == SectorEncoder::Poll::Completed) {
        storeEncoded(m_encoder.container(), m_encoder.containerBytes());
        m_encoder.finish();
        finishEncode(true);
        return;
    }

    m_encoder.finish();
    finishEncode(false);
}

void DensityPager::storeEncoded(const uint8_t* bytes, uint32_t byteCount) {
    if (!bytes || byteCount == 0) return;

    if (m_encodingClass == BitstreamClass::Voxelized) {
        if (!m_sectorStore) {
            LOG_ERROR("[DensityPager] A voxelized sector was encoded with no sector store "
                      "attached; {} bytes of density nothing can rebuild are being dropped.",
                      byteCount);
            return;
        }
        m_sectorStore->putSector(sectorKeyLod(m_encodingSectorKey),
                                 sectorKeyIndex(m_encodingSectorKey),
                                 bytes, byteCount, BitstreamClass::Voxelized);
        return;
    }

    for (const EncodedChunk& chunk : m_encoding) {
        const uint32_t slot = slotOfChunk(chunk.macroIdx);
        std::vector<uint8_t> single;
        if (compute::streaming::extractChunk(bytes, byteCount, slot, single)
            != compute::streaming::ContainerStatus::Ok) {
            LOG_ERROR("[DensityPager] Could not lift chunk {} (slot {}) out of its sector "
                      "container; that chunk's edit is not being stored.", chunk.macroIdx, slot);
            continue;
        }

        std::vector<uint8_t> retagged;
        if (compute::streaming::retagSingleChunk(single.data(), single.size(), 0, retagged)
            == compute::streaming::ContainerStatus::Ok) {
            single.swap(retagged);
        }

        m_store->put(chunk.macroIdx, single.data(), single.size(), BitstreamClass::Durable);

        if (m_sectorStore) m_sectorStore->erasePage(0, chunk.macroIdx);
    }
}

void DensityPager::finishEncode(bool ok) {
    if (m_encoding.empty()) return;

    for (const EncodedChunk& chunk : m_encoding) {
        m_arena.endEncode(chunk.macroIdx, chunk.generation, ok);
    }

    if (ok) m_stats.encodes += m_encoding.size();
    else    m_stats.encodeFailures += m_encoding.size();

    m_stats.storedBytes = m_store->totalBytes();

    m_encoding.clear();
    m_encodingSectorKey = kInvalidSector;
}

void DensityPager::update(CUstream stream, bool underPressure) {
    if (!m_cuda) return;

    pollEncode();

    m_arena.tick();

    m_residencyPolicy.beginFrame();

    if (encodeInFlight()) return;

    uint32_t sectorKey = kInvalidSector;
    WriteSource cls = WriteSource::Voxelized;
    m_arena.collectSectorEncodeCandidates(
        underPressure,
        [this](uint32_t macroIdx) { return sectorKeyOfChunk(macroIdx); },
        sectorKey, cls, m_encodeCandidates);

    if (!m_encodeCandidates.empty()) {
        beginEncodeAsync(m_encodeCandidates, sectorKey, cls, stream);
    }
}

bool DensityPager::encodeSectorNow(const SectorEncodeRequest& request, CUstream stream,
                                   SectorBitstreamStore* destination) {
    SectorBitstreamStore* store = destination ? destination : m_sectorStore;
    if (!m_cuda || !store) return false;

    while (encodeInFlight()) {
        const SectorEncoder::Poll state = m_encoder.drain();
        if (state == SectorEncoder::Poll::Completed) {
            storeEncoded(m_encoder.container(), m_encoder.containerBytes());
            m_encoder.finish();
            finishEncode(true);
        } else {
            m_encoder.finish();
            finishEncode(false);
        }
    }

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

void DensityPager::flushDirtyForSpace(CUstream stream) {
    if (!m_cuda) return;

    drainEncode(stream);
    if (m_residencyPolicy.hasSpaceForOneMore()) return;

    for (uint32_t attempt = 0; attempt < kPagesPerSector; ++attempt) {
        uint32_t sectorKey = kInvalidSector;
        WriteSource cls = WriteSource::Voxelized;
        m_arena.collectSectorEncodeCandidates(
             true,
            [this](uint32_t macroIdx) { return sectorKeyOfChunk(macroIdx); },
            sectorKey, cls, m_encodeCandidates);

        if (m_encodeCandidates.empty()) return;
        if (!beginEncodeAsync(m_encodeCandidates, sectorKey, cls, stream)) return;

        drainEncode(stream);

        if (m_residencyPolicy.hasSpaceForOneMore()) return;
    }
}

void DensityPager::drainEncode(CUstream stream) {
    (void)stream;
    while (encodeInFlight()) {
        const SectorEncoder::Poll state = m_encoder.drain();
        if (state == SectorEncoder::Poll::Completed) {
            storeEncoded(m_encoder.container(), m_encoder.containerBytes());
            m_encoder.finish();
            finishEncode(true);
        } else {
            m_encoder.finish();
            finishEncode(false);
        }
    }
}

void DensityPager::flushAllDirty(CUstream stream) {
    if (!m_cuda) return;

    drainEncode(stream);

    uint32_t failed = 0, skippedPinned = 0;

    for (uint32_t pass = 0; pass <= m_arena.config().slotCount; ++pass) {
        uint32_t sectorKey = kInvalidSector;
        WriteSource cls = WriteSource::Voxelized;
        m_arena.collectSectorEncodeCandidates(
             true,
            [this](uint32_t macroIdx) { return sectorKeyOfChunk(macroIdx); },
            sectorKey, cls, m_encodeCandidates);

        if (m_encodeCandidates.empty()) break;

        if (!beginEncodeAsync(m_encodeCandidates, sectorKey, cls, stream)) {
            failed += static_cast<uint32_t>(m_encodeCandidates.size());
            break;
        }

        drainEncode(stream);

        for (const uint32_t macroIdx : m_encodeCandidates) {
            if (m_arena.isDirty(macroIdx)) { ++failed; }
        }
        if (failed) break;
    }

    std::vector<uint32_t> resident;
    m_arena.collectResident(resident);
    for (const uint32_t macroIdx : resident) {
        if (m_arena.isDirty(macroIdx) && m_arena.isIrreproducible(macroIdx)
            && m_arena.pinCount(macroIdx) > 0) {
            ++skippedPinned;
        }
    }

    if (failed || skippedPinned) {
        LOG_ERROR("[DensityPager] flushAllDirty left density unsaved: {} chunk(s) failed to "
                  "encode, {} still pinned. With the bitstream as the save format that is "
                  "lost work, not a stale cache.", failed, skippedPinned);
    }
}

}
