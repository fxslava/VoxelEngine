#include "compute/svo/voxelLayerCache.h"

#include "compute/streaming/packetContainer.h"
#include "core/logger.h"

namespace compute::svo {

    bool VoxelLayerCache::initialize(CudaManager* cuda, SectorBitstreamStore* store,
                                     const SectorSpace* space,
                                     const VoxelLayerCacheConfig& config) {
        if (!cuda || !store || !space || !space->isValid()) return false;

        m_cuda   = cuda;
        m_store  = store;
        m_space  = space;
        m_config = config;
        m_stats  = VoxelLayerCacheStats{};

        if (m_config.slotCount == 0) m_config.slotCount = 1;

        if (!m_decoder.initialize(cuda)) {
            LOG_ERROR("[VoxelLayerCache] The decoder would not initialise; this layer's pages "
                      "could never be unpacked and it would composite as air.");
            m_cuda = nullptr;
            return false;
        }

        // ONE allocation for the whole cache. See the header on why these pages
        // are not SvoManager's: a page reachable through the global page table is
        // a page some extraction kernel can find, and these are an intermediate
        // that exactly one kernel may read.
        const size_t bytes = (size_t)m_config.slotCount * SVO_PAGE_VOXELS;
        if (cuMemAlloc(&m_pool, bytes) != CUDA_SUCCESS) {
            LOG_ERROR("[VoxelLayerCache] Could not allocate a {}-slot unpack pool ({:.1f} MiB).",
                      m_config.slotCount, bytes / (1024.0 * 1024.0));
            m_pool = 0;
            m_decoder.destroy();
            m_cuda = nullptr;
            return false;
        }

        m_slotPages.resize(m_config.slotCount);
        for (uint32_t slot = 0; slot < m_config.slotCount; ++slot) m_slotPages[slot] = slot;

        DensityArenaConfig arenaConfig;
        arenaConfig.slotCount = m_config.slotCount;

        // ⚠️ NOTHING HERE EVER ENCODES, AND THE KNOBS SAY SO RATHER THAN BEING
        // LEFT AT DEFAULTS THAT LOOK ACTIVE. A page in this cache is a decoded
        // copy of bytes the layer already owns; there is no write path into it,
        // so no slot can ever be dirty, so the debounce and the encode budget
        // govern nothing. Same reasoning CoarsePager states for its arenas.
        arenaConfig.encodeDebounceTicks = 0;
        arenaConfig.maxEncodesPerTick   = 0;

        // ...and no working-set lock either. The lock exists to stop an arena
        // smaller than the VISIBLE set thrashing, and it is fed by noteVisible()
        // from the PageID readback -- which reports global chunks. Nothing ever
        // reports a layer page visible, so the lock would read every slot as
        // never-seen and be inert. Setting it to zero says that.
        arenaConfig.workingSetLockTicks = 0;

        m_arena.initialize(arenaConfig);

        LOG_INFO("[VoxelLayerCache] Ready: {} slots ({:.1f} MiB), unpacking {} sector(s) of "
                 "{} chunk(s).",
                 m_config.slotCount, bytes / (1024.0 * 1024.0),
                 m_space->sectorCount(), m_space->pageCount());
        return true;
    }

    void VoxelLayerCache::destroy() {
        if (m_pool) {
            CUDA_CHECK(cuMemFree(m_pool));
            m_pool = 0;
        }
        m_decoder.destroy();
        m_arena.reset();
        m_slotPages.clear();
        m_faultSlots.clear();
        m_faultPages.clear();
        m_faultMacros.clear();
        m_faultContainer.clear();
        m_store = nullptr;
        m_space = nullptr;
        m_cuda  = nullptr;
    }

    void VoxelLayerCache::invalidate() {
        // The pages themselves are not freed and not zeroed: a slot's contents
        // are only ever read after an acquire has put the right chunk in it, and
        // forgetting the mapping is what makes every later acquire a fault.
        m_arena.reset();
    }

    CUdeviceptr VoxelLayerCache::acquire(uint32_t macroIdx, CUstream stream) {
        if (!isReady()) return 0;

        // ═══════════════════════════════════════════════════════════════════
        // TWO DIFFERENT "NO"s, AND TELLING THEM APART IS THE WHOLE POINT
        //
        // "the layer's footprint does not reach here"   -- the ordinary answer
        //     for most of the world, since a footprint is a box inside a much
        //     larger grid. Not an error and nothing to retry.
        //
        // "the bytes are not in L2 AT THE MOMENT"       -- which did not exist
        //     as a state until the pool was allowed to drop a layer's sectors.
        //     It is answered by going below L2, and answering it as the first
        //     case would composite the chunk to air.
        //
        // The handler is what separates them. A layer with no `.voxel` installs
        // none, and the two collapse back into one -- which is the pre-
        // persistence behaviour exactly.
        // ═══════════════════════════════════════════════════════════════════
        if (!m_store->hasPage(0, macroIdx)) {
            const uint32_t sector = m_space->sectorOf(macroIdx);
            if (!m_onSectorMiss || sector == kInvalidSector
                || !m_onSectorMiss(0, sector)
                || !m_store->hasPage(0, macroIdx)) {
                ++m_stats.misses;
                return 0;
            }
            ++m_stats.sectorFaults;
        }

        uint32_t slot = kInvalidSlot, evicted = UINT32_MAX;
        const AcquireStatus status = m_arena.acquire(macroIdx, slot, evicted);

        if (status == AcquireStatus::Full) {
            // Every slot is pinned. The compositor holds a pin per layer per
            // chunk and releases it after the launch, so this means more layers
            // overlap one chunk than the cache has slots -- a budget to raise.
            ++m_stats.refusals;
            return 0;
        }

        if (status == AcquireStatus::AlreadyResident) {
            ++m_stats.hits;
            return pageAddress(m_slotPages[slot]);
        }

        if (evicted != UINT32_MAX) ++m_stats.evictions;

        return faultInSector(macroIdx, slot, stream);
    }

    // =======================================================================
    // A MISS UNPACKS THE WHOLE SECTOR, FOR THE REASON THE GLOBAL PAGER DOES
    //
    // The bytes are already in one container and the decoder scatters a batch in
    // one launch, so decoding one chunk out of it costs a host-side extractPage()
    // and the SAME launch -- the 63 siblings are very nearly free. Here the
    // argument is stronger than it is globally: the compositor walks chunks in
    // macro order, so the siblings are exactly what it asks for next.
    //
    // ⚠️ AND NOTHING IS ANNOUNCED, because there is nothing to announce TO. This
    // cache feeds one kernel. The whole §0.10.1 machinery about deferred
    // announcements exists because the global pager's fault-ins are visible to
    // the bake queue; these are not visible to anything.
    // =======================================================================
    CUdeviceptr VoxelLayerCache::faultInSector(uint32_t macroIdx, uint32_t slot, CUstream stream) {
        const uint32_t sectorIndex = m_space->sectorOf(macroIdx);
        if (sectorIndex == kInvalidSector) return 0;

        const uint64_t occupancy = m_store->occupancyOf(0, sectorIndex);
        if (occupancy == 0) return 0;

        const uint32_t wantedSlot = m_space->slotOf(macroIdx);

        m_faultSlots.clear();
        m_faultPages.clear();
        m_faultMacros.clear();

        // ASCENDING SLOT ORDER, which is the container's own chunk order
        // (packetContainer.h), so the page list indexes the container directly.
        uint64_t taken = 0;

        for (uint32_t s = 0; s < kPagesPerSector; ++s) {
            if ((occupancy & (1ull << s)) == 0) continue;

            const uint32_t sibMacro = m_space->pageAt(sectorIndex, s);
            if (sibMacro == UINT32_MAX) continue;

            if (s == wantedSlot) {
                m_faultSlots.push_back(slot);
                m_faultPages.push_back(m_slotPages[slot]);
                m_faultMacros.push_back(sibMacro);
                taken |= (1ull << s);
                continue;
            }

            // Already unpacked, and its bytes are the same bytes -- a layer's
            // store is immutable between voxelize passes, and a re-voxelize
            // calls invalidate(). So this is a pure skip with none of the
            // staleness argument the global pager has to make.
            if (m_arena.isResident(sibMacro)) continue;

            uint32_t sibSlot = kInvalidSlot, sibEvicted = UINT32_MAX;
            const AcquireStatus got = m_arena.acquire(sibMacro, sibSlot, sibEvicted);
            if (got != AcquireStatus::Acquired) continue;   // full or raced; best effort

            if (sibEvicted != UINT32_MAX) ++m_stats.evictions;

            m_faultSlots.push_back(sibSlot);
            m_faultPages.push_back(m_slotPages[sibSlot]);
            m_faultMacros.push_back(sibMacro);
            taken |= (1ull << s);
        }

        if (m_faultPages.empty() || (taken & (1ull << wantedSlot)) == 0) return 0;

        const std::vector<uint8_t>* held = m_store->getSector(0, sectorIndex);
        if (!held) return 0;

        const uint8_t* container = held->data();
        size_t containerBytes = held->size();

        // A sub-container, because the decoder decodes EVERY chunk a container
        // holds into pageIndices[i] -- there is no "skip this one". Built with
        // removeChunk() in a loop rather than buildContainer(), because the views
        // readContainer() hands out point INTO `held`, which is the arena's one
        // scratch vector.
        if (taken != occupancy) {
            m_faultContainer.assign(container, container + containerBytes);
            for (uint32_t s = 0; s < kPagesPerSector; ++s) {
                if ((occupancy & (1ull << s)) == 0) continue;
                if ((taken & (1ull << s)) != 0) continue;

                std::vector<uint8_t> trimmed;
                if (compute::streaming::removeChunk(m_faultContainer.data(), m_faultContainer.size(),
                                                    s, trimmed)
                    != compute::streaming::ContainerStatus::Ok) {
                    return 0;
                }
                m_faultContainer.swap(trimmed);
            }
            container = m_faultContainer.data();
            containerBytes = m_faultContainer.size();
        }

        // ⚠️ ZERO FIRST. A decode writes only the voxels it reconstructs -- air is
        // absence, not a write -- so a slot holding the previous occupant's
        // density keeps it wherever this chunk is empty. That would composite
        // another chunk's geometry into this one, which is the exact failure
        // sectorCodec.h warns about and the caller's to prevent.
        const uint32_t count = static_cast<uint32_t>(m_faultPages.size());
        for (uint32_t i = 0; i < count; ++i) {
            CUDA_CHECK(cuMemsetD8Async(pageAddress(m_faultPages[i]), 0, SVO_PAGE_VOXELS, stream));
        }

        if (!m_decoder.decode(container, containerBytes, m_pool,
                              m_faultPages.data(), count, stream)) {
            return 0;
        }

        ++m_stats.decodes;
        m_stats.pagesUnpacked += count;

        return pageAddress(m_slotPages[slot]);
    }

} // namespace compute::svo
