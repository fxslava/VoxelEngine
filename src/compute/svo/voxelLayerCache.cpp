#include "compute/svo/voxelLayerCache.h"
#include "core/profiler.h"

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

        m_slotPolicy.attach(&m_arena, m_config.slotCount);
        m_arena.setResidencyPolicy(&m_slotPolicy);
        m_arena.initialize(arenaConfig);

        LOG_INFO("[VoxelLayerCache] Ready: {} slots ({:.1f} MiB), unpacking {} sector(s) of "
                 "{} chunk(s).",
                 m_config.slotCount, bytes / (1024.0 * 1024.0),
                 m_space->sectorCount(), m_space->pageCount());
        return true;
    }

    uint32_t VoxelLayerCache::RoundRobinSlots::chooseSlot(uint32_t) {
        if (!m_arena || m_slots == 0) return kInvalidSlot;

        for (uint32_t step = 0; step < m_slots; ++step) {
            const uint32_t slot = (m_cursor + step) % m_slots;
            if (m_occupied[slot]) continue;

            m_cursor = (slot + 1u) % m_slots;
            return slot;
        }

        for (uint32_t step = 0; step < m_slots; ++step) {
            const uint32_t slot = (m_cursor + step) % m_slots;
            if (!m_arena->mayEvictSlot(slot)) continue;

            m_cursor = (slot + 1u) % m_slots;
            return slot;
        }

        return kInvalidSlot;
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
        m_arena.reset();
    }

    CUdeviceptr VoxelLayerCache::acquire(uint32_t macroIdx, CUstream stream) {
        if (!isReady()) return 0;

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

    CUdeviceptr VoxelLayerCache::faultInSector(uint32_t macroIdx, uint32_t slot, CUstream stream) {
        const uint32_t sectorIndex = m_space->sectorOf(macroIdx);
        if (sectorIndex == kInvalidSector) return 0;

        const uint64_t occupancy = m_store->occupancyOf(0, sectorIndex);
        if (occupancy == 0) return 0;

        const uint32_t wantedSlot = m_space->slotOf(macroIdx);

        m_faultSlots.clear();
        m_faultPages.clear();
        m_faultMacros.clear();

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

            if (m_arena.isResident(sibMacro)) continue;

            uint32_t sibSlot = kInvalidSlot, sibEvicted = UINT32_MAX;
            const AcquireStatus got = m_arena.acquire(sibMacro, sibSlot, sibEvicted);
            if (got != AcquireStatus::Acquired) continue;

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

        if (taken != occupancy) {
            PROFILE_CPU("decode: trim container");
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

        const uint32_t count = static_cast<uint32_t>(m_faultPages.size());

        // The destinations are NOT cleared here. SectorDecoder::decode() opens with
        // clearDestinations() over the same pages, on both its compressed and its raw path,
        // so doing it here as well issued 64 redundant memsets per fault.

        {
            PROFILE_CPU("decode: dispatch");
            PROFILE_GPU_CUDA(m_gpuProfiler, "Sector decode", stream);

            if (!m_decoder.decode(container, containerBytes, m_pool,
                                  m_faultPages.data(), count, stream)) {
                return 0;
            }
        }

        ++m_stats.decodes;
        m_stats.pagesUnpacked += count;

        return pageAddress(m_slotPages[slot]);
    }

}
