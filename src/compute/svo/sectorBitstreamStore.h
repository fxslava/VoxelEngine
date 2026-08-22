#pragma once

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorSpace.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    struct SectorStoreStats {
        uint32_t sectors[SVO_MAX_LODS] = {};

        uint32_t pages[SVO_MAX_LODS] = {};

        uint64_t sectorPuts = 0;
        uint64_t chunksStored = 0;
        uint64_t merges = 0;
        uint64_t mergeFailures = 0;

        uint64_t sectorHits = 0;
        uint64_t sectorMisses = 0;
        uint64_t pageExtracts = 0;
        uint64_t pageErases = 0;

        uint64_t rejects = 0;

        uint64_t formatRejects = 0;

        uint64_t poolEvictions = 0;
    };

    class SectorBitstreamStore {
    public:
        bool initialize(BitstreamArena* pool, const CascadeSectorSpace* space);
        void shutdown();

        bool isReady() const { return m_pool != nullptr && m_space != nullptr; }

        SectorStoreStats stats() const { return m_counters; }

        void setStorageMode(VoxelStorageMode mode) {
            m_storage = mode;
            m_storageDeclared = (mode != VoxelStorageMode::Inherit);
        }

        VoxelStorageMode storageMode() const { return m_storage; }

        bool storesRaw() const { return m_storage == VoxelStorageMode::Raw; }

        bool putSector(uint32_t lod, uint32_t sectorIndex,
                       const uint8_t* container, size_t bytes,
                       BitstreamClass cls);

        const std::vector<uint8_t>* getSector(uint32_t lod, uint32_t sectorIndex) const;

        uint64_t occupancyOf(uint32_t lod, uint32_t sectorIndex) const;

        bool hasPage(uint32_t lod, uint32_t pageIndex) const;

        bool cascadeHasAny(uint32_t lod) const {
            return lod < SVO_MAX_LODS && m_counters.sectors[lod] > 0;
        }

        bool hasSector(uint32_t lod, uint32_t sectorIndex) const;

        void collectSectors(std::vector<uint32_t>& outKeys) const;

        bool extractPage(uint32_t lod, uint32_t pageIndex, std::vector<uint8_t>& out) const;

        bool erasePage(uint32_t lod, uint32_t pageIndex);

        void notePoolEvicted(uint32_t key);

        void reclassify(BitstreamClass cls);

        void clear();

        bool validate() const;

    private:
        struct SectorEntry {
            uint64_t occupancy = 0;
            BitstreamClass cls = BitstreamClass::Voxelized;
        };

        bool adoptOrCheckStorage(uint32_t lod, uint32_t sectorIndex,
                                 const uint8_t* container, size_t bytes);

        VoxelStorageMode m_storage = VoxelStorageMode::Inherit;

        bool m_storageDeclared = false;

        BitstreamArena* m_pool = nullptr;
        const CascadeSectorSpace* m_space = nullptr;

        std::unordered_map<uint32_t, SectorEntry> m_sectors;

        mutable std::vector<uint8_t> m_merged;

        mutable SectorStoreStats m_counters;
    };

}
