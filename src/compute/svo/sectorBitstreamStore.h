#pragma once

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorSpace.h"

#include <cstdint>
#include <functional>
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

        // Fired whenever the BYTES under `key` stop being what an earlier reader copied
        // away: a merge over a sector that already existed, a page lifted out of one, a
        // pool eviction, a clear. Nothing in this class needs it -- it exists because the
        // GPU bitstream cache holds exactly such a copy, in VRAM, keyed by this same
        // number, and its only other defence is a byte-length comparison that a re-bake
        // compressing to the same length walks straight through.
        //
        // Same shape as BitstreamArena::setEvictionCallback: the owner wires it up and the
        // store never learns what is on the other end.
        void setBytesChangedCallback(std::function<void(uint32_t)> callback) {
            m_onBytesChanged = std::move(callback);
        }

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

        std::function<void(uint32_t)> m_onBytesChanged;

        BitstreamArena* m_pool = nullptr;
        const CascadeSectorSpace* m_space = nullptr;

        std::unordered_map<uint32_t, SectorEntry> m_sectors;

        mutable std::vector<uint8_t> m_merged;

        mutable SectorStoreStats m_counters;
    };

}
