#pragma once

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoWorldConfig.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {
    static constexpr uint32_t kSectorEdge = 4;

    // The clipmap window snaps its origin and its dimension to this same number, and it
    // has to spell it separately because this header includes coarsePageSpace.h. Tied
    // here so the two cannot drift: an origin aligned to anything but a whole sector
    // scatters a decode across the wrap.
    static_assert(kSectorEdge == static_cast<uint32_t>(kClipSectorAlign),
                  "the window's alignment IS the sector edge");

    static constexpr uint32_t kPagesPerSector = kSectorEdge * kSectorEdge * kSectorEdge;

    static_assert(kPagesPerSector == 64,
                  "the container occupancy is a uint64_t and the batch is sized by it");

    static constexpr uint32_t kInvalidSector = 0xFFFFFFFFu;

    static constexpr uint32_t kInvalidSectorSlot = 0xFFFFFFFFu;

    static constexpr uint32_t kSectorKeyTag = 1u << 31;

    static constexpr uint32_t kSectorKeyLodBits = 4;
    static constexpr uint32_t kSectorKeyLodShift = 31u - kSectorKeyLodBits;

    static constexpr uint32_t kMaxSectorsPerCascade = 1u << kSectorKeyLodShift;

    static_assert(SVO_MAX_LODS <= (1u << kSectorKeyLodBits),
                  "a seventeenth cascade needs a fifth bit here, and every key in flight "
                  "changes with it -- see the note above on what that does and does not touch");

    inline constexpr uint32_t makeSectorKey(uint32_t lod, uint32_t sectorIndex) {
        return (lod < SVO_MAX_LODS && sectorIndex < kMaxSectorsPerCascade)
             ? (kSectorKeyTag | (lod << kSectorKeyLodShift) | sectorIndex)
             : kInvalidSector;
    }

    inline constexpr bool isSectorKey(uint32_t key) {
        return (key & kSectorKeyTag) != 0;
    }

    inline constexpr uint32_t sectorKeyLod(uint32_t key) {
        return (key & ~kSectorKeyTag) >> kSectorKeyLodShift;
    }

    inline constexpr uint32_t sectorKeyIndex(uint32_t key) {
        return key & (kMaxSectorsPerCascade - 1u);
    }

    struct SectorGrid {
        uint32_t x = 0, y = 0, z = 0;

        size_t cells() const {
            return static_cast<size_t>(x) * static_cast<size_t>(y) * static_cast<size_t>(z);
        }
    };

    class SectorSpace {
    public:
        SectorSpace() = default;

        bool initialize(uint32_t pageGridX, uint32_t pageGridY, uint32_t pageGridZ);

        bool isValid() const { return m_valid; }

        uint32_t pageGridX() const { return m_pageGrid[0]; }
        uint32_t pageGridY() const { return m_pageGrid[1]; }
        uint32_t pageGridZ() const { return m_pageGrid[2]; }

        SectorGrid sectorGrid() const { return m_sectorGrid; }

        uint32_t sectorCount() const { return m_sectorCount; }

        uint32_t pageCount() const { return m_pageCount; }

        uint32_t sectorOf(uint32_t pageIndex) const;

        uint32_t slotOf(uint32_t pageIndex) const;

        uint32_t pageAt(uint32_t sectorIndex, uint32_t slot) const;

        uint64_t validSlotMask(uint32_t sectorIndex) const;

        bool sectorOrigin(uint32_t sectorIndex, uint32_t& outX, uint32_t& outY,
                          uint32_t& outZ) const;

    private:
        bool     m_valid = false;
        uint32_t m_pageGrid[3] = { 0, 0, 0 };
        SectorGrid m_sectorGrid{};
        uint32_t m_sectorCount = 0;
        uint32_t m_pageCount = 0;
    };

    class CascadeSectorSpace {
    public:
        CascadeSectorSpace() = default;

        bool initialize(uint32_t gridX, uint32_t gridY, uint32_t gridZ);

        bool isValid() const { return m_valid; }

        const SectorSpace* cascade(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? &m_cascade[lod] : nullptr;
        }

        uint32_t keyFor(uint32_t lod, uint32_t pageIndex) const;

        uint32_t slotFor(uint32_t lod, uint32_t pageIndex) const;

        size_t totalSectors() const;

    private:
        bool m_valid = false;
        SectorSpace m_cascade[SVO_MAX_LODS];
    };

}
