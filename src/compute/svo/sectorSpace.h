#pragma once
/**
 * @file sectorSpace.h
 * @brief The 4x4x4 unit the codec batches in, at EVERY cascade, and the key that
 *        tells one cascade's sectors from another's.
 *
 * The codec's batch is 64 chunks: one launch of 64 blocks, one scan, one container,
 * one readback. Per-chunk encoding spends 24 bytes of header and 20 of TOC on ~2.7
 * KiB of payload and cannot outrun eviction, so the unit of storage is a SECTOR of
 * 4x4x4 pages -- which makes `maxEncodesPerTick` of 1 mean 64 chunks a tick.
 *
 * NOT `PacketSpace`, which is also 4x4x4. They are the same shape over different
 * grids, and merging them would be a coordinate bug waiting for a coarse cascade:
 *
 *   | | `PacketSpace` | `SectorSpace` (here) |
 *   |---|---|---|
 *   | indexes | LOD0 macro-chunks | one cascade's PAGES |
 *   | knows about | world metres, radii, streaming distance | nothing but a grid |
 *   | exists for | disk and RAM tiers, prefetch by distance | the codec's batch |
 *   | cascades | LOD0 only | one instance per cascade |
 *
 * At LOD0 a page IS a chunk and the two grids coincide, which `SectorSpaceTest` pins
 * against `PacketSpace`. At LOD1 a page is a 2x2x2 GROUP of chunks and at LOD2 a
 * 4x4x4 group, so a LOD2 sector covers 16x16x16 chunks of world. Handing a group
 * index to a space built over the chunk grid gives a valid answer about the wrong
 * cell. Hence one `SectorSpace` per cascade, and `CascadeSectorSpace` is the one
 * place that knows which grid is which.
 *
 * `IBitstreamStore` is keyed by a single uint32, so the cascade is packed into the
 * key's top bits -- see kSectorKeyTag below for the layout and its bounds.
 *
 * A SECTOR KEY AND A PAGE INDEX ARE BOTH uint32 AND ARE NOT INTERCHANGEABLE. They
 * are distinct types below for that reason and not for tidiness.
 *
 * Device-free: integer arithmetic and nothing else, same discipline as
 * `packetSpace`, `coarsePageSpace` and `packetContainer`. The failure this file can
 * cause is geometry standing in a cell nobody authored it in, minutes after the
 * arithmetic that caused it, and a test for that must not need a card.
 */

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoManager.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {

    /// Pages along one edge of a sector.
    static constexpr uint32_t kSectorEdge = 4;

    /// Pages in a full sector. Exactly the width of the codec's occupancy word,
    /// and exactly `VoxelEncoder`'s comfortable batch -- see the header.
    static constexpr uint32_t kPagesPerSector = kSectorEdge * kSectorEdge * kSectorEdge;

    static_assert(kPagesPerSector == 64,
                  "the container occupancy is a uint64_t and the batch is sized by it");

    /// No sector. Distinct from sector 0, which is a perfectly good sector.
    static constexpr uint32_t kInvalidSector = 0xFFFFFFFFu;

    /// No slot. Distinct from slot 0.
    static constexpr uint32_t kInvalidSectorSlot = 0xFFFFFFFFu;

    // --- The key ---
    //
    // THE TOP BIT IS A TAG. Sector keys and MACRO INDICES share one flat uint32 key
    // space because they share one `BitstreamArena` pool: the chunk-keyed tier files
    // a sculpted chunk under its macro index and the sector tier files a container
    // under its sector key, into the same map. Untagged, those spaces overlap at the
    // bottom -- sector 0 of LOD0 and macro index 0 are both key 0, so banking the
    // world's first sector would overwrite the save-format bytes of its first chunk,
    // with every counter reading normal and `validate()` on both sides agreeing.
    //
    // So bit 31 marks a sector key. A macro index never has it set, and the two
    // spaces are disjoint by construction rather than by luck.

    /// Marks a key as naming a SECTOR rather than a chunk. See above.
    static constexpr uint32_t kSectorKeyTag = 1u << 31;

    /// Bits the cascade occupies, immediately below the tag. Four rather than the
    /// minimum three, because the next thing to move this is another cascade and
    /// widening it changes every key in flight.
    ///
    /// This does NOT change the `.voxel` file, whose directory stores
    /// `(lod, sectorIndex)` as separate fields (voxelLayerFile.h) rather than a
    /// packed key. What it changes is the in-memory BitstreamArena key space,
    /// which lives for one session and is rebuilt from the file on the next.
    ///
    /// The cost is 27 bits of sector index instead of 31: 134 million sectors per
    /// cascade, i.e. 8.6 billion chunks -- past what the 28-bit feedback packing
    /// and the page table's own uint32 can address, which is the bound that binds.
    static constexpr uint32_t kSectorKeyLodBits = 4;
    static constexpr uint32_t kSectorKeyLodShift = 31u - kSectorKeyLodBits;

    /// Sectors one cascade may address. See the header on why this is checked.
    static constexpr uint32_t kMaxSectorsPerCascade = 1u << kSectorKeyLodShift;

    static_assert(SVO_MAX_LODS <= (1u << kSectorKeyLodBits),
                  "a seventeenth cascade needs a fifth bit here, and every key in flight "
                  "changes with it -- see the note above on what that does and does not touch");

    /// The store key for one cascade's sector. kInvalidSector when the cascade or
    /// the index is out of range -- and note that kInvalidSector (UINT32_MAX) has
    /// the tag bit set, so a refused key is never mistaken for a chunk's.
    inline constexpr uint32_t makeSectorKey(uint32_t lod, uint32_t sectorIndex) {
        return (lod < SVO_MAX_LODS && sectorIndex < kMaxSectorsPerCascade)
             ? (kSectorKeyTag | (lod << kSectorKeyLodShift) | sectorIndex)
             : kInvalidSector;
    }

    /// True when @p key names a sector rather than a chunk. The one question a
    /// shared pool cannot answer for itself.
    inline constexpr bool isSectorKey(uint32_t key) {
        return (key & kSectorKeyTag) != 0;
    }

    inline constexpr uint32_t sectorKeyLod(uint32_t key) {
        return (key & ~kSectorKeyTag) >> kSectorKeyLodShift;
    }

    inline constexpr uint32_t sectorKeyIndex(uint32_t key) {
        return key & (kMaxSectorsPerCascade - 1u);
    }

    // --- One cascade's sector grid ---

    struct SectorGrid {
        uint32_t x = 0, y = 0, z = 0;

        size_t cells() const {
            return static_cast<size_t>(x) * static_cast<size_t>(y) * static_cast<size_t>(z);
        }
    };

    /**
     * @brief Divides ONE cascade's page grid into 4x4x4 sectors.
     *
     * Construct from the grid that cascade's pages are indexed in -- the chunk
     * grid at LOD0, the coarse GROUP grid at LOD1/LOD2. `CascadeSectorSpace` is
     * what gets that right; constructing one of these directly is for tests.
     *
     * Every method is total: an index outside the grid produces `kInvalidSector`
     * or `kInvalidSectorSlot` rather than an assertion or a wrapped answer.
     */
    class SectorSpace {
    public:
        SectorSpace() = default;

        /// @return false when any axis is zero, in which case the object stays
        ///         !isValid() and every query answers "no such thing".
        bool initialize(uint32_t pageGridX, uint32_t pageGridY, uint32_t pageGridZ);

        bool isValid() const { return m_valid; }

        uint32_t pageGridX() const { return m_pageGrid[0]; }
        uint32_t pageGridY() const { return m_pageGrid[1]; }
        uint32_t pageGridZ() const { return m_pageGrid[2]; }

        SectorGrid sectorGrid() const { return m_sectorGrid; }

        /// Sectors in this cascade. The addressable range of every sector index.
        uint32_t sectorCount() const { return m_sectorCount; }

        /// Pages in this cascade. The addressable range of every page index.
        uint32_t pageCount() const { return m_pageCount; }

        /**
         * @brief Which sector a page index belongs to.
         *
         * @p pageIndex IS AN INDEX INTO THE CASCADE'S PAGE TABLE -- a macro
         * index at LOD0, a coarse group index at LOD1/LOD2. It is not a page
         * POOL index and it is not a chunk coordinate.
         */
        uint32_t sectorOf(uint32_t pageIndex) const;

        /// Which of the sector's 64 slots @p pageIndex occupies. Ordered y-major
        /// then z then x, matching both the page table's own ordering and
        /// `PacketSpace::chunkSlotInPacket`, so slot order and index order agree
        /// and a batch needs no sort.
        uint32_t slotOf(uint32_t pageIndex) const;

        /// Inverse of the pair above. kInvalidSector's counterpart: UINT32_MAX
        /// when the slot names a cell outside this cascade's grid, which is the
        /// normal case for a sector straddling the +X/+Y/+Z edge.
        uint32_t pageAt(uint32_t sectorIndex, uint32_t slot) const;

        /// Which of @p sectorIndex's 64 slots name a page that exists in this
        /// cascade. 64 for an interior sector, fewer at the maximum corner, 0 for
        /// a sector outside the grid. The upper bound on any stored container's
        /// occupancy -- it may hold fewer, never more.
        uint64_t validSlotMask(uint32_t sectorIndex) const;

        /// Minimum-corner page coordinates of a sector, in the cascade's grid.
        /// @return false when the sector is outside the grid.
        bool sectorOrigin(uint32_t sectorIndex, uint32_t& outX, uint32_t& outY,
                          uint32_t& outZ) const;

    private:
        bool     m_valid = false;
        uint32_t m_pageGrid[3] = { 0, 0, 0 };
        SectorGrid m_sectorGrid{};
        uint32_t m_sectorCount = 0;
        uint32_t m_pageCount = 0;
    };

    /**
     * @brief The three cascades' sector spaces, built from one chunk grid.
     *
     * THE ONE PLACE THAT KNOWS WHICH GRID EACH CASCADE IS INDEXED IN, which is
     * the whole reason it exists: LOD0's pages are chunks and LOD1/LOD2's are
     * `coarseGridFor()` groups, and a caller that derived that itself would be
     * the second place to get it wrong -- exactly what `coarsePageSpace.h`'s
     * header says this migration cannot survive.
     */
    class CascadeSectorSpace {
    public:
        CascadeSectorSpace() = default;

        /// @param gridX,gridY,gridZ the world's MACRO-CHUNK grid. The coarse
        ///        cascades' group grids are derived, never passed in.
        bool initialize(uint32_t gridX, uint32_t gridY, uint32_t gridZ);

        bool isValid() const { return m_valid; }

        /// The cascade's space. Null for a cascade outside SVO_MAX_LODS.
        const SectorSpace* cascade(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? &m_cascade[lod] : nullptr;
        }

        /// The store key for the sector holding @p pageIndex at @p lod, or
        /// kInvalidSector.
        uint32_t keyFor(uint32_t lod, uint32_t pageIndex) const;

        /// The slot @p pageIndex occupies in its own sector, or
        /// kInvalidSectorSlot.
        uint32_t slotFor(uint32_t lod, uint32_t pageIndex) const;

        /// Total sectors across all three cascades. For sizing reports.
        size_t totalSectors() const;

    private:
        bool m_valid = false;
        SectorSpace m_cascade[SVO_MAX_LODS];
    };

} // namespace compute::svo
