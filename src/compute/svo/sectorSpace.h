#pragma once
/**
 * @file sectorSpace.h
 * @brief The 4x4x4 unit the codec batches in, at EVERY cascade, and the key that
 *        tells one cascade's sectors from another's.
 *
 * ══ WHY THE UNIT HAD TO STOP BEING THE CHUNK ═════════════════════════════════
 *
 * §0.12.10 measured the L1 -> L2 banking path and it came back **7 decodes out of
 * 7,669 recoveries**. The premise was never refuted; it was never REACHED.
 * Eviction runs at thousands of chunks a second during a bake storm and banking
 * ran at ONE ENCODE PER TICK, because `VoxelEncoder` has one bitstream buffer and
 * one scratch set (design.md R4) -- so `DensityArenaConfig::maxEncodesPerTick` was
 * 1 and each encode carried exactly one chunk. Two orders of magnitude too slow,
 * and no amount of tuning closes that: the fix is to make one encode carry more.
 *
 * `packetSpace.h` opens by saying per-chunk encoding is "roughly the worst thing
 * you can do with" this codec -- 24 bytes of header and 20 of TOC for ~2.7 KiB of
 * payload, one launch of one block, one device-to-host copy. The batch the encoder
 * was built for is 64 chunks: one launch of 64 blocks, one scan, one container,
 * one readback. So the unit becomes a SECTOR of 4x4x4 pages, and `maxEncodesPerTick`
 * of 1 now means 64 chunks a tick rather than one.
 *
 * ══ WHY THIS IS NOT `PacketSpace`, WHICH IS ALSO 4x4x4 ═══════════════════════
 *
 * They are the same shape over different grids, and merging them would be a
 * coordinate bug waiting for a coarse cascade to arrive:
 *
 *   | | `PacketSpace` | `SectorSpace` (here) |
 *   |---|---|---|
 *   | indexes | LOD0 macro-chunks | one cascade's PAGES |
 *   | knows about | world metres, radii, streaming distance | nothing but a grid |
 *   | exists for | disk and RAM tiers, prefetch by distance | the codec's batch |
 *   | cascades | LOD0 only | one instance per cascade |
 *
 * At LOD0 a page IS a chunk and the two grids coincide exactly -- and that is
 * asserted rather than assumed (`SectorSpaceTest` pins it against `PacketSpace`).
 * At LOD1 a page is a 2x2x2 GROUP of chunks and at LOD2 a 4x4x4 group
 * (coarsePageSpace.h), so a LOD2 sector covers 4x4x4 groups = 16x16x16 chunks of
 * world. Handing a group index to a space built over the chunk grid produces a
 * valid answer about the wrong cell of the world, which is the failure
 * `packetDecodePlan.h` calls the silent one.
 *
 * Hence: one `SectorSpace` per cascade, each built from THAT cascade's page grid,
 * and `CascadeSectorSpace` is the one place that knows which grid is which.
 *
 * ══ THE KEY, AND THE BIT IT SPENDS ═══════════════════════════════════════════
 *
 * `IBitstreamStore` is keyed by a single uint32 and there are now three cascades'
 * worth of sectors to tell apart. Rather than widen the seam -- which would touch
 * every store, including the two that are the save format -- the cascade is packed
 * into the top two bits of the key. That costs a hard bound of 2^30 sectors per
 * cascade, which is 68 billion LOD0 chunks; the shipping grid has 327,680. The
 * bound is checked rather than assumed, because a key that silently wraps files
 * one cascade's bytes under another cascade's index.
 *
 * ⚠️ A SECTOR KEY AND A PAGE INDEX ARE BOTH uint32 AND ARE NOT INTERCHANGEABLE.
 * They are distinct types below for that reason and not for tidiness.
 *
 * ══ DEVICE-FREE, ON PURPOSE ══════════════════════════════════════════════════
 *
 * Integer arithmetic and nothing else, same discipline as `packetSpace`,
 * `coarsePageSpace` and `packetContainer`. The failure this file can cause is
 * geometry standing in a cell nobody authored it in, minutes after the arithmetic
 * that caused it, and a test for that must not need a card.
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

    // ── The key ───────────────────────────────────────────────────────────────
    //
    // ══ ⚠️ THE TOP BIT IS A TAG, AND IT IS NOT SPARE PARANOIA ═════════════════
    //
    // Sector keys and MACRO INDICES share one flat uint32 key space, because they
    // share one `BitstreamArena` pool: the chunk-keyed tier files a sculpted chunk
    // under its macro index and the sector tier files a container under its sector
    // key, into the same map.
    //
    // Without a tag those spaces OVERLAP AT THE BOTTOM. Sector 0 of LOD0 would be
    // key 0, and so is macro index 0 -- so banking the world's first sector would
    // overwrite the save-format bytes of the world's first chunk, and vice versa,
    // with every counter reading normal and `validate()` on both sides agreeing.
    // Found by a test asserting the two were distinct; it is exactly the "same
    // uint32, two meanings" failure this file's header warns about, reached from
    // inside the file that warns about it.
    //
    // So bit 31 marks a sector key. A macro index never has it set -- 2^31 chunks
    // is 68 billion cubic metres of world and the page table itself is uint32 --
    // and the two spaces are disjoint by construction rather than by luck.

    /// Marks a key as naming a SECTOR rather than a chunk. See above.
    static constexpr uint32_t kSectorKeyTag = 1u << 31;

    /// Bits the cascade occupies, immediately below the tag.
    ///
    /// ══ FOUR, AS OF THE DEEP CASCADES ══════════════════════════════════════
    ///
    /// Two bits carried three cascades and the note here said a fourth would
    /// need a third bit. Eleven need four, and four is what is spent -- one more
    /// than the minimum -- because the next thing to move this is another
    /// cascade and widening it again is a change to every key in flight.
    ///
    /// ⚠️ WHAT THIS DOES *NOT* CHANGE IS THE `.voxel` FILE. Its directory stores
    /// `(lod, sectorIndex)` as separate fields (voxelLayerFile.h), never a
    /// packed key, so a sidecar written before this change reads back
    /// identically. What DOES change is the in-memory BitstreamArena key space,
    /// which lives for one session and is rebuilt from the file on the next.
    ///
    /// The cost is 29 bits of sector index instead of 31, i.e. 536 million
    /// sectors per cascade against 2.1 billion. A sector is 4x4x4 chunks, so
    /// that is 34 billion chunks -- past what the 28-bit feedback packing and
    /// the page table's own uint32 can address, which is the bound that
    /// actually binds.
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

    // ── One cascade's sector grid ─────────────────────────────────────────────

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
         * ⚠️ @p pageIndex IS AN INDEX INTO THE CASCADE'S PAGE TABLE -- a macro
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
