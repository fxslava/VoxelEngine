#include "compute/svo/sectorSpace.h"

namespace compute::svo {

    namespace {
        /// Ceil division without the overflow `(a + b - 1) / b` has near
        /// UINT32_MAX. Copied in spirit from coarsePageSpace.cpp rather than
        /// shared, because a header that exists to be device-free should not
        /// grow a dependency to save four lines.
        constexpr uint32_t ceilDiv(uint32_t a, uint32_t b) {
            return b ? ((a / b) + ((a % b) ? 1u : 0u)) : 0u;
        }
    }

    // --- SectorSpace ---

    bool SectorSpace::initialize(uint32_t pageGridX, uint32_t pageGridY, uint32_t pageGridZ) {
        *this = SectorSpace{};

        if (pageGridX == 0 || pageGridY == 0 || pageGridZ == 0) return false;

        m_pageGrid[0] = pageGridX;
        m_pageGrid[1] = pageGridY;
        m_pageGrid[2] = pageGridZ;

        // CEIL, for exactly the reason CoarseGrid's comment gives: a grid axis
        // that is not a multiple of 4 still has to be covered, and flooring loses
        // the pages at the maximum corner entirely -- a strip of world that can be
        // written into L1 and can never be banked, because no sector addresses it.
        // The editor's live grid is 128x20x128, whose Y axis is not a multiple of
        // 4 at LOD0 (20/4 = 5 exactly, but 10/4 and 5/4 at the coarse cascades are
        // not), so this is reached by the shipping configuration and not only by a
        // hypothetical one.
        m_sectorGrid = SectorGrid{ ceilDiv(pageGridX, kSectorEdge),
                                   ceilDiv(pageGridY, kSectorEdge),
                                   ceilDiv(pageGridZ, kSectorEdge) };

        const size_t sectors = m_sectorGrid.cells();
        const size_t pages   = static_cast<size_t>(pageGridX)
                             * static_cast<size_t>(pageGridY)
                             * static_cast<size_t>(pageGridZ);

        // THE KEY SPENDS A TAG BIT AND FOUR CASCADE BITS, leaving 27 for the
        // sector index -- kMaxSectorsPerCascade, which is what this compares against.
        //
        // Refused here rather than wrapped, and that is the whole point of the
        // check: a wrapped index files one sector's bytes under another sector's
        // key, at the SAME cascade, and what comes back out is valid geometry in
        // the wrong cell of the world. Nothing downstream can detect that -- the
        // container parses, the occupancy agrees, validate() passes.
        if (sectors == 0 || sectors > kMaxSectorsPerCascade) return false;
        if (pages == 0 || pages > 0xFFFFFFFFull) return false;

        m_sectorCount = static_cast<uint32_t>(sectors);
        m_pageCount   = static_cast<uint32_t>(pages);
        m_valid = true;
        return true;
    }

    uint32_t SectorSpace::sectorOf(uint32_t pageIndex) const {
        if (!m_valid || pageIndex >= m_pageCount) return kInvalidSector;

        const uint32_t perLayer = m_pageGrid[0] * m_pageGrid[2];
        const uint32_t py = pageIndex / perLayer;
        const uint32_t rem = pageIndex % perLayer;
        const uint32_t pz = rem / m_pageGrid[0];
        const uint32_t px = rem % m_pageGrid[0];

        // y-major then z then x over the SECTOR grid, matching the page table's
        // own ordering. Spelled the same way as coarseGroupOf() deliberately: a
        // second ordering would be correct in isolation and wrong the first time
        // somebody copied a loop from the other one.
        return (py / kSectorEdge) * m_sectorGrid.x * m_sectorGrid.z
             + (pz / kSectorEdge) * m_sectorGrid.x
             + (px / kSectorEdge);
    }

    uint32_t SectorSpace::slotOf(uint32_t pageIndex) const {
        if (!m_valid || pageIndex >= m_pageCount) return kInvalidSectorSlot;

        const uint32_t perLayer = m_pageGrid[0] * m_pageGrid[2];
        const uint32_t py = pageIndex / perLayer;
        const uint32_t rem = pageIndex % perLayer;
        const uint32_t pz = rem / m_pageGrid[0];
        const uint32_t px = rem % m_pageGrid[0];

        return (py % kSectorEdge) * kSectorEdge * kSectorEdge
             + (pz % kSectorEdge) * kSectorEdge
             + (px % kSectorEdge);
    }

    uint32_t SectorSpace::pageAt(uint32_t sectorIndex, uint32_t slot) const {
        if (!m_valid || sectorIndex >= m_sectorCount || slot >= kPagesPerSector) {
            return UINT32_MAX;
        }

        uint32_t sx = 0, sy = 0, sz = 0;
        if (!sectorOrigin(sectorIndex, sx, sy, sz)) return UINT32_MAX;

        const uint32_t px = sx + (slot % kSectorEdge);
        const uint32_t pz = sz + ((slot / kSectorEdge) % kSectorEdge);
        const uint32_t py = sy + (slot / (kSectorEdge * kSectorEdge));

        // The ceil above means an edge sector legitimately names cells past the
        // grid. That is not an error and must not be one -- it is what the extra
        // sector exists for -- so the answer is "no such page" and the caller
        // simply does not put it in the batch.
        if (px >= m_pageGrid[0] || py >= m_pageGrid[1] || pz >= m_pageGrid[2]) {
            return UINT32_MAX;
        }

        return py * m_pageGrid[0] * m_pageGrid[2] + pz * m_pageGrid[0] + px;
    }

    uint64_t SectorSpace::validSlotMask(uint32_t sectorIndex) const {
        if (!m_valid || sectorIndex >= m_sectorCount) return 0;

        uint64_t mask = 0;
        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            if (pageAt(sectorIndex, slot) != UINT32_MAX) mask |= (1ull << slot);
        }
        return mask;
    }

    bool SectorSpace::sectorOrigin(uint32_t sectorIndex, uint32_t& outX, uint32_t& outY,
                                   uint32_t& outZ) const {
        if (!m_valid || sectorIndex >= m_sectorCount) return false;

        const uint32_t perLayer = m_sectorGrid.x * m_sectorGrid.z;
        const uint32_t sy = sectorIndex / perLayer;
        const uint32_t rem = sectorIndex % perLayer;

        outX = (rem % m_sectorGrid.x) * kSectorEdge;
        outZ = (rem / m_sectorGrid.x) * kSectorEdge;
        outY = sy * kSectorEdge;
        return true;
    }

    // --- CascadeSectorSpace ---

    bool CascadeSectorSpace::initialize(uint32_t gridX, uint32_t gridY, uint32_t gridZ) {
        *this = CascadeSectorSpace{};

        // LOD0's pages ARE the macro chunks. LOD1/LOD2's are coarse GROUPS, and
        // coarseGridFor() is the authority on how many of those there are -- asked
        // rather than re-derived, because two spellings of a ceil division over
        // three axes is precisely the drift coarsePageSpace.h was written to stop.
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (lod == 0) {
                if (!m_cascade[0].initialize(gridX, gridY, gridZ)) return false;
                continue;
            }

            const CoarseGrid grid = coarseGridFor(gridX, gridY, gridZ, lod);
            if (!m_cascade[lod].initialize(grid.x, grid.y, grid.z)) return false;
        }

        m_valid = true;
        return true;
    }

    uint32_t CascadeSectorSpace::keyFor(uint32_t lod, uint32_t pageIndex) const {
        const SectorSpace* space = cascade(lod);
        if (!m_valid || !space) return kInvalidSector;

        const uint32_t sector = space->sectorOf(pageIndex);
        if (sector == kInvalidSector) return kInvalidSector;

        return makeSectorKey(lod, sector);
    }

    uint32_t CascadeSectorSpace::slotFor(uint32_t lod, uint32_t pageIndex) const {
        const SectorSpace* space = cascade(lod);
        if (!m_valid || !space) return kInvalidSectorSlot;
        return space->slotOf(pageIndex);
    }

    size_t CascadeSectorSpace::totalSectors() const {
        if (!m_valid) return 0;

        size_t total = 0;
        for (const SectorSpace& space : m_cascade) total += space.sectorCount();
        return total;
    }

} // namespace compute::svo
