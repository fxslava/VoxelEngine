#include "compute/svo/sectorSpace.h"

namespace compute::svo {
    namespace {
        constexpr uint32_t ceilDiv(uint32_t a, uint32_t b) {
            return b ? ((a / b) + ((a % b) ? 1u : 0u)) : 0u;
        }
    }

    bool SectorSpace::initialize(uint32_t pageGridX, uint32_t pageGridY, uint32_t pageGridZ) {
        *this = SectorSpace{};

        if (pageGridX == 0 || pageGridY == 0 || pageGridZ == 0) return false;

        m_pageGrid[0] = pageGridX;
        m_pageGrid[1] = pageGridY;
        m_pageGrid[2] = pageGridZ;

        m_sectorGrid = SectorGrid{ ceilDiv(pageGridX, kSectorEdge),
                                   ceilDiv(pageGridY, kSectorEdge),
                                   ceilDiv(pageGridZ, kSectorEdge) };

        const size_t sectors = m_sectorGrid.cells();
        const size_t pages   = static_cast<size_t>(pageGridX)
                             * static_cast<size_t>(pageGridY)
                             * static_cast<size_t>(pageGridZ);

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

    bool CascadeSectorSpace::initialize(uint32_t gridX, uint32_t gridY, uint32_t gridZ) {
        *this = CascadeSectorSpace{};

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

}
