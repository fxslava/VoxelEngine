#pragma once

#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/sectorBitstreamStore.h"

#include <cstdint>
#include <vector>

namespace test_utils {
    struct CollectedSector {
        uint32_t lod         = 0;
        uint32_t sectorIndex = 0;

        uint64_t occupancy = 0;

        std::vector<uint8_t> container;
    };

    class SectorCollector {
    public:
        compute::svo::SectorSink sink() {
            return [this](const compute::svo::VoxelizedSectorView& view) {
                if (!view.container || view.bytes == 0) return false;

                CollectedSector kept;
                kept.lod         = view.lod;
                kept.sectorIndex = view.sectorIndex;
                kept.occupancy   = view.occupancy;
                kept.container.assign(view.container, view.container + view.bytes);

                m_sectors.push_back(std::move(kept));
                return true;
            };
        }

        compute::svo::SectorSink refusingSink(uint32_t acceptFirst) {
            return [this, acceptFirst](const compute::svo::VoxelizedSectorView& view) {
                if (m_sectors.size() >= acceptFirst) return false;

                CollectedSector kept;
                kept.lod         = view.lod;
                kept.sectorIndex = view.sectorIndex;
                kept.occupancy   = view.occupancy;
                kept.container.assign(view.container, view.container + view.bytes);

                m_sectors.push_back(std::move(kept));
                return true;
            };
        }

        const std::vector<CollectedSector>& sectors() const { return m_sectors; }

        size_t size() const { return m_sectors.size(); }

        bool empty() const { return m_sectors.empty(); }

        void clear() { m_sectors.clear(); }

        const CollectedSector* find(uint32_t lod, uint32_t sectorIndex) const {
            for (const CollectedSector& sector : m_sectors) {
                if (sector.lod == lod && sector.sectorIndex == sectorIndex) return &sector;
            }
            return nullptr;
        }

        size_t countAtLod(uint32_t lod) const {
            size_t n = 0;
            for (const CollectedSector& sector : m_sectors) {
                if (sector.lod == lod) ++n;
            }
            return n;
        }

        bool replayInto(compute::svo::SectorBitstreamStore& store) const {
            if (!store.isReady()) return false;

            bool ok = true;
            for (const CollectedSector& sector : m_sectors) {
                if (sector.container.empty()) continue;

                if (!store.putSector(sector.lod, sector.sectorIndex,
                                     sector.container.data(), sector.container.size(),
                                     compute::svo::BitstreamClass::Voxelized)) {
                    ok = false;
                }
            }
            return ok;
        }

    private:
        std::vector<CollectedSector> m_sectors;
    };
}
