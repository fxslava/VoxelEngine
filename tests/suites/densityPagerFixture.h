#pragma once

#include "compute/svo/densityPager.h"

namespace compute::svo {
    // GPU codec fixtures seed legacy bitstream stores from synthetic samples.
    // The production DensityPager has no encoder and no write-back API.
    class FixtureDensityPager final : public DensityPager {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, const DensityArenaConfig& config,
                        IBitstreamStore* store = nullptr) {
            m_world = svo;
            return DensityPager::initialize(cuda, svo, config, store) && m_encoder.initialize(cuda);
        }

        void destroy() {
            m_encoder.destroy();
            DensityPager::destroy();
        }

        const DensityPagerStats& seedStats() const { return m_seed; }

        bool writeDurableChunk(int32_t x, int32_t y, int32_t z, uint32_t page, CUstream stream) {
            const uint32_t macro = uint32_t(y) * m_world->getGridX() * m_world->getGridZ()
                                 + uint32_t(z) * m_world->getGridX() + uint32_t(x);
            SectorEncodeRequest request;
            request.poolBase = m_world->getVoxelPool(0);
            request.pageIndices = {page};
            request.occupancy = 1;
            request.cls = BitstreamClass::Durable;
            if (!encode(request, stream)) return false;
            store()->put(macro, m_encoder.container(), m_encoder.containerBytes(), request.cls);
            m_encoder.finish();
            if (sectorStore()) sectorStore()->erasePage(0, macro);
            ++m_seed.encodes;
            m_seed.storedBytes = store()->totalBytes();
            return true;
        }

        bool encodeSectorNow(const SectorEncodeRequest& request, CUstream stream,
                             SectorBitstreamStore* destination = nullptr) {
            auto* target = destination ? destination : sectorStore();
            if (!target || !encode(request, stream)) return false;
            const bool ok = target->putSector(request.lod, request.sectorIndex,
                                              m_encoder.container(), m_encoder.containerBytes(),
                                              request.cls);
            m_encoder.finish();
            if (ok) {
                ++m_seed.sectorEncodes;
                m_seed.sectorChunks += request.pageIndices.size();
                m_seed.encodes += request.pageIndices.size();
            }
            return ok;
        }

    private:
        bool encode(const SectorEncodeRequest& request, CUstream stream) {
            if (!m_encoder.begin(request, stream)) return false;
            if (m_encoder.drain() == SectorEncoder::Poll::Completed) return true;
            m_encoder.finish();
            return false;
        }
        SvoManager* m_world = nullptr;
        SectorEncoder m_encoder;
        DensityPagerStats m_seed;
    };
}
