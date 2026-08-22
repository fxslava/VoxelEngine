#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeFootprint.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace compute::svo {
    struct OfflineVoxelizeRequest {
        const CsgTree* tree = nullptr;

        uint64_t layerUuid = 0;

        WorldBounds bounds;

        uint32_t maxLod = SVO_MAX_LODS;

        float bandMetres = 0.0f;

        BitstreamClass cls = BitstreamClass::Voxelized;

        VoxelStorageMode storage = VoxelStorageMode::Inherit;
    };

    struct VoxelizedSector {
        uint32_t lod         = 0;
        uint32_t sectorIndex = 0;

        uint64_t occupancy = 0;

        std::vector<uint8_t> container;
    };

    struct OfflineVoxelizeStats {
        uint64_t written[SVO_MAX_LODS] = { 0 };

        uint64_t emptyPages = 0;

        uint64_t sectorsEncoded = 0;

        uint64_t encodeFailures = 0;

        uint64_t bytes = 0;

        uint64_t totalWritten() const {
            uint64_t total = 0;
            for (const uint64_t n : written) total += n;
            return total;
        }
    };

    std::string formatPerCascade(const uint64_t (&perLod)[SVO_MAX_LODS]);

    struct OfflineVoxelizeResult {
        VoxelizeFootprint        footprint;
        std::vector<VoxelizedSector> sectors;
        OfflineVoxelizeStats         stats;

        VoxelStorageMode storage = VoxelStorageMode::Compressed;

        bool ok = false;
    };

    struct VoxelizeControl {
        std::atomic<bool> cancel{ false };

        std::atomic<uint64_t> pagesDone{ 0 };
        std::atomic<uint64_t> pagesTotal{ 0 };

        float progress() const {
            const uint64_t total = pagesTotal.load(std::memory_order_relaxed);
            if (total == 0) return 0.0f;
            const uint64_t done = pagesDone.load(std::memory_order_relaxed);
            return std::min(1.0f, static_cast<float>(done) / static_cast<float>(total));
        }
    };

    class OfflineVoxelizer {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        void setCompressionEnabled(bool enabled) { m_enableCompression = enabled; }

        bool compressionEnabled() const { return m_enableCompression; }

        VoxelStorageMode resolveStorage(VoxelStorageMode requested) const {
            if (requested != VoxelStorageMode::Inherit) return requested;
            return m_enableCompression ? VoxelStorageMode::Compressed : VoxelStorageMode::Raw;
        }

        bool voxelizeLayer(const OfflineVoxelizeRequest& request, OfflineVoxelizeResult& out,
                       VoxelizeControl* control = nullptr);

        CUstream stream() const { return m_stream; }

    private:
        bool voxelizeSector(const OfflineVoxelizeRequest& request, VoxelStorageMode storage,
                        const SectorSpace& space, uint32_t lod, uint32_t sectorIndex,
                        OfflineVoxelizeResult& out);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        CsgEvaluator m_csg;

        SectorEncoder m_encoder;

        bool m_enableCompression = true;

        CUdeviceptr m_dScratch = 0;

        CUstream m_stream = nullptr;

        std::vector<RockChunkParams> m_params;
        std::vector<ChunkRef>        m_refs;
    };

    bool installVoxelize(const OfflineVoxelizeResult& result, SectorBitstreamStore& store);

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint);

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint, VoxelStorageMode storage);

}
