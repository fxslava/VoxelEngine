#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeFootprint.h"
#include "core/asyncProgress.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace compute::svo {
    struct VoxelizedSectorView {
        uint32_t lod         = 0;
        uint32_t sectorIndex = 0;

        uint64_t occupancy = 0;

        const uint8_t* container = nullptr;
        size_t         bytes     = 0;
    };

    using SectorSink = std::function<bool(const VoxelizedSectorView&)>;

    class VoxelLayer;

    struct OfflineVoxelizeRequest {
        const CsgTree* tree = nullptr;

        SectorSink sink;

        uint64_t layerUuid = 0;

        WorldBounds bounds;

        uint32_t maxLod = SVO_MAX_LODS;

        float bandMetres = 0.0f;

        BitstreamClass cls = BitstreamClass::Voxelized;

        VoxelStorageMode storage = VoxelStorageMode::Inherit;

        // Optional file-backed sink. Mutually exclusive with sink.
        VoxelLayer* fileLayer = nullptr;
    };

    struct OfflineVoxelizeStats {
        uint64_t written[SVO_MAX_LODS] = { 0 };

        uint64_t emptyPages = 0;

        // Pages whose query box would not fit one CSG program and were filled by splitting
        // it instead. These used to be counted as empty and dropped.
        uint64_t overflowPages = 0;

        // Split pieces that were still over the leaf budget at a single voxel: density
        // that is approximate rather than absent. Should be zero.
        uint64_t truncatedPieces = 0;

        uint64_t sectorsEncoded = 0;

        uint64_t encodeFailures = 0;

        uint64_t sinkRejections = 0;

        uint64_t bytes = 0;

        uint64_t totalWritten() const {
            uint64_t total = 0;
            for (const uint64_t n : written) total += n;
            return total;
        }
    };

    std::string formatPerCascade(const uint64_t (&perLod)[SVO_MAX_LODS]);

    struct OfflineVoxelizeResult {
        VoxelizeFootprint    footprint;
        OfflineVoxelizeStats stats;

        VoxelStorageMode storage = VoxelStorageMode::Compressed;

        bool ok = false;
    };

    struct VoxelizeControl {
        std::atomic<bool> cancel{ false };

        core::AsyncProgress* progress = nullptr;

        uint32_t reservedPhases = 0;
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
                        OfflineVoxelizeResult& out, bool& outRejected);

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

    SectorSink sectorStoreSink(SectorBitstreamStore& store);

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint);

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint, VoxelStorageMode storage);

}
