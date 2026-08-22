#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/pingPongMeshCache.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelLayer.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    struct BrushChunkBox {
        int32_t minCx = 0, minCy = 0, minCz = 0;
        int32_t maxCx = -1, maxCy = -1, maxCz = -1;

        bool empty() const { return maxCx < minCx || maxCy < minCy || maxCz < minCz; }

        uint32_t spanX() const { return empty() ? 0u : uint32_t(maxCx - minCx + 1); }
        uint32_t spanY() const { return empty() ? 0u : uint32_t(maxCy - minCy + 1); }
        uint32_t spanZ() const { return empty() ? 0u : uint32_t(maxCz - minCz + 1); }

        uint32_t chunks() const { return spanX() * spanY() * spanZ(); }

        bool contains(int32_t cx, int32_t cy, int32_t cz) const {
            return !empty() && cx >= minCx && cx <= maxCx && cy >= minCy && cy <= maxCy
                            && cz >= minCz && cz <= maxCz;
        }
    };

    enum class BrushOp : uint8_t {
        Add = 0,
        Subtract,
        Smooth,
        Flatten,
        Paint,
    };

    struct BrushDab {
        BrushOp  op = BrushOp::Add;
        DirectX::XMFLOAT3 centre{};
        float    radius   = 0.0f;
        float    strength = 1.0f;
        uint8_t  material = 0;

        DirectX::XMFLOAT3 planeNormal{ 0.0f, 1.0f, 0.0f };
        float             planeOffset = 0.0f;
    };

    enum class BrushSource : uint8_t {
        ResidentPage = 0,
        Durable,
        SectorCache,
        LayerFile,
        Regenerated,
        Empty,
    };

    struct BrushChunkRecord {
        uint32_t    macroIdx    = UINT32_MAX;
        int32_t     cx = 0, cy = 0, cz = 0;

        uint32_t    scratchSlot = UINT32_MAX;

        BrushSource source      = BrushSource::Empty;

        uint32_t    residentPage = memory::kInvalidPage;

        bool        mutated      = false;
    };

    struct AutonomousBrushConfig {
        uint32_t maxScratchChunks = 512;

        bool injectCoarseCascades = true;

        uint32_t maxCascadeInject = SVO_MAX_LODS;

        bool encodeEagerly = false;
    };

    struct AutonomousBrushStats {
        uint64_t strokes        = 0;
        uint64_t dabs           = 0;
        uint64_t chunksFetched  = 0;
        uint64_t chunksMutated  = 0;

        uint64_t fetchBySource[6] = { 0 };

        uint64_t injectedLod0   = 0;
        uint64_t injectedCoarse = 0;

        uint64_t injectionsRaced = 0;

        uint64_t coarseUnbanked  = 0;

        uint64_t scratchSplits   = 0;

        uint64_t scratchFailures = 0;

        uint64_t encodes         = 0;
        uint64_t pendingWrites   = 0;

        uint32_t scratchHighWater = 0;
    };

    class AutonomousBrushManager {
    public:
        using ScratchRegenerator = std::function<bool(int32_t cx, int32_t cy, int32_t cz,
                                                      CUdeviceptr dst, CUstream stream)>;

        using ChunksChangedFn = std::function<void(const std::vector<BrushChunkRecord>&)>;

        bool initialize(CudaManager* cuda, SvoManager* svo,
                        CascadeBudgetCoordinator* budget,
                        const AutonomousBrushConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        void setStore(IBitstreamStore* store) { m_store = store; }

        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space);

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }

        void setRegenerator(ScratchRegenerator fn) { m_regenerate = std::move(fn); }

        void setMeshCache(render::PingPongMeshCache* cache) { m_meshCache = cache; }

        void setChunksChangedCallback(ChunksChangedFn fn) { m_onChunksChanged = std::move(fn); }

        bool applyDab(const BrushDab& dab, CUstream stream);

        bool beginStroke(const BrushChunkBox& box, CUstream stream);

        bool endStroke(CUstream stream);

        bool strokeOpen() const { return m_strokeOpen; }

        void update(CUstream stream);

        uint32_t pendingChunks() const { return uint32_t(m_pending.size()); }

        void flushPending(CUstream stream);

        const AutonomousBrushConfig& config() const { return m_config; }
        const AutonomousBrushStats&  stats()  const { return m_stats; }

        BrushChunkBox boxOf(const BrushDab& dab) const;

    private:
        bool ensureScratch(uint32_t chunks, CUstream stream);

        CUdeviceptr scratchAddress(uint32_t slot) const {
            return m_dScratch + size_t(slot) * kCoarsePageBytes;
        }

        void freeScratch();

        bool fetchChunk(BrushChunkRecord& record, CUstream stream);

        bool fetchFromResidentPage(BrushChunkRecord& record, CUstream stream);
        bool fetchFromStore(BrushChunkRecord& record, CUstream stream);
        bool fetchFromSector(BrushChunkRecord& record, CUstream stream);
        bool fetchFromLayer(BrushChunkRecord& record, CUstream stream);

        bool mutateScratch(const BrushDab& dab, CUstream stream);

        bool injectLod0(const BrushChunkRecord& record, CUstream stream);

        void refreshLegacyMips(const std::vector<uint32_t>& pageIndices, CUstream stream);

        void injectDownsampleChain(const std::vector<BrushChunkRecord>& records,
                                   CUstream stream);

        void invalidateMeshes(const std::vector<BrushChunkRecord>& records);

        struct PendingSector {
            uint32_t lod         = 0;
            uint32_t sectorIndex = 0;
            uint64_t occupancy   = 0;
            std::vector<uint32_t> scratchSlots;
            BitstreamClass cls = BitstreamClass::Durable;
        };

        void queueEncodes(const std::vector<BrushChunkRecord>& records);

        void pollEncode(CUstream stream);

        CudaManager*              m_cuda   = nullptr;
        SvoManager*               m_svo    = nullptr;
        CascadeBudgetCoordinator* m_budget = nullptr;

        IBitstreamStore*           m_store       = nullptr;
        SectorBitstreamStore*      m_sectorStore = nullptr;
        const CascadeSectorSpace*  m_sectorSpace = nullptr;
        VoxelLayerRegistry*        m_layers      = nullptr;
        render::PingPongMeshCache* m_meshCache   = nullptr;

        ScratchRegenerator m_regenerate;
        ChunksChangedFn    m_onChunksChanged;

        AutonomousBrushConfig m_config;

        CUdeviceptr m_dScratch        = 0;
        uint32_t    m_scratchChunks   = 0;

        CUdeviceptr m_dRecords        = 0;

        bool          m_strokeOpen = false;
        BrushChunkBox m_strokeBox;
        std::vector<BrushChunkRecord> m_records;

        std::vector<uint32_t> m_injectPages;
        std::vector<PendingSector> m_pending;

        SectorEncoder m_encoder;
        SectorDecoder m_decoder;

        std::vector<uint8_t> m_containerScratch;

        AutonomousBrushStats m_stats;
    };

}
