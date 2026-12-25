#pragma once
#include "compute/cudaManager.h"
#include "compute/memory/vramBudgetManager.h"
#include "compute/svo/svoManager.h"
#include "core/engineConfig.h"
#include "core/engineContext.h"
#include "core/renderContracts.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/renderTargetManager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/chunkInvalidation.h"
#include "compute/svo/virtualGeometryManager.h"
#include "compute/svo/svoRayPicker.h"
#include "scene/sceneComponents.h"
#include <cuda.h>
#include <functional>
#include <optional>
#include <vector>

#include "scene/camera.h"

namespace compute::svo { class VoxelLayerRegistry; }

namespace compute::render {
    struct ChunkRegion {
        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        static ChunkRegion fromBounds(uint32_t minX, uint32_t minY, uint32_t minZ,
                                      uint32_t maxX, uint32_t maxY, uint32_t maxZ) {
            return ChunkRegion{ minX, minY, minZ, maxX, maxY, maxZ };
        }

        static ChunkRegion single(uint32_t cx, uint32_t cy, uint32_t cz) {
            return ChunkRegion{ cx, cy, cz, cx, cy, cz };
        }

        bool empty() const { return minCx > maxCx || minCy > maxCy || minCz > maxCz; }

        bool contains(uint32_t cx, uint32_t cy, uint32_t cz) const {
            return cx >= minCx && cx <= maxCx
                && cy >= minCy && cy <= maxCy
                && cz >= minCz && cz <= maxCz;
        }
    };

    struct PageFeedbackBands {
        DirectX::XMFLOAT3 cameraPos{ 0.0f, 0.0f, 0.0f };

        float lodMaxWorld[svo::SVO_MAX_LODS] = {};

        uint32_t coarseCascadeMask = 0u;
    };

    struct VoxelRenderExtractionConfig {
        float lodMinDist[svo::SVO_MAX_LODS] = {
            0.0f,      256.0f,     512.0f,    1024.0f,   2048.0f,   4096.0f,
            8192.0f,   16384.0f,   32768.0f,  65536.0f,  131072.0f,
        };
        float lodMaxDist[svo::SVO_MAX_LODS] = {
            256.0f,    512.0f,    1024.0f,    2048.0f,   4096.0f,   8192.0f,
            16384.0f,  32768.0f,  65536.0f,   131072.0f, 1.0e9f,
        };

        float lodBlendVoxels = 24.0f;

        bool buildClassicVoxels = true;
        bool buildSmoothMesh    = true;

        std::optional<ChunkRegion> region;
    };

    class VoxelRenderManager {
    public:
        bool initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells, uint32_t maxTotalSmoothVertices = 0,
                        const core::VoxelMemoryBudget& cacheBudget = {},
                        core::VoxelRenderMode initialRenderMode = core::VoxelRenderMode::SmoothMesh);
        void destroy();

        void clearAll(CUstream stream);
        bool suspendGrid();
        bool resumeGrid();

        void extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config = {});

        CUdeviceptr getTileIndirectArgs() const { return m_dTileIndirectArgs[m_frameSlot]; }
        CUdeviceptr getTileInstanceBuf()  const { return m_dTileInstances[m_frameSlot]; }

        rhi::gpuBuffer* getDxTileArgs() const { return m_dxTileArgs[m_frameSlot]; }
        rhi::gpuBuffer* getDxTileInstance()  const { return m_dxTileInstances[m_frameSlot]; }

        bool isDataReady() const { return m_dataReady; }

        using PageVisibilityFn = std::function<void(const uint32_t* macroIds, uint32_t count)>;

        void setPageVisibilitySink(PageVisibilityFn fn) { m_onPageVisibility = std::move(fn); }

        bool wantsPageVisibility() const { return static_cast<bool>(m_onPageVisibility); }

        void submitPageVisibility(const uint32_t* macroIds, uint32_t count);

        bool isSmoothMeshEnabled() const { return m_renderMode == core::VoxelRenderMode::SmoothMesh; }

        core::VoxelRenderMode renderMode() const { return m_renderMode; }

        void setRenderMode(core::VoxelRenderMode mode, CUstream stream);

        bool isGeometryCacheEnabled() const { return m_cacheEnabled; }

        void updateGeometryCache();

        const memory::MeshBudgetPlan& geometryBudgetPlan() const { return m_lastBudgetPlan; }

        void invalidateCachedChunk(int32_t cx, int32_t cy, int32_t cz);

        void invalidateCachedChunks(const std::vector<svo::ChunkRef>& chunks);

        void invalidateAllCached();

        const svo::ChunkInvalidationStats& invalidationStats() const {
            return m_invalidator.stats();
        }

        const MeshResolution* geometryCache() const { return m_cacheEnabled ? &m_resolution : nullptr; }
        const svo::VirtualGeometryStats& geometryStats() const { return m_geometry.stats(); }

        MeshLodBlend meshLodBlend(uint32_t lod) const {
            return lod < svo::SVO_MAX_LODS ? m_meshLodBlend[lod] : MeshLodBlend{};
        }

        void setMeshDebugMode(uint32_t mode) { m_meshDebugMode = mode; }
        uint32_t meshDebugMode() const { return m_meshDebugMode; }

        // Which cascades reach the SCREEN. A pure display filter: the vista still asks for
        // every cascade, the cache still holds them and the mesher still bakes them, so
        // masking one off shows exactly what that cascade covers -- its extent, its seams
        // and its overlap with the ones around it -- without changing what is resident and
        // therefore without changing the thing being inspected.
        void setDrawLodMask(uint32_t mask) { m_drawLodMask = mask; }
        uint32_t drawLodMask() const { return m_drawLodMask; }
        bool drawsLod(uint32_t lod) const {
            return lod < svo::SVO_MAX_LODS && (m_drawLodMask & (1u << lod)) != 0;
        }

        void setVoxelLayers(const svo::VoxelLayerRegistry* layers) { m_voxelLayers = layers; }

        const MeshResolution::DrawResolution& drawResolution() const {
            return m_resolution.drawResolution();
        }

        uint64_t feedbackEpoch() const { return m_geometry.feedbackEpoch(); }
        const PageFeedbackBands& pageFeedbackBands() const { return m_pageFeedbackBands; }

        svo::VirtualGeometryManager* geometry() { return &m_geometry; }

        void setVistaRenderMode(VistaRenderMode mode) { m_geometry.vistaRender().setMode(mode); }
        VistaRenderMode vistaRenderMode() const { return m_geometry.vistaRenderView().mode(); }

        const VistaRenderStats& vistaRenderStats() const {
            return m_geometry.vistaRenderView().stats();
        }

        // Record half of the record/replay harness. Every frame writes the camera, the
        // needed set, both queues and the batch outcomes; the record table and the draw
        // holes ride along only on frames that reported a hole, because that table is the
        // bulk of the file and only holed frames have to be reconstructed.
        bool beginGeometryTrace(const std::string& path);
        void endGeometryTrace() { m_geometryTrace.close(); }
        bool isGeometryTracing() const { return m_geometryTrace.isOpen(); }

        uint64_t geometryTraceFrames() const { return m_geometryTrace.framesWritten(); }
        const std::string& geometryTracePath() const { return m_geometryTrace.path(); }

        // Tool B. Marches a world ray through the macro chunk grid and asks every oracle
        // in the engine about each chunk it crosses, separately. It reads state and
        // changes none, so it is safe to call from a paused replay.
        // `lod` selects the GRID the ray is marched on, not a filter over the answers: at
        // L the DDA steps 2^L chunks per cell, and every coordinate, anchor and box in the
        // result is that cascade's. L0 marches the chunk grid exactly as before.
        void describeRay(const svo::PickRay& ray, uint32_t maxChunks,
                         svo::RayPickResult& out, uint32_t lod = 0) const;

        // Prints a describeRay result as [RayPick] lines, the same shape as [HoleAudit].
        void logRayPick(const svo::RayPickResult& result, uint32_t maxLines) const;

        // The 3D cursor's query: one UNIT at one cascade, addressed directly rather than
        // arrived at by crossing it. Same oracles describeRay asks, so a cursor parked on
        // a chunk the ray crossed reports the same thing the table row does.
        void describeUnit(uint32_t lod, int32_t gx, int32_t gy, int32_t gz,
                          svo::SvoUnitReport& out) const;

        void logUnitPick(const svo::SvoUnitReport& report) const;

        // The cache half of the cursor readout: what every cascade over this volume holds,
        // what the queues are doing about it, and whether the two together add up to a
        // stall. Split out so the Picker panel and the log say the same thing.
        void logUnitCaches(const svo::SvoUnitReport& report) const;

        // The other half of the cursor's question. describeUnit asks the bookkeeping what
        // it REMEMBERS about a unit; this hands the unit back to the mesher and reads the
        // density out, which is the only way to tell a mesher that failed from a cascade
        // whose samples the surface passes between.
        //
        // Diagnostic readback synchronizes the geometry stream for resident units only.
        bool probeUnit(uint32_t lod, int32_t gx, int32_t gy, int32_t gz,
                       svo::UnitDensityProbe& out);

        void logUnitProbe(const svo::UnitDensityProbe& probe) const;

        // The same probe over every cascade from `lod` down to 0, covering exactly the same
        // world box: at L the box is one unit, at L-1 it is eight, at 0 it is 8^L chunks.
        // A cascade that finds the surface where a coarser one found nothing IS the
        // decimation answer, measured rather than argued.
        void probeUnitCascades(uint32_t lod, int32_t gx, int32_t gy, int32_t gz,
                               uint32_t finestLod = 0);

        // Tool A. The PageID feedback pass hands its per-tile grid over here each frame
        // once the readback lands; without it the dedup keeps only the unique list, which
        // has thrown away which pixel asked for what.
        void submitPageIdTiles(const uint32_t* ids, uint32_t tilesX, uint32_t tilesY,
                               uint32_t tileSize, uint32_t renderWidth,
                               uint32_t renderHeight);

        struct PageIdPick {
            bool available = false;

            // How stale the snapshot is. The read is 8x8-downsampled and Halton-jittered,
            // so the tile answers for ONE pixel of its 64, and that pixel moves each frame.
            uint64_t sampledFrame = 0;
            uint32_t tileSize = 0;
            uint32_t tileX = 0, tileY = 0;
            uint32_t pixelX = 0, pixelY = 0;

            uint32_t packed = 0;

            // False when the tile decoded to the no-page sentinel, which the shader writes
            // for sky -- so this is "the rasterizer saw no surface here", not "no data".
            bool isGeometry = false;

            uint32_t macroIdx = 0;
            uint32_t lod      = 0;
            int32_t  cx = 0, cy = 0, cz = 0;

            // The shader packs a GROUP index at a grouped cascade and a macro chunk index
            // otherwise, so cx/cy/cz above is the group's ANCHOR chunk when grouped.
            bool     groupedCascade = false;
            uint32_t unitIdx     = 0xFFFFFFFFu;
            uint32_t anchorMacro = 0xFFFFFFFFu;

            bool     recordFound  = false;
            uint8_t  state        = 0;
            uint16_t storedMask   = 0;
            uint16_t resolvedMask = 0;
            uint32_t vertices     = 0;
            bool     densityResident = false;
        };

        bool pickPageId(float ndcX, float ndcY, PageIdPick& out) const;

        void logPageIdPick(const PageIdPick& pick) const;

        // An ASCII map of the tiles around a pick: '.' is the no-page sentinel (the
        // rasterizer saw sky), a digit is the cascade the covering surface asked for.
        // This is what tells a HOLE from an unlit surface without a screenshot -- a hole
        // is sky-through-the-world and reads '.', a dark surface still reads a digit.
        void logPageIdNeighbourhood(const PageIdPick& pick, uint32_t radiusTiles) const;

        // The same two things the log prints, returned instead. The Picker panel and the
        // [PagePick] lines share these so the two can never describe a pick differently.
        std::string describePageIdPick(const PageIdPick& pick) const;

        void buildPageIdNeighbourhood(const PageIdPick& pick, uint32_t radiusTiles,
                                      std::vector<std::string>& outRows,
                                      uint32_t& outCovered, uint32_t& outTotal) const;

        // The same neighbourhood as a GRID OF FACTS rather than a row of characters.
        //
        // The ASCII map collapses a tile to one glyph, which is all a log line can carry.
        // A drawn view wants the cascade as a NUMBER -- it is the height axis -- and it
        // wants to tell "outside the tile grid" from "sky", which '.' and ' ' can only
        // hint at. Both readouts come off the same snapshot so they cannot disagree.
        struct PageIdTileCell {
            // Offset from the picked tile, so the consumer needs no absolute geometry.
            int32_t dx = 0, dy = 0;

            bool inGrid   = false;
            bool geometry = false;

            // Meaningless unless `geometry`; a sky tile carries no cascade at all.
            uint32_t lod = 0;

            bool picked = false;
        };

        void buildPageIdTileGrid(const PageIdPick& pick, uint32_t radiusTiles,
                                 std::vector<PageIdTileCell>& outCells,
                                 uint32_t& outRadius) const;

        bool hasPageIdSnapshot() const { return !m_pageIdTiles.empty(); }

        // --- O(1) cursor placement: the exact world point behind one pixel ---
        //
        // The probe pass hands the texel over here the frame its copy lands. It is kept as
        // the LATEST ANSWER rather than a queue: a click supersedes the one before it, and
        // an editor asking "where did I click" wants the most recent answer or none.
        void submitWorldPosProbe(const renderer::WorldPosProbeResult& result) {
            m_worldPosProbe = result;
        }

        const renderer::WorldPosProbeResult& worldPosProbe() const { return m_worldPosProbe; }

        // The chunk containing a world point, at cascade `lod`, derived rather than
        // searched: three subtracts, three divides and three floors. `lod` picks the GRID
        // the answer is expressed on -- a unit at L spans 2^L chunks -- because that is the
        // cell the cursor draws and the caches are keyed by.
        //
        // False when the point falls outside the chunk grid, which is a real answer for a
        // click on sky or on geometry beyond the world box.
        bool unitAtWorld(const DirectX::XMFLOAT3& world, uint32_t lod,
                         int32_t& gx, int32_t& gy, int32_t& gz) const;

        bool hasCachedMesh() const;

        bool isCachedGeometryPreferred() const;

        core::GeometryCacheMetrics geometryCacheMetrics() const;

        void geometryCacheBlocks(std::vector<core::GeometryCacheBlock>& out) const;

        void setVoxelMemoryBudget(const core::VoxelMemoryBudget& budget);
        const core::VoxelMemoryBudget& voxelMemoryBudget() const { return m_cacheBudget; }

        bool voxelMemoryRebuildPending() const { return m_cacheRebuildPending || m_smoothRebuildPending; }

        uint32_t smoothPoolCapacity() const { return m_maxSmoothVertices; }

        rhi::gpuBuffer* getDxMeshChunkCommands(uint32_t lod) const { return m_dxMeshCmds[m_frameSlot][lod]; }
        uint32_t getMeshChunkCommandCount(uint32_t lod) const { return m_meshCmdCount[m_frameSlot][lod]; }

        D3D12_GPU_VIRTUAL_ADDRESS getCachedMeshVB() const;
        uint32_t getCachedMeshPoolVertices() const { return m_pingPong.capacityVertices(); }

        uint32_t getTileSrvIndex() const { return m_tileSrvIdx[m_frameSlot].index; }
        uint32_t getHeightmapSrvIndex() const { return m_svo ? m_svo->getGlobalHeightmapSrv() : 0; }
		float getHeightmapScale() const { return m_svo ? m_svo->getGlobalHeightScale() : 0.0f; }
        const D3D12_INDEX_BUFFER_VIEW* getPatchIndexBufferView() const { return &m_patchIbView; }

        inline svo::SvoWorldConfig getWorldConfig() const {
            return m_svo ? m_svo->getWorldConfig() : svo::SvoWorldConfig{};
        }

        DirectX::XMMATRIX getWorldMatrix(uint32_t lod = 0) const;

		bool hasSmoothMesh(uint32_t lod) const {
		    return lod < svo::SVO_LEGACY_LODS && m_smoothMeshes[lod].indexCount > 0;
		}

		uint32_t getSmoothMeshVertexCount(uint32_t lod) const {
		    return lod < svo::SVO_LEGACY_LODS ? m_smoothMeshes[lod].vertexCount : 0;
		}

		uint32_t getSmoothMeshIndexCount(uint32_t lod) const {
		    return lod < svo::SVO_LEGACY_LODS ? m_smoothMeshes[lod].indexCount : 0;
		}

	    D3D12_GPU_VIRTUAL_ADDRESS getSmoothMeshVB(uint32_t lod) const {
	        if (!m_dxSmoothVertexPool || lod >= svo::SVO_LEGACY_LODS) return 0;
	        return m_dxSmoothVertexPool->getGpuAddress() +
	               static_cast<uint64_t>(m_smoothPoolOffset[lod]) * kSmoothVertexStride;
	    }
	    D3D12_GPU_VIRTUAL_ADDRESS getSmoothMeshIB(uint32_t lod) const {
	        if (!m_dxSmoothIndexPool || lod >= svo::SVO_LEGACY_LODS) return 0;
	        return m_dxSmoothIndexPool->getGpuAddress() +
	               static_cast<uint64_t>(m_smoothPoolOffset[lod]) * sizeof(uint32_t);
	    }

	    const memory::BudgetReport& getBudgetReport() const { return m_budget.lastReport(); }
	    memory::VramBudgetManager& getBudgetManager() { return m_budget; }

    private:
        static constexpr uint32_t kFrameSlots = 2;

        static constexpr uint32_t kSmoothVertexStride = 60;

        void refreshCandidateChunks();

        void buildChunkRequests(float camVoxX, float camVoxY, float camVoxZ,
                                const VoxelRenderExtractionConfig& config);

        bool applyBudgetGrants();

        bool ensureRequestCapacity(uint32_t requestCount);

        void extractSmoothMesh(float camVoxX, float camVoxY, float camVoxZ,
                               const VoxelRenderExtractionConfig& config, CUstream stream);

        void clearInactiveRepresentation(CUstream stream);

        CudaManager* m_cuda = nullptr;
        svo::SvoManager* m_svo  = nullptr;

        core::VoxelRenderMode m_renderMode = core::VoxelRenderMode::SmoothMesh;

        PingPongMeshCache     m_pingPong;
        MeshResolution        m_resolution;
        svo::ChunkInvalidator m_invalidator;

        void enforceGeometryBudget(CUstream stream);

        static constexpr uint64_t kBudgetHeadroomPercent = svo::kMeshGovernorPercent;

        float m_lastCamVox[3] = {0.0f, 0.0f, 0.0f};
        float m_lastLodMaxDist[svo::SVO_MAX_LODS] = {0.0f};
        bool  m_bandsKnown = false;

        std::vector<ReleasedRun> m_budgetReleased;
        memory::MeshBudgetPlan   m_lastBudgetPlan;

        uint64_t m_budgetDropsByLod[svo::SVO_MAX_LODS] = {0};

    public:
        const uint64_t* geometryBudgetDropsByLod() const { return m_budgetDropsByLod; }
    private:
        std::vector<uint32_t> m_visibleScratch;
        svo::VirtualGeometryManager m_geometry;

        void recordGeometryTrace(const core::camera& camera,
                                 float camVoxX, float camVoxY, float camVoxZ,
                                 const VoxelRenderExtractionConfig& config,
                                 const MeshResolution::CoarseDrawGrid& coarseGrid);

        renderer::WorldPosProbeResult m_worldPosProbe;

        std::vector<uint32_t> m_pageIdTiles;
        uint32_t m_pageIdTilesX = 0, m_pageIdTilesY = 0, m_pageIdTileSize = 0;
        uint32_t m_pageIdWidth = 0, m_pageIdHeight = 0;
        uint64_t m_pageIdTileFrame = 0;

        svo::GeometryTraceWriter m_geometryTrace;
        svo::GeometryTraceFrame  m_geometryTraceScratch;

        const std::vector<MeshDrawItem>& activeDrawList(uint32_t lod) const;
        bool                  m_cacheEnabled = false;

        core::VoxelMemoryBudget m_cacheBudget;

        bool m_cacheRebuildPending = false;

        bool m_smoothRebuildPending = false;

        bool m_smoothPoolBroughtUp = false;

        rhi::graphicsDevice*           m_device    = nullptr;
        renderer::renderTargetManager* m_rtManager = nullptr;

        void cachePoolSizes(uint32_t& vertices) const;

        void cachePoolSizesFor(uint32_t megabytes, uint32_t& vertices) const;

        static constexpr uint32_t reportedCascades() {
            return svo::SVO_MAX_LODS < core::GeometryCacheMetrics::kCascades
                 ? svo::SVO_MAX_LODS : core::GeometryCacheMetrics::kCascades;
        }

        PingPongMeshCacheConfig meshCacheConfigFor(uint32_t megabytes) const;

        bool bringUpGeometryCache();

        void tearDownGeometryCache();

        void rebuildGeometryCache();

        uint32_t smoothPoolVertices() const;

        static uint32_t verticesForSmoothMB(uint32_t megabytes);

        void configureSmoothBudget();

        void rebuildSmoothPool();

        bool trySmoothPoolAt(uint32_t vertices);

        static void poolFallbackLadder(uint32_t wantedMB, uint32_t defaultMB,
                                       uint32_t* outMB, uint32_t& outCount);

        void primeCacheFromNewDensity();

        MeshLodBlend m_meshLodBlend[svo::SVO_MAX_LODS];

        const svo::VoxelLayerRegistry* m_voxelLayers = nullptr;

        uint32_t m_meshDebugMode = 0;

        uint32_t m_drawLodMask = (1u << svo::SVO_MAX_LODS) - 1u;
        PageFeedbackBands m_pageFeedbackBands;

        std::vector<uint32_t> m_newDensityScratch;

        uint32_t        m_lodCommandCapacity[svo::SVO_MAX_LODS] = {};

        rhi::gpuBuffer* m_dxMeshCmds[kFrameSlots][svo::SVO_MAX_LODS] = {};
        CUdeviceptr     m_dMeshCmds[kFrameSlots][svo::SVO_MAX_LODS]  = {};
        CUexternalMemory m_extMemMeshCmds[kFrameSlots][svo::SVO_MAX_LODS] = {};
        uint32_t        m_meshCmdCount[kFrameSlots][svo::SVO_MAX_LODS] = {};

        uint32_t        m_maxChunkCommands = 0;

        std::vector<renderer::DrawIndirectArgs> m_meshCmdStaging;

        void buildCachedMeshCommands(CUstream stream);

        uint32_t m_maxTiles = 0;
        uint32_t m_maxShellVoxels = 0;
        uint32_t m_maxMcCells = 0;
        uint32_t m_frameSlot = 0;

        CUdeviceptr m_dTileIndirectArgs[kFrameSlots] = {0};
        CUdeviceptr m_dTileInstances[kFrameSlots]    = {0};
        rhi::gpuBuffer* m_dxTileArgs[kFrameSlots] = {nullptr};
        rhi::gpuBuffer* m_dxTileInstances[kFrameSlots] = {nullptr};
        CUexternalMemory m_extMemTileArgs[kFrameSlots] = {nullptr};
        CUexternalMemory m_extMemTileInst[kFrameSlots] = {nullptr};
        rhi::bindlessIndex m_tileSrvIdx[kFrameSlots];

        rhi::gpuBuffer* m_dxPatchIndexBuffer = nullptr;
        CUdeviceptr m_dPatchIndexBuffer = 0;
        CUexternalMemory m_extMemPatchIndex = nullptr;
        D3D12_INDEX_BUFFER_VIEW m_patchIbView = {};

        bool m_dataReady = false;

        PageVisibilityFn m_onPageVisibility;

        svo::MeshBuilder* m_meshBuilder = nullptr;

        svo::RawMeshResult m_smoothMeshes[svo::SVO_LEGACY_LODS] = {};

        uint32_t m_maxSmoothVertices = 0;

        uint32_t m_smoothPoolOffset[svo::SVO_LEGACY_LODS] = {0};

	    rhi::gpuBuffer* m_dxSmoothVertexPool = nullptr;
	    rhi::gpuBuffer* m_dxSmoothIndexPool  = nullptr;
	    CUdeviceptr m_dSmoothVertexPool = 0;
	    CUdeviceptr m_dSmoothIndexPool  = 0;
	    CUexternalMemory m_extMemSmoothVerts = nullptr;
	    CUexternalMemory m_extMemSmoothInds  = nullptr;

	    memory::VramBudgetManager m_budget;

	    std::vector<uint32_t> m_candidateChunks;
	    uint64_t m_candidateTableVersion = UINT64_MAX;

	    std::vector<uint8_t> m_seamColumns;

	    std::vector<svo::McChunkRequest> m_chunkRequests;
	    std::vector<svo::McChunkRequest> m_requestScratch;
	    std::vector<memory::ChunkBudgetRequest> m_budgetRequests;
	    std::vector<memory::ChunkBudgetRequest> m_budgetScratch;
	    std::vector<memory::ChunkBudgetGrant>   m_budgetGrants;
	    std::vector<uint32_t> m_hostChunkVertices;

	    uint32_t m_lodRequestOffset[svo::SVO_LEGACY_LODS] = {0};
	    uint32_t m_lodRequestCount[svo::SVO_LEGACY_LODS]  = {0};

	    CUdeviceptr m_dChunkRequests    = 0;
	    CUdeviceptr m_dChunkActiveCells = 0;
	    CUdeviceptr m_dChunkVertices    = 0;
	    CUdeviceptr m_dExactCounts      = 0;
	    uint32_t    m_requestCapacity   = 0;

	    bool m_wasOverBudget  = false;
	    bool m_wasTruncating  = false;

        CUdeviceptr m_dMcIndirectArgs[svo::SVO_LEGACY_LODS] = {0};
        CUdeviceptr m_dMcCells[svo::SVO_LEGACY_LODS]    = {0};
        rhi::gpuBuffer* m_dxMcArgs[svo::SVO_LEGACY_LODS] = {nullptr};
        rhi::gpuBuffer* m_dxMcCells[svo::SVO_LEGACY_LODS] = {nullptr};
        CUexternalMemory m_extMemMcArgs[svo::SVO_LEGACY_LODS] = {nullptr};
        CUexternalMemory m_extMemMcCells[svo::SVO_LEGACY_LODS] = {nullptr};

        CUgraph m_mcScanGraph = nullptr;
        CUgraphExec m_mcScanGraphExec = nullptr;
        CUgraphNode m_mcFindChunksNode = nullptr;
    };

}
