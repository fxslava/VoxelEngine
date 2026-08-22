#pragma once
#include "compute/cudaManager.h"
#include "compute/memory/vramBudgetManager.h"
#include "compute/svo/svoManager.h"
#include "core/engineConfig.h"       // core::VoxelMemoryBudget
#include "core/engineContext.h"      // core::GeometryCacheMetrics
#include "core/renderContracts.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/renderTargetManager.h"
#include "compute/svo/meshBuilder.h" // [NEW] For RawMeshResult
#include "compute/svo/voxelBakePipeline.h" // the persistent cache and its bake
#include "scene/sceneComponents.h"   // core::VoxelRenderMode
#include <cuda.h>
#include <functional>
#include <optional>
#include <vector>

#include "scene/camera.h"

namespace compute::svo { class VoxelLayerRegistry; }

namespace compute::render {

    /// A region of the world in MACRO-CHUNKS, inclusive on both bounds and in
    /// page-table coordinates -- the same cx/cy/cz a McChunkRequest carries, so
    /// a caller holding a chunk already holds a region of one. Metres are
    /// deliberately not accepted: the mesher's unit of work IS the macro-chunk.
    ///
    /// A default-constructed region is empty (min > max) and matches nothing,
    /// which is why VoxelRenderExtractionConfig holds it behind an optional
    /// rather than a "whole world" sentinel every caller must remember to write.
    struct ChunkRegion {
        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        static ChunkRegion fromBounds(uint32_t minX, uint32_t minY, uint32_t minZ,
                                      uint32_t maxX, uint32_t maxY, uint32_t maxZ) {
            return ChunkRegion{ minX, minY, minZ, maxX, maxY, maxZ };
        }

        /// The region covering exactly one macro-chunk.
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

    /// What PageIdFeedbackPass needs to turn a G-buffer world position into a
    /// (chunk, cascade) request rather than just a chunk. Published by
    /// extractRenderData() so the pass reads the SAME camera and the SAME band
    /// table the draw lists were built from -- deriving it again from the
    /// render context would answer for a different instant, and the whole value
    /// of the feedback loop is that the LOD it reports is the one being drawn.
    struct PageFeedbackBands {
        DirectX::XMFLOAT3 cameraPos{ 0.0f, 0.0f, 0.0f };

        /// Outer edge of each cascade, in WORLD units. Zero means the bands
        /// have never been published, which the pass treats as "everything is
        /// LOD0" rather than as an error.
        float lodMaxWorld[svo::SVO_MAX_LODS] = {};

        /// Bit l set means cascade l's page table is indexed by GROUP, so a
        /// feedback entry naming it must carry a group index rather than a macro
        /// index. Published here, alongside the bands, for the same reason the
        /// bands are: the pass must report against the same world layout the
        /// draw lists were built from, and re-deriving it there would be a
        /// second answer that agrees only by luck.
        uint32_t coarseCascadeMask = 0u;
    };

    struct VoxelRenderExtractionConfig {
        // Cascade l is drawn between lodMinDist[l] and lodMaxDist[l], in LOD0
        // voxels. The bands abut -- lodMinDist[l] == lodMaxDist[l-1] -- which
        // the cross-fade depends on (see MeshLodBlend), and which is why both
        // tables are written out rather than one derived at the call site.
        //
        // The progression DOUBLES because the voxel does: a cascade's voxel is
        // 2^l LOD0 voxels across, so the distance at which one of its voxels
        // subtends a pixel doubles with it. The coarsest band has no outer edge
        // -- it is the world's fallback and must catch everything.
        float lodMinDist[svo::SVO_MAX_LODS] = {
            0.0f,      256.0f,     512.0f,    1024.0f,   2048.0f,   4096.0f,
            8192.0f,   16384.0f,   32768.0f,  65536.0f,  131072.0f,
        };
        float lodMaxDist[svo::SVO_MAX_LODS] = {
            256.0f,    512.0f,    1024.0f,    2048.0f,   4096.0f,   8192.0f,
            16384.0f,  32768.0f,  65536.0f,   131072.0f, 1.0e9f,
        };

        /// Half-width, in LOD0 voxels, of the zone either side of a band edge
        /// over which a chunk is drawn at BOTH cascades and the pixel shader
        /// screen-doors between them. Zero switches hard.
        ///
        /// 24 against a 256-voxel first band: wide enough that the fade takes a
        /// second of walking rather than a frame, narrow enough that the doubled
        /// draw covers a thin shell of the world. A chunk only fades when BOTH
        /// cascades are cached.
        float lodBlendVoxels = 24.0f;

        // Permission, not intent: these say which representations the caller is
        // willing to pay for. Which one is actually built is the AND of these with
        // r_voxelSmoothMesh, and the two are mutually exclusive -- see
        // extractRenderData(). Both default to true so a caller that does not care
        // simply gets whatever the toggle selects.
        bool buildClassicVoxels = true; // Minecraft-style cubes
        bool buildSmoothMesh    = true; // Marching Cubes surface

        // Unset -- the default the editor and the runtime both use -- means the
        // whole world, at whatever LOD the distance bands and the VRAM governor
        // between them decide. Set, it restricts the request list to chunks
        // inside the region, which is what measuring one chunk in isolation,
        // meshing at a fixed LOD for something that is not the camera, or
        // bisecting an artefact all need.
        //
        // NOT an incremental-update mechanism. extractSmoothMesh() re-packs the
        // shared vertex pool from scratch every frame, so a region-restricted
        // frame draws THAT REGION AND NOTHING ELSE.
        std::optional<ChunkRegion> region;
    };

    class VoxelRenderManager {
    public:
        // maxShellVoxels and maxMcCells are INDEPENDENT budgets: the first sizes
        // the classic-cube instance buffers, the second the Marching Cubes cell
        // buffer per LOD. Do not derive one from the other -- a shell voxel
        // costs 8 bytes, an MC cell 8 bytes plus whatever geometry it produces.
        //
        // maxTotalSmoothVertices is the GLOBAL smooth-geometry budget, shared by
        // every LOD rather than reserved per LOD; VramBudgetManager decides each
        // frame which chunks may spend from it, coarsening distant chunks when
        // the scene asks for more than the pool holds. 0 selects maxMcCells * 15.
        //
        // cacheBudget and initialRenderMode are taken here because together they
        // decide which geometry-cache pool is allocated and how large it is.
        // Setting them afterwards means allocating half a gigabyte at the
        // defaults and immediately freeing it.
        bool initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells, uint32_t maxTotalSmoothVertices = 0,
                        const core::VoxelMemoryBudget& cacheBudget = {},
                        core::VoxelRenderMode initialRenderMode = core::VoxelRenderMode::SmoothMesh);
        void destroy();

        /**
         * @brief The render-side wipe: every buffer DX12 can draw from is zeroed
         *        and every count the draw pass reads is set to 0.
         *
         * SvoManager::clearAll() removes the density; this removes what was
         * already extracted from it -- the indirect argument blocks for both
         * frame slots, the shell and tile instance data, the shared smooth
         * vertex/index pool, and the CPU-side mesh counts hasSmoothMesh() reads.
         *
         * BOTH frame slots, not just the current one. Extraction resets only the
         * slot it is about to write, on the assumption that the other is being
         * drawn from; a wipe cannot make that assumption, and a slot left alone
         * here is one full frame of ghost instances.
         *
         * Also drops the candidate-chunk cache, which is keyed on a page-table
         * version that is about to be emptied.
         *
         * @note Synchronisation is the caller's -- see SvoManager::clearAll().
         */
        void clearAll(CUstream stream);

        void extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config = {});

        // All getters below return the CURRENT frame slot's buffers (see m_frameSlot):
        // CUDA writes into frame N's slot, DX12 records read commands from that same
        // slot within the same frame; frame N+1 uses the other slot — footprints are isolated.
        CUdeviceptr getTileIndirectArgs() const { return m_dTileIndirectArgs[m_frameSlot]; }
        CUdeviceptr getTileInstanceBuf()  const { return m_dTileInstances[m_frameSlot]; }

        rhi::gpuBuffer* getDxTileArgs() const { return m_dxTileArgs[m_frameSlot]; }
        rhi::gpuBuffer* getDxTileInstance()  const { return m_dxTileInstances[m_frameSlot]; }

        bool isDataReady() const { return m_dataReady; }

        // Screen-space page visibility, as a relay and nothing more.
        // PageIdFeedbackPass reads which macro-chunks were on screen and
        // DensityArena wants that as eviction heat. Neither has any business
        // knowing the other exists -- the pass is a D3D12 dispatch, the arena is
        // device-free bookkeeping -- and this is the one object both sides hold
        // a pointer to. Wired up by SimulationEngine, which owns both ends.

        /// @param macroIds every tile's answer, INCLUDING UINT32_MAX for tiles
        ///        that saw sky or geometry outside the grid. Not filtered here:
        ///        the sink knows which ids it is holding and this does not.
        using PageVisibilityFn = std::function<void(const uint32_t* macroIds, uint32_t count)>;

        void setPageVisibilitySink(PageVisibilityFn fn) { m_onPageVisibility = std::move(fn); }

        // --- The Spike view's source ---
        //
        // A relay, like the sink above and for the same reason: the scout is
        // brought up with the density pager and the debug pass only ever sees
        // this manager. Set by SimulationEngine once both ends exist.
        //
        // The GRID is asked for per frame rather than stored, because it follows
        // the viewport's aspect and a cached copy would let the view index last
        // frame's lattice after a resize.
        using ScoutTileGridFn = std::function<void(uint32_t& outX, uint32_t& outY)>;

        void setScoutTileSource(rhi::gpuBuffer* buffer, ScoutTileGridFn grid) {
            m_scoutTiles = buffer;
            m_onScoutTileGrid = std::move(grid);
        }

        rhi::gpuBuffer* scoutTileBuffer() const { return m_scoutTiles; }

        /// The scout's last ray grid, or (0,0) when it has not dispatched with a
        /// buffer attached -- which the Spike view draws as unavailable.
        void scoutTileGrid(uint32_t& outX, uint32_t& outY) const {
            outX = outY = 0;
            if (m_onScoutTileGrid) m_onScoutTileGrid(outX, outY);
        }

        /// Whether anything is listening. The feedback pass gates on this, so a
        /// build with no pager pays neither the dispatch nor the readback.
        bool wantsPageVisibility() const { return static_cast<bool>(m_onPageVisibility); }

        /// Relays to the sink AND records the frame's visible set for the mesh
        /// cache's eviction hierarchy (Rule A). Not const any more for that
        /// reason: the manager now keeps something.
        void submitPageVisibility(const uint32_t* macroIds, uint32_t count);

        /**
         * @brief True when the voxel surface is represented by the Marching
         *        Cubes mesh rather than by shell cubes.
         *
         * The single source of truth for the choice. The draw pass must consult
         * this rather than keep its own copy: the mode gates extraction, so a
         * pass that disagreed would draw a representation nothing filled in, or
         * two representations of the same surface at once.
         */
        bool isSmoothMeshEnabled() const { return m_renderMode == core::VoxelRenderMode::SmoothMesh; }

        core::VoxelRenderMode renderMode() const { return m_renderMode; }

        /**
         * @brief Switches which representation is extracted and drawn.
         *
         * A no-op when the mode is unchanged. When it does change, the
         * representation being left is cleared immediately rather than left to
         * expire. Safe to call every frame, which is what lets it be driven
         * straight from the authored scene settings.
         *
         * @param stream Where the clearing memsets are issued. They are ordered
         *               against the extraction that follows on the same stream,
         *               so no explicit fence is needed at the call site.
         */
        void setRenderMode(core::VoxelRenderMode mode, CUstream stream);


        // The persistent geometry cache (r_voxelCachedGeometry). Off by default,
        // in which case nothing is allocated, nothing is baked, and the
        // per-frame extraction above is the only producer.
        //
        // Turned on, the cache and its bake pipeline come up ALONGSIDE the
        // per-frame path rather than replacing it: the cost is one extra pool
        // and the bake's own stream, and the benefit is that the two
        // representations can be compared on the same frame.

        /// True when the pool came up and the bake pipeline is running.
        bool isGeometryCacheEnabled() const { return m_cacheEnabled; }

        /**
         * @brief One tick of the bake: publish what finished, retire what the
         *        GPU is done with, dispatch new work.
         *
         * @param frameFenceValue     What will be signalled for the frame being
         *                            recorded now.
         * @param completedFenceValue What has already been signalled.
         *
         * Both must come from the SAME fence the draw is ordered against, or a
         * block is recycled while a submitted command list still names it. The
         * editor passes the sim fence's signal/wait pair.
         */
        void updateGeometryCache(uint64_t frameFenceValue, uint64_t completedFenceValue);

        /// The last budget plan carried out, for the statistics readout.
        const memory::MeshBudgetPlan& geometryBudgetPlan() const { return m_lastBudgetPlan; }

        /// Marks a chunk's cached geometry out of date. Safe every frame of a
        /// drag -- coalescing is the bake pipeline's rule 2.
        void invalidateCachedChunk(int32_t cx, int32_t cy, int32_t cz);

        /// The footprint of one edit, straight from RockModifierSystem's
        /// chunks-changed callback. Each entry expands by the dependency halo
        /// inside the bake, so this must be the chunks that CHANGED, not the
        /// chunks whose meshes are now wrong.
        void invalidateCachedChunks(const std::vector<svo::ChunkRef>& chunks);

        void invalidateAllCached();

        const MeshResolution* geometryCache() const { return m_cacheEnabled ? &m_resolution : nullptr; }
        const svo::VoxelBakeStats& bakeStats() const { return m_bakePipeline.stats(); }

        /// How LOD @p lod's mesh command buffer is grouped this frame, and the
        /// band edges the dither fades across. Resolved during
        /// extractRenderData(), from the same camera and the same bands the
        /// draw lists were built with -- reading them again in the pass is how
        /// a fade ends up one frame behind the geometry it is fading.
        MeshLodBlend meshLodBlend(uint32_t lod) const {
            return lod < svo::SVO_MAX_LODS ? m_meshLodBlend[lod] : MeshLodBlend{};
        }

        // The viewport debug view (rule 5): colours every drawn chunk by WHY it
        // is drawn at the cascade it is drawn at -- green for the detail the
        // bands asked for, blue for a region that is still live CSG, and a
        // yellow-to-red ramp for a rule-4 fallback, reddening with how coarse
        // the substitute is.
        //
        // Costs two extra ExecuteIndirects per cascade and nothing else: the
        // three classes are already a partition of the solid group
        // (MeshLodBlend), so the view splits one call into three with the same
        // PSO, the same state and the same commands.

        /// 0 is off. Non-zero is a core::VoxelMeshDebugMode.
        void setMeshDebugMode(uint32_t mode) { m_meshDebugMode = mode; }
        uint32_t meshDebugMode() const { return m_meshDebugMode; }

        /// The layer registry the debug view classifies against. Borrowed;
        /// null means every draw is labelled procedural, which is the truth for
        /// a world with no layers.
        void setVoxelLayers(const svo::VoxelLayerRegistry* layers) { m_voxelLayers = layers; }

        /// What the last draw-list build resolved -- exact, fallback and hole
        /// counts. The instrument rule 4 is read through.
        const MeshResolution::DrawResolution& drawResolution() const {
            return m_resolution.drawResolution();
        }


        /// Where the camera was and where the cascades hand over, in WORLD
        /// units, as of the last extractRenderData(). PageIdFeedbackPass needs
        /// both to answer "which cascade does this pixel want" -- see
        /// PageFeedbackBands.
        const PageFeedbackBands& pageFeedbackBands() const { return m_pageFeedbackBands; }

        /// The bake, so SimulationEngine can hand it the density pager. Exposed
        /// rather than forwarded because attaching a pager is a one-time wiring
        /// decision made by whoever owns both, not a service this class offers.
        svo::VoxelBakePipeline* bakePipeline() { return &m_bakePipeline; }

        /// True when the cache is on AND has cubes to draw this frame. The draw
        /// pass switches on this, not on the cvar: a cache that is enabled but
        /// still baking has nothing to show, and the per-frame path must keep
        /// drawing until it does. STALE BEATS EMPTY, one level up.
        bool hasCachedCubes() const;

        /// The same question for the Marching Cubes mesh, deciding two things
        /// rather than one: whether IndirectVoxelPass draws the cached triangles
        /// AND whether extractRenderData bothers with the per-frame re-mesh.
        /// Both read it after buildCachedMeshCommands() has filled the counts,
        /// so the picture and the work that produced it cannot disagree.
        bool hasCachedMesh() const;

        /// Whether the cache is up AND r_voxelCachedGeometry currently selects
        /// it. Read live, so the debug panel's checkbox takes effect this frame.
        bool isCachedGeometryPreferred() const;

        /// A snapshot for the debug panel. Safe when the cache is off -- the
        /// returned struct's `available` is then false and nothing else is set.
        core::GeometryCacheMetrics geometryCacheMetrics() const;

        /// Flattens the record table into one entry per allocated block, for the
        /// profiler panel's treemap. @p out is cleared first, and comes back
        /// EMPTY when the cache is off -- which is the same thing the panel does
        /// with a cache holding nothing, so it needs no separate case.
        void geometryCacheBlocks(std::vector<core::GeometryCacheBlock>& out) const;

        // ONE CACHE POOL AT A TIME: the cache holds the representation the frame
        // is DRAWN from and nothing else. Holding both costs 480 MiB of
        // triangles in a session that renders cubes, or 32 MiB of instances in
        // one that never does.
        //
        // Which pool exists therefore follows m_renderMode, and the mode and
        // both budgets can change while the engine is running. None of them is
        // applied where it is set: a rebuild destroys DX12 buffers CUDA has
        // imported and a command list may still name, so it is DEFERRED to the
        // top of updateGeometryCache(), the one point in the frame with a fence
        // pair in hand.
        //
        // The SMOOTH pool is not the cache. It is the per-frame Marching Cubes
        // pool a SmoothMesh scene is drawn from, rebuilt separately, and it is
        // the number a large sphere runs out of. See core::VoxelMemoryBudget.

        /// The pool sizes to use, in MiB. Safe before initialize() -- the values
        /// are what the first bring-up uses -- and safe after, where each
        /// changed field schedules only its own pool's rebuild.
        ///
        /// A CACHE rebuild DROPS EVERY CACHED CHUNK; the bake re-fills it from
        /// the page table over the following frames. Resizing re-allocates, with
        /// no data migration between pools.
        void setVoxelMemoryBudget(const core::VoxelMemoryBudget& budget);
        const core::VoxelMemoryBudget& voxelMemoryBudget() const { return m_cacheBudget; }

        /// True between a budget or mode change and the rebuild that services
        /// it. The panel greys its controls out while this is set, so a second
        /// change cannot be queued on top of one that has not happened yet.
        bool voxelMemoryRebuildPending() const { return m_cacheRebuildPending || m_smoothRebuildPending; }

        /// Capacity of the per-frame smooth pool, in vertices. What the budget
        /// readout shows against the governor's grant.
        uint32_t smoothPoolCapacity() const { return m_maxSmoothVertices; }

        // --- What the draw pass binds, when hasCachedCubes() ------------------
        rhi::gpuBuffer* getDxShellChunkCommands(uint32_t lod) const { return m_dxShellCmds[m_frameSlot][lod]; }
        uint32_t getShellChunkCommandCount(uint32_t lod) const { return m_shellCmdCount[m_frameSlot][lod]; }

        /// Bindless index of the shared Cubes POOL -- one buffer for the whole
        /// world, not one per LOD. Every chunk's block lives in it and the
        /// per-command chunkId is what selects between them.
        uint32_t getShellPoolSrvIndex() const { return m_shellPoolSrvIdx.index; }

        // --- What the draw pass binds, when hasCachedMesh() -------------------
        //
        // Simpler than the Cubes equivalent, and for a structural reason worth
        // stating: a cached mesh block is drawn NON-INDEXED out of a vertex
        // buffer, so StartVertexLocation reaches the input assembler and a plain
        // D3D12_DRAW_ARGUMENTS selects the block. The Cubes path needs a root
        // constant per command only because its instances come from a
        // StructuredBuffer, where nothing in the draw arguments can address a
        // sub-range. Hence cmdSigDrawInstanced here and cmdSigShellChunk there.
        rhi::gpuBuffer* getDxMeshChunkCommands(uint32_t lod) const { return m_dxMeshCmds[m_frameSlot][lod]; }
        uint32_t getMeshChunkCommandCount(uint32_t lod) const { return m_meshCmdCount[m_frameSlot][lod]; }

        /// The whole cached mesh pool as one vertex buffer view. ONE view for
        /// every LOD and every chunk: the per-command StartVertexLocation is
        /// what reaches a block, so re-binding per draw would buy nothing and
        /// cost a command list entry per chunk.
        D3D12_GPU_VIRTUAL_ADDRESS getCachedMeshVB() const;
        uint32_t getCachedMeshPoolVertices() const { return m_pingPong.capacityVertices(); }

        // --- NEW METHODS FOR TILES AND THE HEIGHTMAP ---
        uint32_t getTileSrvIndex() const { return m_tileSrvIdx[m_frameSlot].index; }
        uint32_t getHeightmapSrvIndex() const { return m_svo ? m_svo->getGlobalHeightmapSrv() : 0; }
		float getHeightmapScale() const { return m_svo ? m_svo->getGlobalHeightScale() : 0.0f; }
        const D3D12_INDEX_BUFFER_VIEW* getPatchIndexBufferView() const { return &m_patchIbView; }

        inline svo::SvoWorldConfig getWorldConfig() const { 
            return m_svo ? m_svo->getWorldConfig() : svo::SvoWorldConfig{}; 
        }

        DirectX::XMMATRIX getWorldMatrix(uint32_t lod = 0) const;

        // --- The smooth mesh, as DX12 sees it --------------------------------
		bool hasSmoothMesh(uint32_t lod) const { 
		    return lod < svo::SVO_LEGACY_LODS && m_smoothMeshes[lod].indexCount > 0; 
		}

		// [NEW] Returns the vertex count
		uint32_t getSmoothMeshVertexCount(uint32_t lod) const { 
		    return lod < svo::SVO_LEGACY_LODS ? m_smoothMeshes[lod].vertexCount : 0; 
		}

		uint32_t getSmoothMeshIndexCount(uint32_t lod) const { 
		    return lod < svo::SVO_LEGACY_LODS ? m_smoothMeshes[lod].indexCount : 0; 
		}

		// Every LOD draws out of the same pool, at the sub-range the budget
		// governor granted it this frame -- hence the offset. Vertex sub-ranges are
		// multiples of the 60-byte stride and index sub-ranges multiples of 4, so
		// both stay within D3D12's alignment rules for buffer views.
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

	    /// Last frame's budget decision. Cheap to poll from the debug UI.
	    const memory::BudgetReport& getBudgetReport() const { return m_budget.lastReport(); }
	    memory::VramBudgetManager& getBudgetManager() { return m_budget; }

    private:
        // Number of CUDA↔DX12 multi-buffering slots (matches the swapchain frameCount).
        static constexpr uint32_t kFrameSlots = 2;

        /// Bytes per smooth-mesh vertex (renderer::vertex / McVertex).
        static constexpr uint32_t kSmoothVertexStride = 60;

        // --- Adaptive smooth-mesh path (see extractSmoothMesh) ---------------

        /// Rebuilds m_candidateChunks from the page table. Only macro-chunks that
        /// can produce surface geometry survive; cached against the table version
        /// because the topology changes far less often than the camera does.
        void refreshCandidateChunks();

        /// Per frame: candidates -> distance -> desired LOD -> request list,
        /// grouped by LOD into m_chunkRequests with m_lodRequest{Offset,Count}.
        void buildChunkRequests(float camVoxX, float camVoxY, float camVoxZ,
                                const VoxelRenderExtractionConfig& config);

        /// Rewrites m_chunkRequests to follow the governor's grants. Returns false
        /// when nothing moved, so the caller can skip the re-upload.
        bool applyBudgetGrants();

        bool ensureRequestCapacity(uint32_t requestCount);

        /// The whole estimate -> govern -> extract -> mesh chain for one frame.
        void extractSmoothMesh(float camVoxX, float camVoxY, float camVoxZ,
                               const VoxelRenderExtractionConfig& config, CUstream stream);

        /// Zeroes the buffers belonging to whichever representation is not
        /// `m_renderMode`. Called on a mode change; see setRenderMode().
        void clearInactiveRepresentation(CUstream stream);

        CudaManager* m_cuda = nullptr;
        svo::SvoManager* m_svo  = nullptr;

        /// Cubes unless a scene says otherwise -- the same default the debug
        /// variable this replaced carried.
        core::VoxelRenderMode m_renderMode = core::VoxelRenderMode::SmoothMesh;

        // --- The persistent cache, when r_voxelCachedGeometry is on ----------
        /// STORAGE and RESOLUTION, separately owned. The store relocates
        /// geometry behind stable handles; the record table survives that, which
        /// is why it is not a member of the store.
        PingPongMeshCache     m_pingPong;
        MeshResolution        m_resolution;

        /// COVERAGE OUTRANKS DETAIL. Demotes and evicts the finest cascades to
        /// keep the coarse ones funded; see the definition for why the ceiling
        /// sits below capacity.
        void enforceGeometryBudget(CUstream stream);

        /// Percent of the buffer the governor holds the resident set to. The
        /// remainder is what a tick's promotion draws on, so a bake that lands
        /// while the set is at the ceiling still has somewhere to go -- a
        /// governor that only acts at 100% has already let something be refused.
        static constexpr uint64_t kBudgetHeadroomPercent = 85;

        /// The camera and bands the last draw-list build resolved. The governor
        /// runs a tick earlier than the build, so it ranks against these rather
        /// than re-deriving them and disagreeing.
        float m_lastCamVox[3] = {0.0f, 0.0f, 0.0f};
        float m_lastLodMaxDist[svo::SVO_MAX_LODS] = {0.0f};
        bool  m_bandsKnown = false;

        /// Reused so a governed frame allocates nothing.
        std::vector<ReleasedRun> m_budgetReleased;
        memory::MeshBudgetPlan   m_lastBudgetPlan;

        /// Cumulative, per cascade. Which cascade the governor is taking from is
        /// the only thing that says whether it is freeing DETAIL or COVERAGE.
        uint64_t m_budgetDropsByLod[svo::SVO_MAX_LODS] = {0};

    public:
        /// For the heartbeat: what the governor has taken, per cascade.
        const uint64_t* geometryBudgetDropsByLod() const { return m_budgetDropsByLod; }
    private:

        /// Reused by submitPageVisibility() so a per-frame relay allocates
        /// nothing. Holds macro indices, never packed PageID entries.
        std::vector<uint32_t> m_visibleScratch;
        svo::VoxelBakePipeline m_bakePipeline;
        bool                  m_cacheEnabled = false;

        /// Pool sizes in MiB, one figure per representation. See
        /// setVoxelMemoryBudget() and core::VoxelMemoryBudget.
        core::VoxelMemoryBudget m_cacheBudget;

        /// Set by a cache-budget or render-mode change, cleared by the rebuild
        /// that services it at the top of updateGeometryCache().
        bool m_cacheRebuildPending = false;

        /// The same, for the per-frame smooth pool. A separate flag because it
        /// is a separate pool: raising the smooth budget must not drop every
        /// cached chunk, which is several visible seconds of re-baking.
        bool m_smoothRebuildPending = false;

        /// True once initialize() has run, and nothing else.
        ///
        /// NOT `m_maxSmoothVertices > 0`: rebuildSmoothPool() reports a FAILURE
        /// by zeroing that capacity, so standing in for "the pool has been
        /// brought up" with it means one refused allocation disables the smooth
        /// mesh for the session -- including the budget change that would fix it.
        bool m_smoothPoolBroughtUp = false;

        /// Held for the rebuild. initialize() is handed both and the cache can
        /// be torn down and stood back up long afterwards, so keeping them is
        /// what makes the rebuild callable from a frame rather than only from
        /// the bring-up path.
        rhi::graphicsDevice*           m_device    = nullptr;
        renderer::renderTargetManager* m_rtManager = nullptr;

        /// Pool sizes for the CURRENT render mode, in elements. Exactly one of
        /// the two is non-zero -- that is the whole of the exclusivity rule, in
        /// the one place it is decided.
        void cachePoolSizes(uint32_t& vertices) const;

        /// The same rule priced at an arbitrary budget rather than at the live
        /// one, so the fallback ladder can ask for a rung without having to
        /// restate which representation is cached -- which is the one thing this
        /// pair of functions exists to keep in a single place.
        void cachePoolSizesFor(uint32_t megabytes, uint32_t& vertices) const;

        /// The SMALLER of the two cascade counts. engine_core declares its own
        /// (it cannot see SVO_MAX_LODS) and a build where they disagree should
        /// report fewer cascades rather than write past an array.
        static constexpr uint32_t reportedCascades() {
            return svo::SVO_MAX_LODS < core::GeometryCacheMetrics::kCascades
                 ? svo::SVO_MAX_LODS : core::GeometryCacheMetrics::kCascades;
        }

        /// The store's configuration at one rung of the fallback ladder.
        /// megabytes sizes ONE of the ping-pong pair; see the definition.
        PingPongMeshCacheConfig meshCacheConfigFor(uint32_t megabytes) const;

        /// Allocates the pools, starts the bake and builds the command buffers.
        /// Leaves m_cacheEnabled false and logs on any failure; the caller is
        /// expected to keep running without a cache rather than to abort.
        bool bringUpGeometryCache();

        /// The inverse, GPU-idle. Frees the bindless SRV and the CUDA imports so
        /// the pools can be re-created at a different size.
        void tearDownGeometryCache();

        /// tearDown + bringUp, plus the re-prime that re-fills the new pools.
        void rebuildGeometryCache();

        /// The per-frame smooth pool's capacity in vertices, from the budget.
        /// 64 bytes per vertex, not 60 -- the index pool is sized in lockstep.
        uint32_t smoothPoolVertices() const;

        /// The same arithmetic for an arbitrary figure, so the fallback ladder
        /// can price a rung it is not currently configured at.
        static uint32_t verticesForSmoothMB(uint32_t megabytes);

        /// Hands m_maxSmoothVertices to VramBudgetManager and logs it. Called
        /// at bring-up and again after every smooth-pool rebuild, because a
        /// governor still holding the old ceiling would grant vertices the pool
        /// no longer has.
        void configureSmoothBudget();

        /// Re-allocates the smooth vertex/index pools at the budgeted size,
        /// serviced from updateGeometryCache() for the same reason the cache's
        /// rebuild is. Falls back down a ladder of budgets rather than failing
        /// outright -- see poolFallbackLadder().
        void rebuildSmoothPool();

        /// Tries to allocate and import the smooth pool at exactly @p vertices.
        /// @return false having left the pool empty and logged why; the caller
        ///         decides whether to try a smaller figure.
        bool trySmoothPoolAt(uint32_t vertices);

        /**
         * @brief The budget ladder both pools try, in order: what the user asked
         *        for, the shipped default, then core::kVoxelPoolMinMB.
         *
         * A budget the card refuses is a CONFIGURATION problem, and the engine's
         * job in the face of one is to come up anyway and say so. Duplicates are
         * skipped, so an already-default budget costs one attempt rather than
         * two, and the ladder is built rather than hardcoded so the two pools
         * cannot drift apart in what "the default" means.
         *
         * @param wantedMB the user's figure.
         * @param outMB    receives at least one entry.
         */
        static void poolFallbackLadder(uint32_t wantedMB, uint32_t defaultMB,
                                       uint32_t* outMB, uint32_t& outCount);

        /// Queues a bake for every chunk that has gained density since the last
        /// tick and does not already have geometry or a bake owed. See the
        /// definition for why this replaced a whole-grid scan keyed on
        /// SvoManager::getTableVersion().
        void primeCacheFromNewDensity();

        /// Per-LOD command grouping and fade edges for the frame being recorded.
        /// Filled beside buildDrawLists() so the two cannot describe different
        /// frames.
        MeshLodBlend m_meshLodBlend[svo::SVO_MAX_LODS];

        /// Borrowed, for the debug view's classification only. Null is the
        /// ordinary state for a purely procedural world and for every test.
        const svo::VoxelLayerRegistry* m_voxelLayers = nullptr;

        uint32_t m_meshDebugMode = 0;
        PageFeedbackBands m_pageFeedbackBands;

        /// The drained list, held so the per-frame prime does not allocate. It
        /// is O(chunks that changed) on a normal frame and O(grid) only on the
        /// resync path, which is a world wipe.
        std::vector<uint32_t> m_newDensityScratch;

        /// Per-chunk indirect commands, rebuilt every frame from the cache's
        /// draw lists. Multi-buffered like every other buffer DX12 reads while
        /// CUDA writes the other slot.
        rhi::gpuBuffer* m_dxShellCmds[kFrameSlots][svo::SVO_MAX_LODS] = {};
        CUdeviceptr     m_dShellCmds[kFrameSlots][svo::SVO_MAX_LODS]  = {};
        CUexternalMemory m_extMemShellCmds[kFrameSlots][svo::SVO_MAX_LODS] = {};
        uint32_t        m_shellCmdCount[kFrameSlots][svo::SVO_MAX_LODS] = {};

        /// Commands each cascade's buffers hold -- that cascade's GROUP count,
        /// clamped to the chunk grid. See bringUpGeometryCache(): sizing every
        /// cascade for the whole grid is what made a deep chain look
        /// unaffordable, and it was never the right ceiling even for three.
        uint32_t        m_lodCommandCapacity[svo::SVO_MAX_LODS] = {};

        /// The same, for the Marching Cubes mesh. A separate set rather than one
        /// buffer reinterpreted per mode: the two command signatures have
        /// different strides (20 against 16), so a shared buffer would have to be
        /// sized for the larger and read with the smaller, and the first mode
        /// switch after a resize would read commands at the wrong offset.
        rhi::gpuBuffer* m_dxMeshCmds[kFrameSlots][svo::SVO_MAX_LODS] = {};
        CUdeviceptr     m_dMeshCmds[kFrameSlots][svo::SVO_MAX_LODS]  = {};
        CUexternalMemory m_extMemMeshCmds[kFrameSlots][svo::SVO_MAX_LODS] = {};
        uint32_t        m_meshCmdCount[kFrameSlots][svo::SVO_MAX_LODS] = {};

        /// Commands one LOD's list may hold. Shared by both representations --
        /// the ceiling is the grid, and a chunk appears in exactly one LOD's
        /// list, so it bounds all three lists of both representations.
        uint32_t        m_maxChunkCommands = 0;

        /// One SRV for the whole Cubes pool; see getShellPoolSrvIndex().
        rhi::bindlessIndex m_shellPoolSrvIdx;

        /// Staging for the commands, reused so a frame does not allocate.
        std::vector<renderer::ShellChunkCommand> m_shellCmdStaging;
        std::vector<renderer::DrawIndirectArgs>  m_meshCmdStaging;

        /// Packs the cache's draw lists into the frame slot's command buffers.
        void buildCachedShellCommands(CUstream stream);
        void buildCachedMeshCommands(CUstream stream);

        uint32_t m_maxTiles = 0;
        uint32_t m_maxShellVoxels = 0; // Capacity of the classic-cube instance buffers
        uint32_t m_maxMcCells = 0;     // Capacity of the Marching Cubes cell buffer
        uint32_t m_frameSlot = 0; // Current slot; advanced at the start of extractRenderData()

        // 2D tiles (multi-buffered per frame slot)
        CUdeviceptr m_dTileIndirectArgs[kFrameSlots] = {0};
        CUdeviceptr m_dTileInstances[kFrameSlots]    = {0};
        rhi::gpuBuffer* m_dxTileArgs[kFrameSlots] = {nullptr};
        rhi::gpuBuffer* m_dxTileInstances[kFrameSlots] = {nullptr};
        CUexternalMemory m_extMemTileArgs[kFrameSlots] = {nullptr};
        CUexternalMemory m_extMemTileInst[kFrameSlots] = {nullptr};
        rhi::bindlessIndex m_tileSrvIdx[kFrameSlots]; // [NEW] SRV for the tiles

        // [NEW] Index buffer for the 32x32 patch (static, written once — single instance)
        rhi::gpuBuffer* m_dxPatchIndexBuffer = nullptr;
        CUdeviceptr m_dPatchIndexBuffer = 0;
        CUexternalMemory m_extMemPatchIndex = nullptr;
        D3D12_INDEX_BUFFER_VIEW m_patchIbView = {};

        // The per-frame Cubes extraction is gone. The representation is baked
        // per chunk into VoxelMeshCache's shell pool and drawn with one
        // ExecuteIndirect per LOD over m_dxShellCmds; mark/scan/pack survive as
        // kernels the bake calls. What was deleted read the density pool
        // directly, which is what made freeing that density impossible
        // (design.md R2).

        bool m_dataReady = false;

        /// Installed by SimulationEngine when a pager exists. See
        /// setPageVisibilitySink().
        PageVisibilityFn m_onPageVisibility;

        rhi::gpuBuffer*  m_scoutTiles = nullptr;
        ScoutTileGridFn  m_onScoutTileGrid;

        svo::MeshBuilder* m_meshBuilder = nullptr; // [NEW] Reference to the global mesher
        // Everything from here to m_dxMcCells belongs to extractSmoothMesh(),
        // which reads the shared page table and the parallel per-chunk mip pools
        // at 32/16/8. It has no notion of a coarse GROUP, so it cannot draw
        // cascade 3 and deeper at all -- those exist only as groups.
        //
        // Hence SVO_LEGACY_LODS rather than SVO_MAX_LODS: m_dxMcCells is
        // maxMcCells * 8 bytes per entry, so eleven of them would spend VRAM on
        // eight cascades this path can never fill. buildChunkRequests() clamps a
        // chunk's band to the coarsest legacy cascade to match.
        svo::RawMeshResult m_smoothMeshes[svo::SVO_LEGACY_LODS] = {}; // [NEW] Mesh cache for drawing

        // Capacity of the shared smooth pool, in vertices (== indices).
        uint32_t m_maxSmoothVertices = 0;
        // Where each LOD's slice of the pool starts this frame, in vertices.
        uint32_t m_smoothPoolOffset[svo::SVO_LEGACY_LODS] = {0};

	    // [NEW] One shared pool for all LODs (DX12 + CUDA interop)
	    rhi::gpuBuffer* m_dxSmoothVertexPool = nullptr;
	    rhi::gpuBuffer* m_dxSmoothIndexPool  = nullptr;
	    CUdeviceptr m_dSmoothVertexPool = 0;
	    CUdeviceptr m_dSmoothIndexPool  = 0;
	    CUexternalMemory m_extMemSmoothVerts = nullptr;
	    CUexternalMemory m_extMemSmoothInds  = nullptr;

	    // --- VRAM governor and its per-frame working set --------------------
	    memory::VramBudgetManager m_budget;

	    /// Macro-chunks that can produce surface geometry, cached by table version.
	    std::vector<uint32_t> m_candidateChunks; // macroIdx
	    uint64_t m_candidateTableVersion = UINT64_MAX;

	    /// One byte per (cx, cz) column: non-zero where the column has been
	    /// promoted to 3D voxels AND borders a column that has not. Those columns
	    /// meet a 2.5D fallback tile and are pinned to LOD0 -- see
	    /// buildChunkRequests(). Rebuilt alongside m_candidateChunks and cached
	    /// against the same table version, being derived from the same scan.
	    std::vector<uint8_t> m_seamColumns;

	    std::vector<svo::McChunkRequest> m_chunkRequests;
	    std::vector<svo::McChunkRequest> m_requestScratch;
	    std::vector<memory::ChunkBudgetRequest> m_budgetRequests;
	    std::vector<memory::ChunkBudgetRequest> m_budgetScratch;
	    std::vector<memory::ChunkBudgetGrant>   m_budgetGrants;
	    std::vector<uint32_t> m_hostChunkVertices; // pre-pass readback

	    uint32_t m_lodRequestOffset[svo::SVO_LEGACY_LODS] = {0};
	    uint32_t m_lodRequestCount[svo::SVO_LEGACY_LODS]  = {0};

	    CUdeviceptr m_dChunkRequests    = 0; // McChunkRequest[m_requestCapacity]
	    CUdeviceptr m_dChunkActiveCells = 0; // uint32[m_requestCapacity]
	    CUdeviceptr m_dChunkVertices    = 0; // uint32[m_requestCapacity]
	    CUdeviceptr m_dExactCounts      = 0; // 2 x uint32 per LOD
	    uint32_t    m_requestCapacity   = 0;

	    // Being over budget is a steady state in a dense world, not an incident, so
	    // the warnings fire on the transition into it rather than every frame.
	    bool m_wasOverBudget  = false;
	    bool m_wasTruncating  = false;

        // Additional MC buffers for the private section
        CUdeviceptr m_dMcIndirectArgs[svo::SVO_LEGACY_LODS] = {0};
        CUdeviceptr m_dMcCells[svo::SVO_LEGACY_LODS]    = {0};
        rhi::gpuBuffer* m_dxMcArgs[svo::SVO_LEGACY_LODS] = {nullptr};
        rhi::gpuBuffer* m_dxMcCells[svo::SVO_LEGACY_LODS] = {nullptr};
        CUexternalMemory m_extMemMcArgs[svo::SVO_LEGACY_LODS] = {nullptr};
        CUexternalMemory m_extMemMcCells[svo::SVO_LEGACY_LODS] = {nullptr};
        
        // For the graph
        CUgraph m_mcScanGraph = nullptr;
        CUgraphExec m_mcScanGraphExec = nullptr;
        CUgraphNode m_mcFindChunksNode = nullptr;
    };

} // namespace compute::render