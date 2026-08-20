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

    // ==========================================================================
    // A REGION OF THE WORLD, IN MACRO-CHUNKS.
    //
    // Inclusive on both bounds, in page-table coordinates -- the same cx/cy/cz a
    // McChunkRequest carries, so a caller that has a chunk already has a region
    // of one. Metres are deliberately not accepted here: the mesher's unit of
    // work IS the macro-chunk, and a world-space box would have to be rounded
    // out to chunk bounds anyway, at a call site that has no business knowing
    // how that rounding goes.
    //
    // A default-constructed region is empty (min > max) and, per contains(),
    // matches nothing -- which is why VoxelRenderExtractionConfig holds this
    // behind an optional rather than relying on a "whole world" sentinel that
    // every caller would have to remember to write.
    // ==========================================================================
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
        // ══ THE CASCADE BANDS, IN LOD0 VOXELS ═══════════════════════════════
        //
        // Cascade l is drawn between lodMinDist[l] and lodMaxDist[l]. The bands
        // abut -- lodMinDist[l] == lodMaxDist[l-1] -- which the cross-fade
        // depends on (see MeshLodBlend) and which is why both tables are
        // written out rather than one being derived at the call site.
        //
        // ⚠️ THE PROGRESSION DOUBLES, BECAUSE THE VOXEL DOES. A cascade's voxel
        // is 2^l LOD0 voxels across, so the distance at which one of its voxels
        // subtends a pixel doubles with it. Any other progression either draws
        // a cascade past the point where its detail is resolvable (wasted
        // vertices, which is what the three-cascade chain did to `Big.scene`)
        // or switches away from it before it has been seen (visible popping
        // with memory left over).
        //
        // ⚠️ AND THE COARSEST BAND HAS NO OUTER EDGE. It used to: LOD2 ran to
        // 2,048 voxels and everything past that fell out of every band, at
        // which point buildDrawLists() had nothing to choose and the geometry
        // simply stopped. With eleven cascades the last one is the world's
        // fallback and must catch everything, so its far plane is effectively
        // infinite. That is what "distant geometry falls back to extremely
        // cheap macro-chunks" means in one number.
        float lodMinDist[svo::SVO_MAX_LODS] = {
            0.0f,      256.0f,     512.0f,    1024.0f,   2048.0f,   4096.0f,
            8192.0f,   16384.0f,   32768.0f,  65536.0f,  131072.0f,
        };
        float lodMaxDist[svo::SVO_MAX_LODS] = {
            256.0f,    512.0f,    1024.0f,    2048.0f,   4096.0f,   8192.0f,
            16384.0f,  32768.0f,  65536.0f,   131072.0f, 1.0e9f,
        };

        /// ══ THE DITHERED LOD CROSS-FADE, IN LOD0 VOXELS ════════════════════
        ///
        /// Half-width of the zone either side of a band edge over which a chunk
        /// is drawn at BOTH cascades and the pixel shader screen-doors between
        /// them. Zero switches hard, which is what this did before it existed.
        ///
        /// 24 voxels against a 256-voxel first band: wide enough that the fade
        /// takes a second or two of walking rather than a frame, narrow enough
        /// that the doubled draw covers a thin shell of the world rather than a
        /// tenth of it. Every chunk in the zone costs one extra draw and its
        /// coarse block's vertices -- which, being the coarse block, is a few
        /// per cent of the fine one.
        ///
        /// ⚠️ A chunk only fades if BOTH cascades are cached. That is now the
        /// normal case rather than a lucky one, because the bake builds the
        /// coarse world first -- which is the other half of why this shift can
        /// have a cross-fade at all.
        float lodBlendVoxels = 24.0f;

        // Permission, not intent: these say which representations the caller is
        // willing to pay for. Which one is actually built is the AND of these with
        // r_voxelSmoothMesh, and the two are mutually exclusive -- see
        // extractRenderData(). Both default to true so a caller that does not care
        // simply gets whatever the toggle selects.
        bool buildClassicVoxels = true; // Minecraft-style cubes
        bool buildSmoothMesh    = true; // Marching Cubes surface

        // ----------------------------------------------------------------------
        // MESH ONLY THIS REGION.
        //
        // Unset -- the default, and what the editor and the runtime both use --
        // means the whole world, at whatever LOD the distance bands and the VRAM
        // governor between them decide. That is the right default because the
        // smooth mesh is rebuilt from the density pool every frame: there is no
        // per-chunk geometry allocation to preserve, so "re-mesh everything
        // visible" is already the cheap option and a region would only ever
        // subtract from it.
        //
        // Set, it restricts the request list to chunks inside the region, and it
        // exists for the cases where that subtraction is the point:
        //
        //   - measuring what one chunk costs, in isolation, without the rest of
        //     the world's geometry in the pool confusing the figure;
        //   - meshing a region at a fixed LOD for something that is not the
        //     camera -- a collision proxy, a thumbnail, an export;
        //   - bisecting a meshing artefact down to the chunk that produces it.
        //
        // WHAT IT DOES NOT DO, and must not be used for: it is not an
        // incremental-update mechanism. Restricting extraction to an edited
        // region does not leave the rest of the world's geometry standing --
        // extractSmoothMesh() re-packs the shared vertex pool from scratch every
        // frame, so a region-restricted frame draws THAT REGION AND NOTHING ELSE.
        // Making it incremental means giving each chunk a stable sub-allocation
        // in the pool, which is a different design; see the note in
        // extractSmoothMesh().
        // ----------------------------------------------------------------------
        std::optional<ChunkRegion> region;
    };

    class VoxelRenderManager {
    public:
        // maxShellVoxels and maxMcCells are INDEPENDENT budgets:
        //   maxShellVoxels sizes the classic-cube instance buffers only.
        //   maxMcCells sizes the Marching Cubes cell buffer, per LOD.
        // Do not derive one from the other: a shell voxel costs 8 bytes, while an MC
        // cell costs 8 bytes plus whatever geometry it turns out to produce.
        //
        // maxTotalSmoothVertices is the GLOBAL smooth-geometry budget, shared by
        // every LOD instead of reserved per LOD. The old scheme gave each LOD its
        // own worst case (maxMcCells * 15 vertices), so the vertex buffers alone
        // cost SVO_MAX_LODS * maxMcCells * 15 * 64 B -- ~190 MiB at the defaults,
        // and linear in a cell budget the near field wants to raise. Here the
        // buffers are sized once and VramBudgetManager decides each frame which
        // chunks may spend from them, coarsening distant chunks when the scene asks
        // for more than the pool holds. 0 selects the default of maxMcCells * 15,
        // i.e. one LOD's former allocation for the whole world.
        //
        // cacheBudget and initialRenderMode are taken HERE rather than pushed in
        // afterwards for one reason: together they decide which geometry-cache
        // pool is allocated and how large it is, and setting them after the fact
        // means allocating half a gigabyte at the defaults and immediately
        // freeing it. The editor reads both -- the budget from the engine config
        // file, the mode from the scene -- before this is called.
        bool initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells, uint32_t maxTotalSmoothVertices = 0,
                        const core::VoxelMemoryBudget& cacheBudget = {},
                        core::VoxelRenderMode initialRenderMode = core::VoxelRenderMode::SmoothMesh);
        void destroy();

        /**
         * @brief THE NUKE, render side: every buffer DX12 can draw from is
         *        zeroed and every count the draw pass reads is set to 0.
         *
         * The SVO half of the wipe (SvoManager::clearAll) removes the density.
         * This removes what was already extracted FROM that density and is still
         * sitting in buffers the command list will read: the indirect argument
         * blocks for both frame slots, the shell and tile instance data, the
         * shared smooth vertex/index pool, and the CPU-side mesh counts the
         * draw pass consults through hasSmoothMesh().
         *
         * BOTH FRAME SLOTS, not just the current one. The extraction path only
         * ever resets the slot it is about to write, on the sound assumption
         * that the other one is being drawn from and will be reset in its turn.
         * A wipe cannot make that assumption -- the whole point is that no
         * further extraction may resurrect what was cleared -- so a slot left
         * alone here is one full frame of ghost instances.
         *
         * It also drops the candidate-chunk cache. That cache is keyed on the
         * page table's version and the page table is about to be emptied, so
         * keeping it would have the next frame mesh a list of chunks that no
         * longer have pages behind them.
         *
         * SYNCHRONISATION IS THE CALLER'S -- see SvoManager::clearAll().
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

        // ── SCREEN-SPACE PAGE VISIBILITY ──────────────────────────────────────
        //
        // A relay, and deliberately nothing more. PageIdFeedbackPass reads which
        // macro-chunks were on screen; DensityArena wants that as eviction heat.
        // Neither has any business knowing the other exists -- the pass is a
        // D3D12 compute dispatch and the arena is device-free bookkeeping that a
        // headless test drives -- and this is the one object both sides already
        // hold a pointer to.
        //
        // The same shape as RockModifierSystem's chunks-changed callback, for the
        // same reason: the wiring belongs to whoever owns both ends, which is
        // SimulationEngine.

        /// @param macroIds every tile's answer, INCLUDING UINT32_MAX for tiles
        ///        that saw sky or geometry outside the grid. Not filtered here:
        ///        the sink knows which ids it is holding and this does not.
        using PageVisibilityFn = std::function<void(const uint32_t* macroIds, uint32_t count)>;

        void setPageVisibilitySink(PageVisibilityFn fn) { m_onPageVisibility = std::move(fn); }

        /// Whether anything is listening. The feedback pass gates on this, so a
        /// build with no pager pays neither the dispatch nor the readback.
        bool wantsPageVisibility() const { return static_cast<bool>(m_onPageVisibility); }

        void submitPageVisibility(const uint32_t* macroIds, uint32_t count) const {
            if (m_onPageVisibility) m_onPageVisibility(macroIds, count);
        }

        /**
         * @brief True when the voxel surface is represented by the Marching Cubes
         *        mesh rather than by shell cubes.
         *
         * The single source of truth for the choice. The draw pass must consult
         * this rather than keep its own copy: the mode gates extraction, so a
         * pass that disagreed with it would draw a representation nothing filled
         * in, or two representations of the same surface at once.
         */
        bool isSmoothMeshEnabled() const { return m_renderMode == core::VoxelRenderMode::SmoothMesh; }

        core::VoxelRenderMode renderMode() const { return m_renderMode; }

        /**
         * @brief Switches which representation is extracted and drawn.
         *
         * A no-op when the mode is unchanged. When it does change, the
         * representation being LEFT is cleared immediately rather than being
         * left to expire: see the .cpp. Safe to call every frame, which is what
         * lets it be driven straight from the authored scene settings.
         *
         * @param stream Where the clearing memsets are issued. They are ordered
         *               against the extraction that follows on the same stream,
         *               so no explicit fence is needed at the call site.
         */
        void setRenderMode(core::VoxelRenderMode mode, CUstream stream);


        // ── THE PERSISTENT GEOMETRY CACHE (r_voxelCachedGeometry) ─────────────
        //
        // Off by default, and while it is off this class behaves exactly as it
        // always has: nothing is allocated, nothing is baked, and the per-frame
        // extraction above is the only thing that produces geometry.
        //
        // Turned on, the cache and its bake pipeline come up alongside the
        // per-frame path rather than replacing it. BOTH run: the cost is one
        // extra pool and the bake's own stream, and the benefit is that the two
        // representations can be compared on the same frame instead of across a
        // rebuild. Deleting the per-frame path is a later step and wants that
        // comparison to have happened first.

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
         * The two must come from the SAME fence the draw is ordered against, or
         * a block is recycled while a submitted command list still names it.
         * The editor passes the sim fence's signal/wait pair, which is the fence
         * bracketing the shared buffers this class writes.
         */
        void updateGeometryCache(uint64_t frameFenceValue, uint64_t completedFenceValue);

        /// Marks a chunk's cached geometry out of date. Safe every frame of a
        /// drag -- coalescing is the bake pipeline's rule 2.
        void invalidateCachedChunk(int32_t cx, int32_t cy, int32_t cz);

        /// The footprint of one edit, straight from RockModifierSystem's
        /// chunks-changed callback. Each entry expands by the dependency halo
        /// inside the bake, so this must be the chunks that CHANGED, not the
        /// chunks whose meshes are now wrong.
        void invalidateCachedChunks(const std::vector<svo::ChunkRef>& chunks);

        void invalidateAllCached();

        const VoxelMeshCache* geometryCache() const { return m_cacheEnabled ? &m_meshCache : nullptr; }
        const svo::VoxelBakeStats& bakeStats() const { return m_bakePipeline.stats(); }

        /// How LOD @p lod's mesh command buffer is grouped this frame, and the
        /// band edges the dither fades across. Resolved during
        /// extractRenderData(), from the same camera and the same bands the
        /// draw lists were built with -- reading them again in the pass is how
        /// a fade ends up one frame behind the geometry it is fading.
        MeshLodBlend meshLodBlend(uint32_t lod) const {
            return lod < svo::SVO_MAX_LODS ? m_meshLodBlend[lod] : MeshLodBlend{};
        }

        // ══════════════════ THE VIEWPORT DEBUG VIEW ══════════════════
        //
        // Rule 5. Colours every drawn chunk by WHY it is being drawn at the
        // cascade it is being drawn at: green for the detail the bands asked
        // for, blue for a region that is still live CSG, and a yellow-to-red
        // ramp for a rule-4 fallback, reddening with how coarse the substitute
        // is.
        //
        // ⚠️ IT COSTS TWO EXTRA ExecuteIndirects PER CASCADE AND NOTHING
        // ELSE. The three classes are already a partition of the solid group
        // (MeshLodBlend), so turning the view on splits one call into three with
        // the same PSO, the same state and the same commands; turning it off
        // issues the single call it always did. No second pass, no second PSO,
        // and no per-chunk root constant.

        /// 0 is off. Non-zero is a core::VoxelMeshDebugMode.
        void setMeshDebugMode(uint32_t mode) { m_meshDebugMode = mode; }
        uint32_t meshDebugMode() const { return m_meshDebugMode; }

        /// The layer registry the debug view classifies against. Borrowed;
        /// null means every draw is labelled procedural, which is the truth for
        /// a world with no layers.
        void setVoxelLayers(const svo::VoxelLayerRegistry* layers) { m_voxelLayers = layers; }

        /// What the last draw-list build resolved -- exact, fallback and hole
        /// counts. The instrument rule 4 is read through.
        const VoxelMeshCache::DrawResolution& drawResolution() const {
            return m_meshCache.drawResolution();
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

        /// The same question for the Marching Cubes mesh, and it decides two
        /// things rather than one: whether IndirectVoxelPass draws the cached
        /// triangles, AND whether extractRenderData bothers running the
        /// per-frame re-mesh at all. Both read it in the same frame, after
        /// buildCachedMeshCommands() has filled the counts, so the picture and
        /// the work that produced it can never disagree.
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

        // ── POOL SIZING: EXCLUSIVE, AND LIVE ─────────────────────────────────
        //
        // ONE CACHE POOL AT A TIME. The cache holds the representation the frame
        // is DRAWN from and nothing else. Holding both cost 480 MiB of triangles
        // in a session that renders cubes, or 32 MiB of instances in one that
        // never does -- and the mesh half of that is large enough to be the
        // reason a big edit has nowhere left to allocate.
        //
        // Which pool exists therefore follows m_renderMode, and the mode, the
        // cache budget and the smooth-pool budget can all change while the
        // engine is running. NONE of them is applied where it is set: a rebuild
        // destroys DX12 buffers CUDA has imported and a command list may still
        // name, so it is DEFERRED to the top of updateGeometryCache(), the one
        // point in the frame with a fence pair in hand.
        //
        // ⚠️ THE SMOOTH POOL IS NOT THE CACHE. It is the per-frame Marching
        // Cubes pool a SmoothMesh scene is drawn from, it is rebuilt separately,
        // and it is the number a large sphere runs out of. See
        // core::VoxelMemoryBudget.

        /// The pool sizes to use, in MiB. Safe before initialize() -- the values
        /// are simply what the first bring-up uses -- and safe after, where each
        /// changed field schedules only its own pool's rebuild.
        ///
        /// A CACHE rebuild DROPS EVERY CACHED CHUNK; the bake re-fills it from
        /// the page table over the following frames. That is the developer's
        /// decision from shift 6, recorded in SESSION_HANDOFF §4: resize by
        /// re-allocating, with no data migration between pools.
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
        uint32_t getCachedMeshPoolVertices() const { return m_meshCache.poolVertices(); }

        // --- NEW METHODS FOR TILES AND THE HEIGHTMAP ---
        uint32_t getTileSrvIndex() const { return m_tileSrvIdx[m_frameSlot].index; }
        uint32_t getHeightmapSrvIndex() const { return m_svo ? m_svo->getGlobalHeightmapSrv() : 0; }
		float getHeightmapScale() const { return m_svo ? m_svo->getGlobalHeightScale() : 0.0f; }
        const D3D12_INDEX_BUFFER_VIEW* getPatchIndexBufferView() const { return &m_patchIbView; }

        inline svo::SvoWorldConfig getWorldConfig() const { 
            return m_svo ? m_svo->getWorldConfig() : svo::SvoWorldConfig{}; 
        }

        DirectX::XMMATRIX getWorldMatrix(uint32_t lod = 0) const;

        // ── NEW METHODS FOR THE SMOOTH MESH (DX12) ───────────────────────────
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
        VoxelMeshCache        m_meshCache;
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

        /// Held for the rebuild. initialize() is handed both and the cache can
        /// be torn down and stood back up long afterwards, so keeping them is
        /// what makes the rebuild callable from a frame rather than only from
        /// the bring-up path.
        rhi::graphicsDevice*           m_device    = nullptr;
        renderer::renderTargetManager* m_rtManager = nullptr;

        /// Pool sizes for the CURRENT render mode, in elements. Exactly one of
        /// the two is non-zero -- that is the whole of the exclusivity rule, in
        /// the one place it is decided.
        void cachePoolSizes(uint32_t& vertices, uint32_t& shellInstances) const;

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

        /// Hands m_maxSmoothVertices to VramBudgetManager and logs it. Called
        /// at bring-up and again after every smooth-pool rebuild, because a
        /// governor still holding the old ceiling would grant vertices the pool
        /// no longer has.
        void configureSmoothBudget();

        /// Re-allocates the smooth vertex/index pools at the budgeted size.
        /// Serviced from updateGeometryCache() for the same reason the cache's
        /// rebuild is.
        void rebuildSmoothPool();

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

        // THE PER-FRAME CUBES EXTRACTION IS GONE.
        //
        // Two mechanisms used to live here: a CUDA graph of
        // memset -> find_active_chunks -> mark -> scan -> pack for LOD2, and
        // extract_shell_voxels_lod_kernel for LOD0/LOD1, writing into
        // double-buffered shell instance and indirect-argument buffers. Both ran
        // over the whole visible world every frame, and both read the density
        // pool directly -- which is what made freeing that density impossible
        // (design.md R2).
        //
        // The Cubes representation is now baked per chunk into VoxelMeshCache's
        // shell pool and drawn with one ExecuteIndirect per LOD over
        // m_dxShellCmds. mark/scan/pack survive as kernels and are what the bake
        // calls; find_active_chunks and extract_shell_voxels_lod are deleted
        // outright, along with the graph that drove them.

        bool m_dataReady = false;

        /// Installed by SimulationEngine when a pager exists. See
        /// setPageVisibilitySink().
        PageVisibilityFn m_onPageVisibility;

        svo::MeshBuilder* m_meshBuilder = nullptr; // [NEW] Reference to the global mesher
        // ══ THE PER-FRAME PATH IS LEGACY-CASCADE ONLY, AND ALWAYS WAS ══════
        //
        // Everything from here to m_dxMcCells belongs to extractSmoothMesh(),
        // which reads the shared page table and the parallel per-chunk mip
        // pools at 32/16/8. It has no notion of a coarse GROUP, so it cannot
        // draw cascade 3 and deeper at all -- those exist only as groups.
        //
        // Sized by SVO_LEGACY_LODS rather than SVO_MAX_LODS for that reason and
        // for one more: m_dxMcCells is maxMcCells * 8 bytes PER ENTRY, so
        // eleven of them would spend VRAM on eight cascades this path can never
        // fill. buildChunkRequests() clamps a chunk's band to the coarsest
        // legacy cascade to match.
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
	    /// promoted to 3D voxels AND borders a column that has not. Those are the
	    /// columns whose 3D surface meets a 2.5D fallback tile, and they are
	    /// pinned to LOD0 -- see buildChunkRequests(). Rebuilt alongside
	    /// m_candidateChunks and cached against the same table version, because
	    /// it is derived from exactly the same scan.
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