/**
 * @file voxelMeshCache.h
 * @brief The persistent, chunk-granular store of baked Marching Cubes geometry.
 *
 * The thing that replaces "re-pack the vertex pool from scratch every frame".
 * One DX12 buffer, shared with CUDA, sub-allocated per (macro-chunk, LOD) by
 * MeshBlockAllocator; a record table saying where each chunk's geometry lives;
 * and a deferred-free queue that keeps the renderer from ever reading a block
 * that has been handed back.
 *
 * THE ONE SAFETY RULE
 *
 *   No block a submitted command list can reference is ever written.
 *
 * Everything else follows from it. A bake writes into a FRESHLY ALLOCATED block
 * and calls publish(), which swaps the record and pushes the previous blocks
 * onto the deferred-free queue stamped with the frame fence value current at
 * that moment. retire() returns them to the allocator once D3D12 reports that
 * fence complete. The pool is therefore append-only as far as the renderer is
 * concerned, which is why it needs no double-buffering and no resource barriers
 * -- and why the cross-API synchronisation reduces to publishing at a frame
 * boundary.
 *
 * NO INDEX BUFFER, and its absence is deliberate. mc_shell_generate_kernel used
 * to write out_indices[i] = i -- identity indices over an unwelded triangle
 * soup, costing 4 bytes for every 60-byte vertex and buying nothing. Blocks are
 * drawn non-indexed with StartVertexLocation, which is also what makes a block
 * relocatable by a plain device-to-device copy: vertex positions are in LOD-grid
 * space and carry no reference to their own offset.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/memory/meshBlockAllocator.h"
#include "compute/memory/meshBudget.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoManager.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuResource.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo { class VoxelLayerRegistry; }

namespace compute::render {

    /// Where a chunk stands with respect to its cached geometry.
    enum class ChunkMeshState : uint8_t {
        Empty,     ///< Nothing cached and nothing in flight.
        Baking,    ///< A job is producing geometry; nothing to draw yet.
        Resident,  ///< Cached geometry is current.
        Stale      ///< Cached geometry is out of date but STILL DRAWN until the
                   ///< replacement lands. Drawing one frame of slightly old
                   ///< surface beats drawing a hole.
    };

    /// One chunk's cached geometry, at every LOD that has any.
    ///
    /// TWO REPRESENTATIONS, ONE RECORD. `lod` is the Marching Cubes mesh and
    /// `shell` is the Cubes instance list, and they live in the same record on
    /// purpose (design.md R2): they are produced by the same bake, published
    /// against the same fence and dropped by the same eviction. Two record
    /// tables would let a chunk hold a mesh at a generation its shell no longer
    /// matches, which is the desync clearInactiveRepresentation() used to paper
    /// over.
    ///
    /// In a running engine only ONE of the two arrays is ever populated, because
    /// only one pool is allocated (see initialize()). The record keeps room for
    /// both anyway: it costs six pointers-worth of struct, it is what makes a
    /// mode switch a reallocation rather than a schema change, and the tests
    /// that compare the representations against each other populate both.
    struct ChunkMeshRecord {
        uint32_t macroIdx = 0;
        memory::MeshBlockAlloc lod[svo::SVO_MAX_LODS];
        memory::MeshBlockAlloc shell[svo::SVO_MAX_LODS];

        /// Bit l set means the block at cascade l was meshed from a COARSER
        /// parent's density because this chunk's own was not resident -- a
        /// rule-4 plug (mc.cu's fallback sampler).
        ///
        /// ⚠️ A PROPERTY OF THE MESH, NOT OF THE DRAW. The substitution happened
        /// at bake time, inside the marching cubes, and the vertices it produced
        /// are confined to this chunk's own cells. Nothing downstream may treat
        /// this as licence to draw a different block: the geometry is already
        /// the right size and in the right place, it is merely blockier than it
        /// would have been. The flag exists so the debug view can SAY so.
        uint16_t fallbackMask = 0;

        ChunkMeshState state      = ChunkMeshState::Empty;
        uint64_t       generation = 0;  ///< Bake generation these blocks came from.
        uint32_t       cx = 0, cy = 0, cz = 0;

        bool hasGeometry() const {
            for (const auto& block : lod)   if (block.valid()) return true;
            for (const auto& block : shell) if (block.valid()) return true;
            return false;
        }
    };

    /// What a bake job fills in and hands to publish(). Separate from the record
    /// so a job that turns out to be stale can be thrown away without ever having
    /// touched the table.
    struct PendingChunkMesh {
        uint32_t macroIdx   = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint64_t generation = 0;
        memory::MeshBlockAlloc lod[svo::SVO_MAX_LODS];
        memory::MeshBlockAlloc shell[svo::SVO_MAX_LODS];

        /// ══ WHICH LODS THIS PUBLICATION SPEAKS FOR ═══════════════════════════
        ///
        /// A bake job used to be "a chunk", producing all three LODs together,
        /// and publish() could therefore replace the record wholesale. Since the
        /// coarse-first scheduler (voxelBakePipeline.h) a job is "a chunk AT ONE
        /// LOD", so a publication carries one bit and must leave the other two
        /// LODs' blocks exactly where they are.
        ///
        /// ⚠️ WITHOUT THE MASK THE SCHEDULER IS WORSE THAN USELESS. The LOD1
        /// pass would land on a record holding a LOD2 block, blank it, and the
        /// coarse world the LOD2 pass had just finished building would be
        /// dismantled chunk by chunk as the finer passes swept over it -- the
        /// exact holes the ordering exists to close, arriving in a different
        /// order.
        ///
        /// Defaults to every LOD, which is what a whole-chunk publication means
        /// and is what the tests that build one by hand expect.
        ///
        /// ⚠️ uint16_t, AND IT WAS A uint8_t. `(1u << 11) - 1` does not fit in a
        /// byte: the default truncated to 0xFF, so a whole-chunk publication
        /// silently dropped cascades 8, 9 and 10 -- which presents as the far
        /// field never gaining geometry, with the bake counters saying it did.
        uint16_t lodMask = static_cast<uint16_t>((1u << svo::SVO_MAX_LODS) - 1u);

        /// Bit l set means cascade l's block was meshed through the fallback
        /// sampler -- this chunk's density was missing and a coarser parent's
        /// was read instead. See ChunkMeshRecord::fallbackMask.
        uint16_t fallbackMask = 0;
    };

    /// One `DrawInstanced` worth of work, resolved from a record.
    struct MeshDrawItem {
        uint32_t vertexCount = 0;
        uint32_t firstVertex = 0;
    };

    /// How one LOD's command buffer is divided, and the two band edges the
    /// dither fades across. Everything the draw pass needs in order to issue the
    /// three groups; see VoxelMeshCache::drawSolidCount() for what they are.
    ///
    /// The distances are in WORLD UNITS, converted once by whoever owns the
    /// world scale -- the cache thinks in LOD0 voxels and the shader thinks in
    /// view depth, and putting the multiply anywhere else means two places that
    /// have to agree about it.
    struct MeshLodBlend {
        uint32_t solidCount   = 0;
        uint32_t fadeOutCount = 0;
        uint32_t fadeInCount  = 0;

        // ══════════════════ THE SOLID GROUP'S THREE LABEL RUNS ══════════════════
        //
        // solidCount spans all three; these say where the seams are, in the
        // order [PROCEDURAL | LAYER | FALLBACK].
        //
        // ⚠️ LABELS, NOT DECISIONS. Which block covers which volume is decided
        // exactly as it was before this shift and is not a function of these --
        // they only reorder commands WITHIN one group so the debug view can
        // address each kind as a range instead of per draw. With the view off
        // the pass issues the whole solid group as one ExecuteIndirect and never
        // reads them.
        uint32_t proceduralCount = 0;
        uint32_t layerCount      = 0;
        uint32_t fallbackCount   = 0;

        /// Where this LOD hands over to the next coarser one. Used by the
        /// FADING OUT group, which is this LOD losing pixels across it.
        float fadeOutBoundary = 0.0f;

        /// Where the next FINER LOD hands over to this one -- the same number,
        /// read from the other side. Used by the FADING IN group.
        float fadeInBoundary = 0.0f;

        /// Half-width of the fade zone. Zero means no group ever clips.
        float halfWidth = 0.0f;
    };

    /// The Cubes equivalent: 36 vertices per instance, `instanceCount` cubes,
    /// starting at `firstInstance` in the shell pool. `firstInstance` is what
    /// the shader's `chunkId` push constant carries -- it indexes the pool as a
    /// StructuredBuffer, so it cannot be folded into StartInstanceLocation
    /// (which does not reach SV_InstanceID).
    struct ShellDrawItem {
        uint32_t instanceCount = 0;
        uint32_t firstInstance = 0;
    };

    class VoxelMeshCache {
    public:
        /// Bytes per vertex (renderer::vertex / McVertex).
        static constexpr uint32_t kVertexStride = 60;

        /// Bytes per Cubes instance (core::ShellInstance / ShellInstance in
        /// render.cu). Seven and a half times cheaper than a vertex, which is
        /// why R2 can afford a shell block for every loaded chunk.
        static constexpr uint32_t kShellStride = 8;

        /**
         * @brief Brings up one or both pools. THE ENGINE ASKS FOR EXACTLY ONE.
         *
         * A Marching Cubes vertex is 60 bytes and a Cubes instance is 8, and a
         * session draws one of the two. Caching both meant a world's worth of
         * triangles resident for a user who is looking at cubes, which at the
         * old hardcoded sizes was 480 MiB of VRAM nothing read. So the caller
         * passes a size for the representation it is DRAWING and zero for the
         * other, and switching representations destroys this cache and builds a
         * new one (VoxelRenderManager::rebuildGeometryCache).
         *
         * Both non-zero is still legal and is what the verification tests use:
         * comparing the two representations requires holding both at once.
         * Both zero is refused -- that is a caller mistake, not a mode.
         *
         * @param poolVertices Capacity of the mesh pool, in vertices. See the
         *        sizing note in docs/virtualVoxelPaging/design.md: the measured
         *        cost is ~7,700 vertices per surface chunk at LOD0 and 1.31x
         *        that for all three LODs together, so this number is a
         *        chunk-residency policy expressed in bytes. Zero disables the
         *        mesh representation: acquire() then always refuses and
         *        VoxelBakePipeline skips the whole Marching Cubes stage.
         * @param poolShellInstances Capacity of the Cubes pool, in instances.
         *        Zero disables the Cubes representation entirely -- the cache
         *        then behaves exactly as it did before R2, which is what the
         *        existing mesh-only tests rely on.
         */
        bool initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager, uint32_t poolVertices,
                        uint32_t poolShellInstances = 0);
        void destroy();

        /// True once EITHER pool is up. Not `m_dPool != 0`: a Cubes-only cache
        /// has no vertex pool and is entirely ready.
        bool isReady() const { return m_dPool != 0 || m_dShellPool != 0; }

        // ── Allocation, from the bake pipeline ────────────────────────────────

        /**
         * @brief Reserves a block for @p vertexCount vertices.
         *
         * Does NOT touch the record table -- the caller writes geometry into the
         * returned block and only then calls publish(). An invalid return means
         * the pool is full, which is the governor's cue to evict, not an error.
         */
        memory::MeshBlockAlloc acquire(uint32_t vertexCount);

        /// Same, out of the Cubes pool. Invalid when the pool is full OR when
        /// the cache was initialised without one.
        memory::MeshBlockAlloc acquireShell(uint32_t instanceCount);

        /// Hands a block back that was acquired but never published (a superseded
        /// job, or a partially-allocated one that hit the pool ceiling).
        void discard(const memory::MeshBlockAlloc& block);
        void discardShell(const memory::MeshBlockAlloc& block);

        /**
         * @brief Makes @p pending the chunk's current geometry.
         *
         * The previous blocks go to the deferred-free queue against
         * @p frameFenceValue -- the value D3D12 will have signalled once every
         * command list that could still reference them has retired.
         */
        void publish(const PendingChunkMesh& pending, uint64_t frameFenceValue);

        /// Marks a chunk's geometry out of date without freeing it. It keeps
        /// being drawn until a bake replaces it.
        void markStale(uint32_t macroIdx);

        /// Drops a chunk entirely: blocks to the deferred-free queue, record
        /// erased. What eviction and a world wipe both use.
        void evict(uint32_t macroIdx, uint64_t frameFenceValue);

        /// Drops everything. The caller must have made the GPU idle.
        void clear();

        /// Returns blocks whose fence has passed to the allocator. Call once per
        /// frame with D3D12's completed fence value.
        void retire(uint64_t completedFenceValue);

        // ── Queries ───────────────────────────────────────────────────────────

        const ChunkMeshRecord* find(uint32_t macroIdx) const;
        ChunkMeshState stateOf(uint32_t macroIdx) const;
        size_t residentChunks() const { return m_records.size(); }

        /// The whole record table, for a caller that needs to walk it rather
        /// than look one chunk up -- today, the profiler panel's treemap.
        ///
        /// RULE A -- the frame's visible set, replaced wholesale each call.
        ///
        /// @param macroIds chunk indices ALREADY resolved from the packed PageID
        ///        entries. A coarse entry carries a GROUP index, which is not a
        ///        macro index; resolving that is the caller's job because only it
        ///        knows the grid. See VoxelRenderManager::submitPageVisibility().
        ///
        /// Replaced rather than accumulated: "visible" means THIS frame, so a
        /// union with previous frames would slowly mark the whole world visible
        /// and turn Rule B off without any counter moving.
        void setVisibleChunks(const uint32_t* macroIds, uint32_t count);

        /// Chunks in the last visible set. For the heartbeat and for tests.
        size_t visibleChunkCount() const { return m_visibleChunks.size(); }

        /// Read-only and not stable across a publish(), an evict() or a clear().
        /// Anything holding on to it past the call that got it is holding a
        /// dangling reference into a map the bake mutates every frame; the
        /// panel flattens what it needs into plain structs immediately.
        const std::unordered_map<uint32_t, ChunkMeshRecord>& records() const { return m_records; }

        /**
         * @brief Was @p macroIdx baked at @p generation and found to hold no
         *        geometry at all?
         *
         * ══ WHY "IT BAKED TO NOTHING" HAS TO BE REMEMBERED ═══════════════════
         *
         * publish() erases the record of a chunk that produced no blocks, for a
         * good reason (an empty record per chunk a modifier was ever dragged
         * through is a leak). The consequence only appears with the pager on:
         * "does the cache already have this chunk" is then answered NO for every
         * air and every solid chunk in the world, forever -- and that is the
         * question VoxelRenderManager::primeCacheFromNewDensity() asks about
         * every chunk the arena faults back in.
         *
         * Measured on assets/scenes/Untitled.scene, 5,000 frames: 45,656 LOD0
         * bakes for 653 chunks of geometry, with the backlog pinned around
         * 25,000 chunks and never draining. The arena churns its 8,192 slots,
         * each re-entry announces a chunk with no record, each announcement
         * drags its seven-neighbour halo in behind it, and the pipeline spends
         * its whole throughput re-measuring air. Raising maxInFlightBakes makes
         * that treadmill spin faster, not shorter -- which is why this belongs
         * in the same shift.
         *
         * KEYED ON THE GENERATION, not merely on the index, so it cannot answer
         * for a chunk an edit has changed since: invalidate() bumps the
         * generation, this entry stops matching, and the re-bake happens.
         *
         * 12 bytes per empty chunk ever baked, bounded by the grid -- 3.9 MiB
         * for the editor's 327,680-chunk world, against the ~96 bytes a kept
         * record would cost.
         */
        bool isKnownEmptyAt(uint32_t macroIdx, uint64_t generation) const {
            const auto it = m_emptyChunks.find(macroIdx);
            return it != m_emptyChunks.end() && it->second == generation;
        }

        /// Chunks known to bake to nothing. Diagnostic only -- a large number
        /// here is healthy, it is the world's air and its solid interior.
        size_t knownEmptyChunks() const { return m_emptyChunks.size(); }

        const memory::MeshBlockAllocator::Stats& allocatorStats() const { return m_allocator.stats(); }
        uint32_t poolVertices() const { return m_poolVertices; }
        uint64_t deferredBlocks() const { return m_deferred.size(); }

        // ── Draw side ─────────────────────────────────────────────────────────

        /**
         * @brief Chooses one LOD per cached chunk and groups the draws by it.
         *
         * The finest CACHED LOD the distance bands allow, which is not always the
         * one the bands ask for: a chunk whose LOD0 block was evicted still draws
         * at LOD1 rather than vanishing. That graceful-degradation step is the
         * whole reason LOD selection lives here rather than in the bake pipeline.
         */
        /// Builds BOTH representations' lists in one pass. Each picks its own
        /// LOD by its own blocks: a chunk can legitimately have a LOD0 mesh and
        /// only a LOD1 shell, and forcing them onto one choice would make the
        /// coarsening fallback of whichever lost the tie-break disappear.
        ///
        /// @param blendVoxels HALF-WIDTH of the LOD cross-fade zone, in LOD0
        ///        voxels. Zero -- the default -- is a hard switch at the band
        ///        edge and every chunk appears in exactly one list, which is
        ///        what this did before dithering existed.
        ///
        ///        ══ WHAT A NON-ZERO VALUE COSTS AND BUYS ═══════════════════
        ///
        ///        A chunk within @p blendVoxels of the boundary between its band
        ///        and the next COARSER one is listed at BOTH, so it is drawn
        ///        twice and the pixel shader dithers between them (see
        ///        PSMainMesh in voxel_shell.hlsl). The two draws clip on
        ///        complementary halves of the same Bayer threshold, so together
        ///        they cover every pixel exactly once.
        ///
        ///        ⚠️ THE PAIRING IS ONLY COMPLETE IF BOTH BLOCKS EXIST. A chunk
        ///        whose coarse block was never baked or has been dropped by the
        ///        governor is emitted ONCE, unfaded, because a fade against
        ///        nothing is a chunk that thins out into a hole as the camera
        ///        pulls back -- strictly worse than the pop it is hiding.
        /**
         * @brief What the coarse cascades cover, so the list build can descend
         *        a hierarchy instead of choosing per chunk.
         *
         * ══ WHY THE DRAW SIDE CANNOT STAY PER-CHUNK ═════════════════════════
         *
         * Under the uniform-page migration a LOD1 block covers a 2x2x2 chunk
         * group and a LOD2 block a 4x4x4 one, and it lives on the group's ANCHOR
         * chunk's record. The old rule -- every record picks one LOD by its own
         * distance and draws its own block -- then produces both failure modes
         * at once, and neither is subtle:
         *
         *   HOLES     an anchor near enough to want LOD0 draws its LOD0 block,
         *             so its group's LOD1 block is never issued -- and the other
         *             seven chunks of that group have no LOD1 block of their own
         *             to fall back to. Seven eighths of a group, drawing nothing.
         *
         *   DOUBLES   an anchor far enough to want LOD1 draws the group block,
         *             which covers all eight chunks -- while a nearer chunk of
         *             the same group draws its own LOD0 block over the top.
         *             Two runs of Marching Cubes over the same volume at two
         *             scales is z-fighting across every surface in the overlap.
         *
         * So the choice has to be made per REGION, top down: a group draws at
         * cascade l exactly when nothing inside it both wants and can be drawn
         * finer, and otherwise the region is subdivided. That is a partition by
         * construction -- every chunk's volume is covered exactly once -- which
         * is the property the per-chunk rule used to get for free by having one
         * block per chunk per cascade.
         *
         * All-false (the default) is the PRE-MIGRATION engine: every cascade is
         * per chunk, the descent collapses to the old first-band-wins choice,
         * and the emitted lists are identical to what they were.
         */
        struct CoarseDrawGrid {
            /// The chunk grid, for the chunk->group arithmetic.
            uint32_t gridX = 0, gridY = 0, gridZ = 0;

            /// Optional, and ONLY the debug view's LABELLING reads it: which
            /// regions are a baked layer's and which are still live CSG. Null
            /// means "do not classify", and every draw is labelled procedural --
            /// which is the truth for a world with no layers in it.
            ///
            /// ⚠️ IT MUST NOT REACH THE DESCENT. A coverage source that decided
            /// anything would make the picture depend on the layer registry, and
            /// a layer removed mid-frame would move geometry rather than merely
            /// re-colour it.
            const svo::VoxelLayerRegistry* layers = nullptr;

            /// Whether each cascade's blocks cover a GROUP rather than a chunk.
            /// Index 0 is always false: LOD0 is the fine cascade.
            bool coarse[svo::SVO_MAX_LODS] = {};

            bool any() const {
                for (bool c : coarse) if (c) return true;
                return false;
            }
        };

        void buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                            const float* lodMinDist, const float* lodMaxDist,
                            float blendVoxels = 0.0f,
                            const CoarseDrawGrid& coarseGrid = {});

        // ══ THE THREE GROUPS INSIDE ONE LOD'S MESH DRAW LIST ═══════════════════
        //
        // A LOD's list is ordered [SOLID | FADING OUT | FADING IN] and the two
        // counts below say where the seams are. The draw pass issues one
        // ExecuteIndirect per group over the same command buffer at three
        // offsets, with the push constants that tell PSMainMesh which side of
        // the dither it is on -- or that it is on neither and must not clip.
        //
        // ⚠️ WHY THE GROUPING AND NOT A DISTANCE TEST IN THE SHADER. The obvious
        // design derives the fade from the pixel's own distance and the band
        // table, needing no grouping at all. It is wrong, and the way it is
        // wrong is a hole: buildDrawLists() deliberately breaks the distance-to-
        // LOD mapping whenever a chunk's block for the band it is in was never
        // baked or has been dropped (see the coarsening fallback below). Such a
        // chunk is drawn at a LOD its distance does not imply, a
        // distance-derived fade clips it to nothing, and it disappears --
        // precisely the case the fallback exists to rescue.
        //
        // Grouping states the fade as what it actually is: a property of a PAIR
        // of draws that were emitted together, not of a distance.
        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_drawLists[lod]; }

        /// Items at the head of drawList(@p lod) that are drawn unclipped.
        uint32_t drawSolidCount(uint32_t lod) const { return m_drawSolid[lod]; }

        /// Items after those that are the FINE half of a cross-fade: this LOD is
        /// what the chunk is leaving, so it thins out as the camera pulls back.
        uint32_t drawFadeOutCount(uint32_t lod) const { return m_drawFadeOut[lod]; }

        /// ...and the rest are the COARSE half, thickening in on exactly the
        /// pixels the fine half gave up.
        uint32_t drawFadeInCount(uint32_t lod) const {
            return static_cast<uint32_t>(m_drawLists[lod].size()) - m_drawSolid[lod] - m_drawFadeOut[lod];
        }

        // ⚠️ THE SOLID GROUP'S LABEL RUNS. See MeshLodBlend: [PROCEDURAL |
        // LAYER | FALLBACK], summing to drawSolidCount(). Reordering only --
        // which block covers which volume is not a function of these.
        uint32_t drawProceduralCount(uint32_t lod) const { return m_drawProcedural[lod]; }
        uint32_t drawLayerCount(uint32_t lod) const { return m_drawLayer[lod]; }
        uint32_t drawFallbackCount(uint32_t lod) const { return m_drawFallback[lod]; }

        /// What the last build resolved, as pure observation.
        ///
        /// ⚠️ NOTHING HERE FEEDS BACK INTO THE SELECTION, and that is the whole
        /// difference from the design this replaced. An earlier attempt let the
        /// draw side react to a missing block by holding the region at its
        /// coarse parent, which draws one parent mesh over the volume of eight
        /// children -- so seven resident children z-fight with it -- and, worse,
        /// suppressed the fine requests that would have refined the region.
        /// Measured on `Big_Vox.scene`: the picture stalled at 29 chunks and 4
        /// draw commands and never recovered. The substitution belongs in the
        /// MESHER, where a plug can be confined to the missing child's own
        /// cells; see mc.cu's fallback sampler.
        struct DrawResolution {
            uint32_t exactUnits    = 0;   ///< drawn at the cascade the bands asked for
            uint32_t coarserUnits  = 0;   ///< drawn coarser, because no finer block exists
            uint32_t plugUnits     = 0;   ///< ...whose mesh is a mesher-level plug

            /// Units in a band that selected no block at all.
            ///
            /// ⚠️ A HOLE. It draws no pixel, raises no error and reports no
            /// PageID sample, so it appears in no other counter in the engine.
            uint32_t holeUnits     = 0;
        };
        const DrawResolution& drawResolution() const { return m_drawResolution; }


        uint32_t drawnVertices(uint32_t lod) const { return m_drawnVertices[lod]; }

        const std::vector<ShellDrawItem>& shellDrawList(uint32_t lod) const { return m_shellDrawLists[lod]; }
        uint32_t drawnInstances(uint32_t lod) const { return m_drawnInstances[lod]; }

        // ── The VRAM governor ─────────────────────────────────────────────────

        /**
         * @brief Demotes distant chunks and evicts until the budget is met.
         *
         * Call once per frame, after retire() and before the frame's bakes ask
         * for blocks: the whole point is that acquire() finds room, and room
         * freed after it has already failed is a hole on screen for a frame.
         *
         * CAMERA AND RINGS ARE BOTH IN LOD0 VOXELS, matching buildDrawLists()
         * rather than the authored metres. One convention through this class,
         * converted once by whoever owns the world scale -- the alternative is
         * this file knowing about SvoWorldConfig for one multiply.
         *
         * @param frameFenceValue Same contract as evict(): the value D3D12 will
         *        have signalled once every command list that could reference the
         *        released blocks has retired. Blocks go to the deferred queue,
         *        never straight back to the allocator.
         *
         * @return What was done, for the statistics readout. `withinBudget`
         *         false means the budget is smaller than the coarsest geometry
         *         of the resident set and cannot be met.
         */
        memory::MeshBudgetPlan enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                             const memory::MeshBudgetRings& rings,
                                             uint64_t frameFenceValue);

        /// Vertices currently held by published records. Not the allocator's
        /// used count, which also includes blocks that are acquired but not yet
        /// published and blocks awaiting their fence -- neither of which the
        /// governor may drop.
        uint64_t residentVertices() const;

        // ── Resources ─────────────────────────────────────────────────────────

        CUdeviceptr devicePool() const { return m_dPool; }
        rhi::gpuBuffer* dxPool() const { return m_dxPool; }

        CUdeviceptr deviceShellPool() const { return m_dShellPool; }
        rhi::gpuBuffer* dxShellPool() const { return m_dxShellPool; }
        uint32_t shellPoolInstances() const { return m_shellPoolInstances; }
        const memory::MeshBlockAllocator::Stats& shellAllocatorStats() const { return m_shellAllocator.stats(); }

        /// Device address of a block, for a kernel writing into it.
        CUdeviceptr blockAddress(const memory::MeshBlockAlloc& block) const {
            return m_dPool + static_cast<size_t>(block.firstVertex) * kVertexStride;
        }

        CUdeviceptr shellBlockAddress(const memory::MeshBlockAlloc& block) const {
            return m_dShellPool + static_cast<size_t>(block.firstVertex) * kShellStride;
        }

    private:
        /// Which pool a deferred block came from. Without the tag, a shell block
        /// would be returned to the vertex allocator's free list and handed out
        /// as vertices -- an overlap the allocator cannot detect because both
        /// pools use the same offset space.
        struct DeferredFree {
            memory::MeshBlockAlloc block;
            uint64_t fenceValue;
            bool     shell;
        };

        /// The pools' names in the render target manager. Named constants
        /// because destroy() has to hand back exactly what initialize() asked
        /// for, and a typo between the two would silently leak a pool.
        static constexpr const char* kPoolName      = "VoxelMeshCachePool";
        static constexpr const char* kShellPoolName = "VoxelShellCachePool";

        CudaManager* m_cuda = nullptr;

        /// Held from initialize() so destroy() can release the pools rather
        /// than merely forgetting them. See the note there.
        renderer::renderTargetManager* m_rtManager = nullptr;

        rhi::gpuBuffer*  m_dxPool  = nullptr;
        CUdeviceptr      m_dPool   = 0;
        CUexternalMemory m_extMem  = nullptr;
        uint32_t         m_poolVertices = 0;

        rhi::gpuBuffer*  m_dxShellPool = nullptr;
        CUdeviceptr      m_dShellPool  = 0;
        CUexternalMemory m_shellExtMem = nullptr;
        uint32_t         m_shellPoolInstances = 0;

        memory::MeshBlockAllocator m_allocator;
        memory::MeshBlockAllocator m_shellAllocator;

        std::unordered_map<uint32_t, ChunkMeshRecord> m_records;

        /// macroIdx -> the generation at which it baked to nothing. See
        /// isKnownEmptyAt(). Deliberately NOT a record in m_records: everything
        /// that walks that map -- the draw lists, the treemap, residentChunks()
        /// -- would then have to filter out entries with no blocks, and one that
        /// forgot would draw a zero-vertex command per air chunk in the world.
        std::unordered_map<uint32_t, uint64_t> m_emptyChunks;
        std::vector<DeferredFree> m_deferred;

        std::vector<MeshDrawItem> m_drawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnVertices[svo::SVO_MAX_LODS] = {0};

        /// Group boundaries inside m_drawLists -- see drawSolidCount().
        uint32_t m_drawSolid[svo::SVO_MAX_LODS]      = {0};
        uint32_t m_drawFadeOut[svo::SVO_MAX_LODS]    = {0};
        uint32_t m_drawProcedural[svo::SVO_MAX_LODS] = {0};
        uint32_t m_drawLayer[svo::SVO_MAX_LODS]      = {0};
        uint32_t m_drawFallback[svo::SVO_MAX_LODS]   = {0};

        DrawResolution m_drawResolution;


        /// Scratch for the two fading groups while the solid one is being filled
        /// in place. Members so a frame's list build does not allocate.
        std::vector<MeshDrawItem> m_fadeOut[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_fadeIn[svo::SVO_MAX_LODS];

        /// Staging for the two trailing LABEL runs of the solid group. The
        /// leading one (procedural) goes straight into m_drawLists.
        std::vector<MeshDrawItem> m_layerRun[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_fallbackRun[svo::SVO_MAX_LODS];

        std::vector<ShellDrawItem> m_shellDrawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnInstances[svo::SVO_MAX_LODS] = {0};

        // ══ THE COARSE DESCENT'S PER-FRAME SCRATCH ═══════════════════════════
        //
        // Members so a frame's list build does not allocate, exactly like
        // m_fadeOut/m_fadeIn above. Cleared per build; unordered_map::clear()
        // keeps its buckets, so the steady state is allocation-free.

        /// group index -> whether anything inside it both WANTS and CAN be drawn
        /// finer than this cascade. The subdivision test, aggregated in one pass
        /// over the records so the descent itself is O(records) rather than
        /// O(groups * chunks per group).
        std::unordered_map<uint32_t, uint8_t> m_groupNeedsFiner[svo::SVO_MAX_LODS];

        /// ...and which groups have already had their block issued this frame.
        /// A group block is shared by up to 64 records, so without this every
        /// member would emit it and the far field would be drawn 64 times.
        std::unordered_map<uint32_t, uint8_t> m_groupEmitted[svo::SVO_MAX_LODS];

        /// One record's resolved draw decision, computed in pass 1 and consumed
        /// by passes 2 and 3.
        struct DrawEntry {
            uint32_t macroIdx = 0;
            const ChunkMeshRecord* record = nullptr;
            float    dist = 0.0f;

            /// The band the chunk's own centre falls in, or SVO_MAX_LODS when it
            /// is past the coarsest band's far plane.
            uint32_t desired = svo::SVO_MAX_LODS;

            /// Finest cascade this record holds a MESH block at, or
            /// SVO_MAX_LODS. What "can be drawn finer" is measured against.
            uint32_t finestMesh = svo::SVO_MAX_LODS;

            /// Group index per coarse cascade, resolved once.
            uint32_t group[svo::SVO_MAX_LODS] = {0};
        };
        std::vector<DrawEntry> m_drawEntries;

        /// The coarse-aware half of buildDrawLists(). Split out rather than
        /// branched inside it because the two share only their preamble: one
        /// chooses per chunk, the other descends a region hierarchy.
        void buildCoarseDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                  const float* lodMinDist, const float* lodMaxDist,
                                  const CoarseDrawGrid& grid);

        /// How a draw is LABELLED for the debug view. Mutually exclusive, and
        /// the priority is deliberate: a plug is a plug whatever produced the
        /// density around it, because "this surface is coarser than it looks"
        /// is the more urgent fact about it.
        enum class DrawLabel : uint8_t { Procedural = 0, Layer = 1, Fallback = 2 };

        /// Appends one already-CHOSEN block to @p lod's solid group, in the run
        /// its label puts it in.
        ///
        /// ⚠️ IT TAKES THE BLOCK, IT DOES NOT PICK ONE. Every caller has already
        /// decided what to draw by exactly the rules that were in place before
        /// this shift; this only decides which of three contiguous runs the
        /// command lands in.
        void pushLabelled(uint32_t lod, const memory::MeshBlockAlloc& block, DrawLabel label);

        /// Concatenates [PROCEDURAL | LAYER | FALLBACK] and records the seams.
        /// Called by both paths before the fade groups are appended.
        void sealSolidRuns();

        /// Records what one already-made choice cost, for the counters. Pure
        /// observation: it is called AFTER the block has been pushed and
        /// influences nothing.
        void noteResolution(const ChunkMeshRecord& record, uint32_t chosen, uint32_t desired);

        /// Records that @p macroIdx is in a band and drew nothing.
        void noteHole(uint32_t macroIdx);

        /// RULE A. Rebuilt every frame from the PageID readback; empty when the
        /// readback is not running, which makes every chunk invisible and leaves
        /// the planner on its furthest-first tie-break alone.
        std::unordered_set<uint32_t> m_visibleChunks;

        /// The label for a block at @p lod over the chunk at (@p cx,@p cy,@p cz).
        DrawLabel labelFor(const ChunkMeshRecord& record, uint32_t lod,
                           const CoarseDrawGrid& grid) const;

        /// The record holding @p groupIndex's coarse blocks -- its ANCHOR
        /// chunk's, which is where VoxelBakePipeline publishes them. Null when
        /// the group has never been baked.
        const ChunkMeshRecord* findGroupAnchorRecord(uint32_t groupIndex, uint32_t lod,
                                                     const CoarseDrawGrid& grid) const;
    };

} // namespace compute::render
