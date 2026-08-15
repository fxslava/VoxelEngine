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
#include "compute/svo/svoManager.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuResource.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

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
    };

    /// One `DrawInstanced` worth of work, resolved from a record.
    struct MeshDrawItem {
        uint32_t vertexCount = 0;
        uint32_t firstVertex = 0;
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
        /// Read-only and not stable across a publish(), an evict() or a clear().
        /// Anything holding on to it past the call that got it is holding a
        /// dangling reference into a map the bake mutates every frame; the
        /// panel flattens what it needs into plain structs immediately.
        const std::unordered_map<uint32_t, ChunkMeshRecord>& records() const { return m_records; }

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
        void buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                            const float* lodMinDist, const float* lodMaxDist);

        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_drawLists[lod]; }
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
        std::vector<DeferredFree> m_deferred;

        std::vector<MeshDrawItem> m_drawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnVertices[svo::SVO_MAX_LODS] = {0};

        std::vector<ShellDrawItem> m_shellDrawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnInstances[svo::SVO_MAX_LODS] = {0};
    };

} // namespace compute::render
