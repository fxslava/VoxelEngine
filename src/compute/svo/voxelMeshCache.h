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
    struct ChunkMeshRecord {
        uint32_t macroIdx = 0;
        memory::MeshBlockAlloc lod[svo::SVO_MAX_LODS];

        ChunkMeshState state      = ChunkMeshState::Empty;
        uint64_t       generation = 0;  ///< Bake generation these blocks came from.
        uint32_t       cx = 0, cy = 0, cz = 0;

        bool hasGeometry() const {
            for (const auto& block : lod) if (block.valid()) return true;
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
    };

    /// One `DrawInstanced` worth of work, resolved from a record.
    struct MeshDrawItem {
        uint32_t vertexCount = 0;
        uint32_t firstVertex = 0;
    };

    class VoxelMeshCache {
    public:
        /// Bytes per vertex (renderer::vertex / McVertex).
        static constexpr uint32_t kVertexStride = 60;

        /**
         * @param poolVertices Capacity of the shared pool. See the sizing note in
         *        docs/virtualVoxelPaging/design.md: the measured cost is ~7,700
         *        vertices per surface chunk at LOD0 and 1.31x that for all three
         *        LODs together, so this number is a chunk-residency policy
         *        expressed in bytes.
         */
        bool initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager, uint32_t poolVertices);
        void destroy();

        bool isReady() const { return m_dPool != 0; }

        // ── Allocation, from the bake pipeline ────────────────────────────────

        /**
         * @brief Reserves a block for @p vertexCount vertices.
         *
         * Does NOT touch the record table -- the caller writes geometry into the
         * returned block and only then calls publish(). An invalid return means
         * the pool is full, which is the governor's cue to evict, not an error.
         */
        memory::MeshBlockAlloc acquire(uint32_t vertexCount);

        /// Hands a block back that was acquired but never published (a superseded
        /// job, or a partially-allocated one that hit the pool ceiling).
        void discard(const memory::MeshBlockAlloc& block);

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
        void buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                            const float* lodMinDist, const float* lodMaxDist);

        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_drawLists[lod]; }
        uint32_t drawnVertices(uint32_t lod) const { return m_drawnVertices[lod]; }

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

        /// Device address of a block, for a kernel writing into it.
        CUdeviceptr blockAddress(const memory::MeshBlockAlloc& block) const {
            return m_dPool + static_cast<size_t>(block.firstVertex) * kVertexStride;
        }

    private:
        struct DeferredFree {
            memory::MeshBlockAlloc block;
            uint64_t fenceValue;
        };

        CudaManager* m_cuda = nullptr;

        rhi::gpuBuffer*  m_dxPool  = nullptr;
        CUdeviceptr      m_dPool   = 0;
        CUexternalMemory m_extMem  = nullptr;
        uint32_t         m_poolVertices = 0;

        memory::MeshBlockAllocator m_allocator;

        std::unordered_map<uint32_t, ChunkMeshRecord> m_records;
        std::vector<DeferredFree> m_deferred;

        std::vector<MeshDrawItem> m_drawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnVertices[svo::SVO_MAX_LODS] = {0};
    };

} // namespace compute::render
