/**
 * @file voxelMeshCache.h
 * @brief The persistent, chunk-granular store of baked Marching Cubes geometry.
 *
 * STORAGE ONLY as of the MeshResolution split. One DX12 buffer shared with CUDA,
 * sub-allocated per (macro-chunk, cascade) by MeshBlockAllocator, plus a
 * deferred-free queue. Everything about WHICH geometry is drawn -- the record
 * table, LOD selection, coarsening fallbacks, plugs, cross-fades and hole
 * accounting -- belongs to the MeshResolution it owns, and this class forwards to
 * it. See meshResolution.h.
 *
 * THE ONE SAFETY RULE
 *
 *   No block a submitted command list can reference is ever written.
 *
 * A bake writes into a FRESHLY ALLOCATED block and calls publish(), which swaps
 * the record and pushes the blocks it displaced onto the deferred-free queue
 * stamped with the frame fence value current at that moment. retire() returns
 * them to the allocator once D3D12 reports that fence complete. The pool is
 * therefore append-only as far as the renderer is concerned, which is why it
 * needs no double-buffering and no resource barriers.
 *
 * NO INDEX BUFFER, deliberately: identity indices over an unwelded triangle soup
 * cost 4 bytes per 60-byte vertex and buy nothing. Blocks are drawn non-indexed
 * with StartVertexLocation, which is also what makes a block relocatable by a
 * plain device-to-device copy.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/memory/meshBlockAllocator.h"
#include "compute/memory/meshBudget.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/svoManager.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuResource.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::render {

    /// The record table's entry type. Owned by MeshResolution; named here so the
    /// call sites that predate the split keep reading.
    using ChunkMeshRecord = ResolutionRecord;

    /// What a bake job fills in and hands to publish(). Separate from the record
    /// so a job that turns out to be stale can be thrown away without ever having
    /// touched the table. Carries MeshBlockAllocator's blocks rather than
    /// MeshResolution's runs, because the bake allocates through this class.
    struct PendingChunkMesh {
        uint32_t macroIdx   = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint64_t generation = 0;
        memory::MeshBlockAlloc lod[svo::SVO_MAX_LODS];
        memory::MeshBlockAlloc shell[svo::SVO_MAX_LODS];

        /// Which cascades this publication speaks for -- see
        /// PendingResolution::lodMask, which this is converted into.
        uint16_t lodMask = static_cast<uint16_t>((1u << svo::SVO_MAX_LODS) - 1u);

        /// Bit l set means cascade l was meshed through the fallback sampler.
        uint16_t fallbackMask = 0;
    };

    class VoxelMeshCache {
    public:
        /// Bytes per vertex (renderer::vertex / McVertex).
        static constexpr uint32_t kVertexStride = 60;

        /// Bytes per Cubes instance (core::ShellInstance / ShellInstance in
        /// render.cu).
        static constexpr uint32_t kShellStride = 8;

        /// The draw-side types, at the names the call sites predating the split
        /// use.
        using CoarseDrawGrid  = MeshResolution::CoarseDrawGrid;
        using DrawResolution  = MeshResolution::DrawResolution;

        /**
         * @brief Brings up one or both pools. THE ENGINE ASKS FOR EXACTLY ONE.
         *
         * A Marching Cubes vertex is 60 bytes and a Cubes instance is 8, and a
         * session draws one of the two, so the caller passes a size for the
         * representation it is DRAWING and zero for the other. Both non-zero is
         * legal and is what the verification tests use; both zero is refused.
         *
         * @param poolVertices Capacity of the mesh pool, in vertices -- a
         *        chunk-residency policy expressed in bytes (~7,700 vertices per
         *        surface chunk at LOD0, 1.31x that for three cascades). Zero
         *        makes acquire() always refuse and skips the Marching Cubes stage.
         * @param poolShellInstances Capacity of the Cubes pool, in instances.
         *        Zero disables the Cubes representation entirely.
         */
        bool initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager, uint32_t poolVertices,
                        uint32_t poolShellInstances = 0);
        void destroy();

        /// True once EITHER pool is up: a Cubes-only cache has no vertex pool and
        /// is entirely ready.
        bool isReady() const { return m_dPool != 0 || m_dShellPool != 0; }

        // --- Allocation, from the bake pipeline ---

        /**
         * @brief Reserves a block for @p vertexCount vertices.
         *
         * Does NOT touch the record table -- the caller writes geometry into the
         * returned block and only then calls publish(). An invalid return means
         * the pool is full, which is the governor's cue to evict, not an error.
         */
        memory::MeshBlockAlloc acquire(uint32_t vertexCount);

        /// Same, out of the Cubes pool. Invalid when the pool is full OR when the
        /// cache was initialised without one.
        memory::MeshBlockAlloc acquireShell(uint32_t instanceCount);

        /// Hands a block back that was acquired but never published. Straight to
        /// the allocator, not the deferred queue: a block that was never published
        /// was never in a record, so no command list can name it.
        void discard(const memory::MeshBlockAlloc& block);
        void discardShell(const memory::MeshBlockAlloc& block);

        /**
         * @brief Makes @p pending the chunk's current geometry.
         *
         * The blocks it displaces go to the deferred-free queue against
         * @p frameFenceValue -- the value D3D12 will have signalled once every
         * command list that could still reference them has retired.
         */
        void publish(const PendingChunkMesh& pending, uint64_t frameFenceValue);

        /// Marks a chunk's geometry out of date without freeing it. It keeps being
        /// drawn until a bake replaces it.
        void markStale(uint32_t macroIdx);

        /// Drops a chunk entirely. What eviction and a world wipe both use.
        void evict(uint32_t macroIdx, uint64_t frameFenceValue);

        /// Drops everything. The caller must have made the GPU idle.
        void clear();

        /// Returns blocks whose fence has passed to the allocator. Call once per
        /// frame with D3D12's completed fence value.
        void retire(uint64_t completedFenceValue);

        // --- Queries, forwarded to the resolution layer ---

        const ChunkMeshRecord* find(uint32_t macroIdx) const { return m_resolution.find(macroIdx); }
        ChunkMeshState stateOf(uint32_t macroIdx) const { return m_resolution.stateOf(macroIdx); }
        size_t residentChunks() const { return m_resolution.residentChunks(); }

        void setVisibleChunks(const uint32_t* macroIds, uint32_t count) {
            m_resolution.setVisibleChunks(macroIds, count);
        }
        size_t visibleChunkCount() const { return m_resolution.visibleChunkCount(); }

        /// Read-only and not stable across a publish(), an evict() or a clear().
        const std::unordered_map<uint32_t, ChunkMeshRecord>& records() const {
            return m_resolution.records();
        }

        bool isKnownEmptyAt(uint32_t macroIdx, uint64_t generation) const {
            return m_resolution.isKnownEmptyAt(macroIdx, generation);
        }
        size_t knownEmptyChunks() const { return m_resolution.knownEmptyChunks(); }

        const memory::MeshBlockAllocator::Stats& allocatorStats() const { return m_allocator.stats(); }
        uint32_t poolVertices() const { return m_poolVertices; }
        uint64_t deferredBlocks() const { return m_deferred.size(); }

        /// The layer that decides what is drawn. Exposed so a caller can reach the
        /// resolution API directly rather than through another forwarder.
        MeshResolution&       resolution()       { return m_resolution; }
        const MeshResolution& resolution() const { return m_resolution; }

        // --- Draw side, forwarded to the resolution layer ---

        void buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                            const float* lodMinDist, const float* lodMaxDist,
                            float blendVoxels = 0.0f,
                            const CoarseDrawGrid& coarseGrid = {}) {
            m_resolution.buildDrawLists(camVoxX, camVoxY, camVoxZ, lodMinDist, lodMaxDist,
                                        blendVoxels, coarseGrid);
        }

        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_resolution.drawList(lod); }
        uint32_t drawSolidCount(uint32_t lod) const { return m_resolution.drawSolidCount(lod); }
        uint32_t drawFadeOutCount(uint32_t lod) const { return m_resolution.drawFadeOutCount(lod); }
        uint32_t drawFadeInCount(uint32_t lod) const { return m_resolution.drawFadeInCount(lod); }
        uint32_t drawProceduralCount(uint32_t lod) const { return m_resolution.drawProceduralCount(lod); }
        uint32_t drawLayerCount(uint32_t lod) const { return m_resolution.drawLayerCount(lod); }
        uint32_t drawFallbackCount(uint32_t lod) const { return m_resolution.drawFallbackCount(lod); }
        const DrawResolution& drawResolution() const { return m_resolution.drawResolution(); }
        uint32_t drawnVertices(uint32_t lod) const { return m_resolution.drawnVertices(lod); }

        const std::vector<ShellDrawItem>& shellDrawList(uint32_t lod) const {
            return m_resolution.shellDrawList(lod);
        }
        uint32_t drawnInstances(uint32_t lod) const { return m_resolution.drawnInstances(lod); }

        // --- The VRAM governor ---

        /**
         * @brief Demotes distant chunks and evicts until the budget is met.
         *
         * The decision is MeshResolution's; this hands the blocks it drops to the
         * DEFERRED queue rather than straight to the allocator, against the same
         * fence contract as evict().
         */
        memory::MeshBudgetPlan enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                             const memory::MeshBudgetRings& rings,
                                             uint64_t frameFenceValue);

        /// Vertices currently held by published records. Not the allocator's used
        /// count, which also includes blocks acquired but not yet published and
        /// blocks awaiting their fence -- neither of which the governor may drop.
        uint64_t residentVertices() const { return m_resolution.residentVertices(); }

        // --- Resources ---

        CUdeviceptr devicePool() const { return m_dPool; }
        rhi::gpuBuffer* dxPool() const { return m_dxPool; }

        CUdeviceptr deviceShellPool() const { return m_dShellPool; }
        rhi::gpuBuffer* dxShellPool() const { return m_dxShellPool; }
        uint32_t shellPoolInstances() const { return m_shellPoolInstances; }
        const memory::MeshBlockAllocator::Stats& shellAllocatorStats() const { return m_shellAllocator.stats(); }

        /// Device address of a block, for a kernel writing into it. The MeshRun
        /// overloads are for a caller reading a published record, which holds runs
        /// rather than blocks.
        CUdeviceptr blockAddress(const memory::MeshBlockAlloc& block) const {
            return m_dPool + static_cast<size_t>(block.firstVertex) * kVertexStride;
        }
        CUdeviceptr blockAddress(const MeshRun& run) const {
            return m_dPool + static_cast<size_t>(run.firstVertex) * kVertexStride;
        }

        CUdeviceptr shellBlockAddress(const memory::MeshBlockAlloc& block) const {
            return m_dShellPool + static_cast<size_t>(block.firstVertex) * kShellStride;
        }
        CUdeviceptr shellBlockAddress(const MeshRun& run) const {
            return m_dShellPool + static_cast<size_t>(run.firstVertex) * kShellStride;
        }

        /// MeshBlockAllocator's block, as the storage-agnostic run the resolution
        /// layer keeps. `sizeClass` rides in `storageTag`, which is what lets the
        /// run be freed later without a second table shadowing the records.
        static MeshRun runOf(const memory::MeshBlockAlloc& block) {
            return MeshRun{ block.firstVertex, block.vertexCount, block.capacity, block.sizeClass };
        }
        static memory::MeshBlockAlloc blockOf(const MeshRun& run) {
            return memory::MeshBlockAlloc{ run.firstVertex, run.vertexCount, run.storageTag, run.capacity };
        }

    private:
        /// Which pool a deferred block came from. Without the tag a shell block
        /// would be returned to the vertex allocator's free list and handed out as
        /// vertices -- an overlap the allocator cannot detect, because both pools
        /// use the same offset space.
        struct DeferredFree {
            memory::MeshBlockAlloc block;
            uint64_t fenceValue;
            bool     shell;
        };

        /// Moves everything MeshResolution just released onto the deferred queue.
        void deferReleased(uint64_t frameFenceValue);

        /// The pools' names in the render target manager. Named constants because
        /// destroy() has to hand back exactly what initialize() asked for.
        static constexpr const char* kPoolName      = "VoxelMeshCachePool";
        static constexpr const char* kShellPoolName = "VoxelShellCachePool";

        CudaManager* m_cuda = nullptr;

        /// Held from initialize() so destroy() can release the pools rather than
        /// merely forgetting them.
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

        MeshResolution m_resolution;

        /// Reused across calls so a publish() allocates nothing. Drained by
        /// deferReleased() immediately after every mutation that fills it.
        std::vector<ReleasedRun> m_released;

        std::vector<DeferredFree> m_deferred;
    };

} // namespace compute::render
