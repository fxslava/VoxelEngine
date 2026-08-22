#pragma once
/**
 * @file pingPongMeshCache.h
 * @brief Two linear geometry buffers and a scratch, with compaction instead of a free list.
 *
 * A segregated free list cannot externally fragment, but it pays for that in
 * internal fragmentation -- a measured 1.09x on this scene set -- and it can still
 * refuse a request while holding the memory to serve it in the wrong size classes.
 * This class removes both by never sub-allocating at all:
 *
 *   Buffer A / Buffer B   one is ACTIVE and drawn, the other is PASSIVE and idle.
 *                         Allocation in the active buffer is a bump pointer.
 *   Frame Scratch         where PHASE 2 bakes. Rewound every frame.
 *   Indirection Table     handle -> (firstVertex, vertexCount), read by the GPU.
 *
 * A finished frame promotes the whole scratch into the active buffer with ONE
 * device-to-device copy, because the scratch is already contiguous and already in
 * the order it will occupy. Invalidating a mesh only zeroes its table entry; its
 * bytes stay where they are and become dead weight. When the active buffer runs
 * out, compactAndSwap() copies the live blocks into the passive buffer -- merging
 * runs that were already adjacent, which is most of them -- rewrites the table and
 * swaps the two. Nothing is ever moved without the table moving with it, so a draw
 * that reads the table cannot see a stale offset.
 *
 * ── WHAT THE HANDLE IS FOR ───────────────────────────────────────────────────
 *
 * A handle is a table slot and it is STABLE across compaction. Draw commands and
 * per-chunk records address geometry by handle, so compaction rewrites one table
 * rather than every structure that has ever referenced a mesh. A handle is reused
 * when its (macroIdx, lod) is re-baked; it is returned to the free list only when
 * the mesh is invalidated.
 *
 * ── THE ONE ORDERING CONSTRAINT ──────────────────────────────────────────────
 *
 * compactAndSwap() WRITES the passive buffer, and the passive buffer is the one
 * the renderer was drawing before the last swap. The caller must not swap again
 * until every frame that referenced it has retired; minFramesBetweenSwaps is the
 * cheap enforcement and defaults past the swap chain's depth. A swap inside that
 * window is refused rather than performed, because the alternative corrupts
 * geometry that is on screen at that moment.
 *
 * Not thread-safe. Driven from PHASE 3 of the tick that owns the bake.
 */

#include "compute/cudaManager.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/svoManager.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuResource.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::render {

    /// No mesh. Distinct from handle 0, which is a perfectly good handle.
    inline constexpr uint32_t kInvalidMeshHandle = 0xFFFFFFFFu;

    /**
     * @brief One indirection-table entry, as the GPU reads it.
     *
     * `vertexCount == 0` means "draw nothing", which is what invalidation writes.
     * It is the only signal an in-flight draw needs: a zeroed entry retires the
     * mesh without touching the vertices it still points at.
     */
    struct MeshSlice {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;
    };

    static_assert(sizeof(MeshSlice) == 8, "the indirection table's stride is written twice -- "
                                          "here and in the shader that reads it");

    struct PingPongMeshCacheConfig {
        /// Megabytes in EACH of A and B. The pair is the cost: 1024 here is 2 GiB
        /// of geometry residency plus the scratch, which is the price of moving
        /// compaction off the critical path and onto a copy the GPU does at
        /// bandwidth.
        uint32_t bufferMB = 1024;

        /// Overrides bufferMB when non-zero. For a caller that has to say what a
        /// buffer holds in VERTICES -- a starved-pool fixture is about the exact
        /// count it starves at, not about a round number of megabytes.
        uint32_t bufferVertices = 0;

        /// Megabytes of transient bake space. Sized by one frame's bake budget,
        /// not by the world: PHASE 2 stops when it is full, which is a frame with
        /// fewer new meshes rather than a failure.
        uint32_t scratchMB = 128;

        /// Indirection table entries, and therefore the ceiling on live meshes.
        uint32_t maxMeshes = 65536;

        /// Dead fraction of the active buffer at which shouldCompact() arms.
        float compactAtDeadFraction = 0.35f;

        /// Frames a swap must wait for the passive buffer to retire. See the
        /// ordering note in the file header.
        uint32_t minFramesBetweenSwaps = 3;
    };

    /// Space reserved in the scratch for one bake. The bake writes its vertices at
    /// @p writeAddress and nowhere else.
    struct PendingMesh {
        uint32_t    handle             = kInvalidMeshHandle;
        CUdeviceptr writeAddress       = 0;
        uint32_t    scratchFirstVertex = 0;
        uint32_t    vertexCount        = 0;

        bool valid() const { return handle != kInvalidMeshHandle && vertexCount != 0; }
    };

    /// What one promotion moved.
    struct PromoteResult {
        uint32_t meshesPromoted = 0;
        uint32_t meshesRefused  = 0;   ///< Did not fit even after a compaction.
        uint32_t verticesCopied = 0;
        bool     compacted      = false;
        bool     swapped        = false;

    };

    struct PingPongMeshCacheStats {
        uint32_t capacityVertices = 0;  ///< Per buffer.
        uint32_t liveVertices     = 0;  ///< Drawn.
        uint32_t deadVertices     = 0;  ///< Written, invalidated, not yet compacted out.
        uint32_t activeHead       = 0;  ///< Bump pointer. live + dead, by construction.
        uint32_t liveMeshes       = 0;
        uint32_t scratchHighWater = 0;  ///< Peak scratch vertices in any one frame.

        uint64_t appends          = 0;
        uint64_t invalidations    = 0;
        uint64_t promotions       = 0;
        uint64_t compactions      = 0;

        /// Appends refused because the scratch was full. A frame's bake budget was
        /// larger than scratchMB, which coarsens that frame and nothing else.
        uint64_t scratchRefusals  = 0;

        /// Meshes dropped because they did not fit even after a compaction. THE
        /// ONLY LOSSY OUTCOME here: non-zero means bufferMB is below what the
        /// visible set needs, and the affected chunks keep their previous mesh.
        uint64_t promoteRefusals  = 0;

        /// ...and WHICH CASCADE lost them. The total on its own cannot answer
        /// the only question that matters about a refusal -- coverage or detail.
        /// A non-zero entry above cascade 0 is coarse geometry being dropped,
        /// which is a hole on the horizon rather than a blurry close-up.
        uint64_t promoteRefusalsByLod[svo::SVO_MAX_LODS] = {0};

        /// The same split for the scratch, which refuses earlier and for a
        /// different reason (one tick's bake budget, not the resident set).
        uint64_t scratchRefusalsByLod[svo::SVO_MAX_LODS] = {0};

        /// Swaps refused by minFramesBetweenSwaps. Expected to be non-zero under a
        /// burst; sustained growth means compaction is being asked for every frame,
        /// which is a sizing problem.
        uint64_t swapsDeferred    = 0;

        /// Vertices moved by compaction, and the copies it took. A ratio far above
        /// one vertex per copy is the run merging working.
        uint64_t compactedVertices = 0;
        uint64_t compactionCopies  = 0;

        double deadFraction() const {
            return activeHead ? static_cast<double>(deadVertices) / static_cast<double>(activeHead) : 0.0;
        }
    };

    /**
     * @brief The geometry half of the zero-fragmentation memory architecture.
     */
    class PingPongMeshCache : public IMeshRunSource {
    public:
        /// renderer::vertex / McVertex. The pool is bound as a vertex buffer with
        /// this stride and drawn with StartVertexLocation, which counts vertices --
        /// so every offset here is in vertices, and nothing divides by the stride.
        static constexpr uint32_t kVertexStride = 60;

        bool initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager,
                        const PingPongMeshCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_capacityVertices != 0; }

        /// Rewinds the scratch and ages the swap window. PHASE 1.
        void beginFrame();

        /**
         * @brief Reserves scratch for one bake's output. PHASE 2.
         *
         * Re-baking a (macroIdx, lod) that already has geometry keeps its handle,
         * and its existing mesh stays drawable until the promotion lands -- one
         * frame of slightly old surface beats a hole.
         *
         * @return an invalid PendingMesh if the scratch is full or the table is.
         */
        PendingMesh appendMesh(uint32_t macroIdx, uint32_t lod, uint32_t vertexCount);

        /**
         * @brief Retires a mesh: the table entry is zeroed and the handle freed.
         *
         * The vertices are NOT recovered here. They become dead weight until a
         * compaction, which is the whole trade: invalidation is O(1) and never
         * touches the buffer an in-flight frame is reading.
         */
        bool invalidateMesh(uint32_t macroIdx, uint32_t lod);

        /// Retires every cascade of one chunk. What an edit does.
        uint32_t invalidateChunk(uint32_t macroIdx);

        /**
         * @brief Drops every mesh and rewinds both buffers. What a world wipe does.
         *
         * The bytes are not zeroed and neither buffer is touched: every table
         * entry becomes "draw nothing", which is the only thing an in-flight
         * frame reads. The caller must have made the GPU idle, or must accept
         * that the frame in flight draws the world it was given.
         */
        void clear(CUstream stream);

        /**
         * @brief Moves this frame's scratch into the active buffer and publishes
         *        the table. PHASE 3.
         *
         * One copy for the whole scratch when it fits. When it does not, a
         * compaction is attempted first; if the geometry still does not fit, the
         * prefix that does is promoted and the rest is refused.
         */
        PromoteResult promoteScratch(CUstream stream);

        /**
         * @brief Compacts the live blocks into the passive buffer and swaps.
         * @return false if the swap window has not elapsed, or there is nothing to
         *         gain. Nothing is changed in either case.
         */
        bool compactAndSwap(CUstream stream);

        /// Whether the dead weight or the incoming scratch justifies a compaction.
        bool shouldCompact() const;

        /// Uploads the dirty span of the table. Called by the two above; public so
        /// a caller that invalidates outside PHASE 3 can publish without promoting.
        bool publishTable(CUstream stream);

        uint32_t handleOf(uint32_t macroIdx, uint32_t lod) const;
        MeshSlice sliceOf(uint32_t handle) const;

        /**
         * @brief Where a handle's geometry is THIS frame. MeshResolution's hook.
         *
         * A record stores the handle in MeshRun::storageTag and nothing else that
         * survives a compaction, so this is what turns a record back into a draw
         * command. A retired or never-promoted handle resolves to a zero run,
         * which the list build treats as a hole rather than as a draw.
         */
        MeshRun resolveRun(const MeshRun& stored) const override;

        /// The run to publish for a reservation that has been promoted. Zero
        /// capacity when the promotion refused it or a later bake took the handle
        /// -- either way the caller must not publish that cascade.
        MeshRun publishedRun(const PendingMesh& reserved, uint32_t macroIdx, uint32_t lod) const;

        /// The buffer the renderer binds THIS frame. Changes on every swap, so it
        /// is read per frame rather than cached at bring-up.
        renderer::gpuBuffer* activeBuffer() const { return m_dxBuffer[m_active]; }
        CUdeviceptr          activeDevice() const { return m_dBuffer[m_active]; }

        renderer::gpuBuffer* indirectionBuffer() const { return m_dxTable; }
        CUdeviceptr          indirectionDevice() const { return m_dTable; }

        CUdeviceptr scratchDevice() const { return m_dScratch; }

        uint32_t capacityVertices() const { return m_capacityVertices; }
        uint32_t liveVertices()     const { return m_liveVertices; }
        uint32_t activeHead()       const { return m_head; }

        const PingPongMeshCacheConfig& config() const { return m_config; }
        const PingPongMeshCacheStats&  stats()  const { return m_stats; }

        /// (cascade, chunk) packed the way the feedback wire format packs it.
        static uint32_t meshKey(uint32_t macroIdx, uint32_t lod) {
            return (lod << 28) | (macroIdx & 0x0FFFFFFFu);
        }

        /// The cascade a key names. The inverse of meshKey()'s high nibble.
        static uint32_t lodOfKey(uint32_t key) { return key >> 28; }

        static_assert(svo::SVO_MAX_LODS <= 16,
                      "a cascade past this collides with the macro index in meshKey()");

        /// Blocks against the table and the head. Tests call it; the hot path does not.
        bool validate() const;

    private:
        struct Block {
            uint32_t key         = 0;
            uint32_t firstVertex = 0;
            uint32_t vertexCount = 0;
            bool     live        = false;
        };

        struct Pending {
            uint32_t handle             = kInvalidMeshHandle;
            uint32_t scratchFirstVertex = 0;
            uint32_t vertexCount        = 0;
        };

        bool createBuffer(uint32_t which, const char* name, uint32_t vertices);
        uint32_t allocateHandle(uint32_t key);
        void     freeHandle(uint32_t handle);
        void     writeTable(uint32_t handle, uint32_t firstVertex, uint32_t vertexCount);
        void     killBlock(uint32_t handle);

        /// Mirrors the live counters into m_stats. Called after every mutation
        /// that moves them, so stats() never lags the cache by a frame.
        void     refreshStats();

        CudaManager*                   m_cuda      = nullptr;
        renderer::renderTargetManager* m_rtManager = nullptr;
        PingPongMeshCacheConfig        m_config;

        renderer::gpuBuffer* m_dxBuffer[2] = { nullptr, nullptr };
        CUdeviceptr          m_dBuffer[2]  = { 0, 0 };
        CUexternalMemory     m_extMem[2]   = { nullptr, nullptr };
        uint32_t             m_active      = 0;

        CUdeviceptr m_dScratch         = 0;
        uint32_t    m_scratchCapacity  = 0;   ///< Vertices.
        uint32_t    m_scratchHead      = 0;

        renderer::gpuBuffer* m_dxTable = nullptr;
        CUdeviceptr          m_dTable  = 0;
        CUexternalMemory     m_tableExtMem = nullptr;

        /// Host mirror of the table plus the span that has changed since the last
        /// publish. Uploading the whole 512 KiB every frame would cost more than
        /// the promotion it accompanies.
        std::vector<MeshSlice> m_table;
        uint32_t m_dirtyLo = UINT32_MAX;
        uint32_t m_dirtyHi = 0;

        std::vector<Block>    m_blocks;      ///< Indexed by handle.
        std::vector<uint32_t> m_freeHandles;
        std::unordered_map<uint32_t, uint32_t> m_byKey;  ///< meshKey -> handle

        std::vector<Pending> m_pending;

        uint32_t m_capacityVertices = 0;
        uint32_t m_head             = 0;
        uint32_t m_liveVertices     = 0;
        uint32_t m_deadVertices     = 0;
        uint32_t m_framesSinceSwap  = 0;

        /// Reused across compactions so a compaction allocates nothing.
        mutable std::vector<uint32_t> m_compactOrder;


        PingPongMeshCacheStats m_stats;

        static constexpr const char* kBufferAName = "PingPongMeshA";
        static constexpr const char* kBufferBName = "PingPongMeshB";
        static constexpr const char* kTableName   = "PingPongMeshTable";
    };

} // namespace compute::render
