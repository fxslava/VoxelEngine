#pragma once
/**
 * @file autonomousBrushManager.h
 * @brief Raw voxel sculpting on private scratch, injected into whatever is resident.
 *
 * The brush never allocates a page, never evicts, and never changes what is resident.
 * It sizes a scratch buffer to its own bounding box, fills that scratch from whichever
 * tier holds the density, mutates it, and then copies the result into the pages the
 * streaming systems already happen to hold. A chunk that is not resident is edited in
 * the bitstream and nowhere else.
 *
 * This is the inverse of the ResidencyMode::Forced path it replaces, which faulted every
 * chunk of a stroke into the arena and evicted whatever stood in the way.
 *
 * Not thread-safe. Driven from the tick that owns density paging.
 */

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

    /// Inclusive chunk box. The unit the whole class is sized and keyed in.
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
        Add = 0,      ///< max(dst, brush)
        Subtract,     ///< min(dst, 255 - brush)
        Smooth,       ///< box filter toward the neighbourhood mean
        Flatten,      ///< toward a plane
        Paint,        ///< material only; density untouched
    };

    struct BrushDab {
        BrushOp  op = BrushOp::Add;
        DirectX::XMFLOAT3 centre{};
        float    radius   = 0.0f;
        float    strength = 1.0f;
        uint8_t  material = 0;

        /// Flatten's plane, in world space. Unread by the other ops.
        DirectX::XMFLOAT3 planeNormal{ 0.0f, 1.0f, 0.0f };
        float             planeOffset = 0.0f;
    };

    /// Where one chunk's density came from. Decides where the re-encode files it back.
    enum class BrushSource : uint8_t {
        /// Copied out of a resident page. No fetch, no decode.
        ResidentPage = 0,
        /// Decoded from the durable store — an earlier stroke on this chunk.
        Durable,
        /// Decoded from the L2 sector cache, or from a layer's own sector store.
        SectorCache,
        /// Read off a `.voxel` file, through VoxelLayer::ensureSectorResident().
        LayerFile,
        /// Evaluated from the CSG stack. The chunk has never been encoded anywhere,
        /// and this is the only source that can turn a miss into terrain rather
        /// than into air.
        Regenerated,
        /// Nothing anywhere, and no regenerator. The chunk is genuinely air.
        Empty,
    };

    struct BrushChunkRecord {
        uint32_t    macroIdx    = UINT32_MAX;
        int32_t     cx = 0, cy = 0, cz = 0;

        /// Slot within the scratch buffer. Address is scratchBase + slot * 32768.
        uint32_t    scratchSlot = UINT32_MAX;

        BrushSource source      = BrushSource::Empty;

        /// The pool page this chunk occupied when the stroke began, or kInvalidPage.
        /// Re-checked at injection time: a page may be revoked between fetch and
        /// inject, and injecting into a revoked page writes into another chunk.
        uint32_t    residentPage = memory::kInvalidPage;

        /// The brush actually changed something here. A dab's bounding box is a box
        /// and its footprint is a sphere, so the corner chunks are routinely
        /// untouched — and an untouched chunk must not be re-encoded, must not be
        /// injected, and must not invalidate its mesh.
        bool        mutated      = false;
    };

    struct AutonomousBrushConfig {
        /// Ceiling on one stroke's scratch, in chunks. A dab larger than this is
        /// split into passes rather than refused: the scratch is proportional to
        /// the brush and the brush is the user's to size.
        uint32_t maxScratchChunks = 512;      ///< 16 MiB at 32 KiB a chunk.

        /// Whether the cascade downsample runs. Off, an edit is correct at LOD0 and
        /// stale at distance until the coarse page is refilled — which is the
        /// pre-ABM behaviour, kept as a bisect switch and not as a shipping mode.
        bool injectCoarseCascades = true;

        /// Deepest cascade the downsample chain will walk. Bounded because each
        /// level costs a resident-page query and the coarsest cascades cover the
        /// whole world, where one dab is under a voxel.
        uint32_t maxCascadeInject = SVO_MAX_LODS;

        /// Re-encode the stroke immediately, rather than at the next flush. Off is
        /// the shipping default: a drag emits a dab per frame and encoding each one
        /// spends the codec on density the next dab overwrites.
        bool encodeEagerly = false;
    };

    struct AutonomousBrushStats {
        uint64_t strokes        = 0;
        uint64_t dabs           = 0;
        uint64_t chunksFetched  = 0;
        uint64_t chunksMutated  = 0;

        uint64_t fetchBySource[6] = { 0 };   ///< Indexed by BrushSource.

        /// Chunks whose updated density reached a resident page. Against
        /// chunksMutated this is the fraction of the stroke the user sees this
        /// frame; the rest is correct in the bitstream and appears on fault-in.
        uint64_t injectedLod0   = 0;
        uint64_t injectedCoarse = 0;

        /// Injections abandoned because the page was revoked between fetch and
        /// inject. Expected to be non-zero under camera motion; it is the cost of
        /// holding no pins, and each one is a chunk that will be correct on its
        /// next fault-in.
        uint64_t injectionsRaced = 0;

        /// Coarse pages mutated whose cascade could not be banked. MUST STAY ZERO
        /// once persistence lands: a coarse injection with no matching bank reverts
        /// to the CSG stack's answer on the next refill.
        uint64_t coarseUnbanked  = 0;

        /// Dabs split because the box exceeded maxScratchChunks.
        uint64_t scratchSplits   = 0;

        /// Scratch allocations that failed. A refused stroke, reported rather than
        /// half-applied.
        uint64_t scratchFailures = 0;

        uint64_t encodes         = 0;
        uint64_t pendingWrites   = 0;   ///< Chunks awaiting an async disk write.

        uint32_t scratchHighWater = 0;  ///< Peak chunks in any one stroke.
    };

    /**
     * @brief Raw voxel sculpting, isolated from the page pool.
     *
     * @see ARCHITECTURE_ROADMAP.md for the governing rule and for the two open
     *      questions the coarse-cascade injection depends on.
     */
    class AutonomousBrushManager {
    public:
        /// Fills one 32^3 chunk of scratch from the CSG stack, for a chunk no tier
        /// holds. Same contract as DensityPager::Regenerator, except that the
        /// destination is a raw address rather than a pool page index: the scratch
        /// is not in the pool and has no page index.
        ///
        /// The destination is already zeroed. Issue on @p stream; do not
        /// synchronise. Return false when the chunk cannot be evaluated, which
        /// leaves it air.
        using ScratchRegenerator = std::function<bool(int32_t cx, int32_t cy, int32_t cz,
                                                      CUdeviceptr dst, CUstream stream)>;

        /// Told which chunks the stroke changed, once the density has landed.
        /// Fires on the caller's thread with the stroke's stream still in flight;
        /// the callee must not touch the device.
        using ChunksChangedFn = std::function<void(const std::vector<BrushChunkRecord>&)>;

        bool initialize(CudaManager* cuda, SvoManager* svo,
                        CascadeBudgetCoordinator* budget,
                        const AutonomousBrushConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        // --- Wiring ---------------------------------------------------------
        //
        // Every one of these is optional and every one of them removes a source of
        // density. With none of them attached the brush edits resident pages and
        // nothing else, which is a correct engine and a lossy one.

        /// Where an edited chunk's bytes are read from and written back to.
        /// Durable-classed: a stroke is irreproducible and is the save format.
        void setStore(IBitstreamStore* store) { m_store = store; }

        /// L2's sector schema, for chunks banked 64 at a time.
        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space);

        /// The layer registry, so a chunk inside a baked `.voxel` is read from that
        /// layer's own store rather than from the global one.
        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }

        /// The CSG fallback. Without it a chunk that no tier holds is treated as
        /// air, and sculpting live procedural terrain deletes it.
        void setRegenerator(ScratchRegenerator fn) { m_regenerate = std::move(fn); }

        /// Where invalidated geometry is reported. Without it an edited chunk keeps
        /// drawing its pre-stroke mesh until something else invalidates it.
        void setMeshCache(render::PingPongMeshCache* cache) { m_meshCache = cache; }

        void setChunksChangedCallback(ChunksChangedFn fn) { m_onChunksChanged = std::move(fn); }

        // --- The stroke -----------------------------------------------------

        /**
         * @brief Applies one dab: fetch, mutate, inject, invalidate, persist.
         *
         * Synchronous with respect to the host — it returns once the work is issued
         * — and asynchronous on the device: everything is on @p stream and nothing
         * is waited on.
         *
         * The scratch is acquired and released inside this call unless a stroke is
         * open (see beginStroke), in which case it is reused across dabs.
         *
         * @return false when the dab is degenerate, falls entirely outside the
         *         world grid, or the scratch could not be allocated. Never returns
         *         false for a dab that was partly applied: a split is transparent.
         */
        bool applyDab(const BrushDab& dab, CUstream stream);

        /**
         * @brief Opens a stroke: the scratch is held across dabs and the re-encode
         *        is deferred to endStroke().
         *
         * What a drag uses. Without it each frame's dab pays a scratch allocation
         * and a re-encode of density the next frame overwrites.
         *
         * The stroke's box is fixed at beginStroke(). A dab outside it is applied
         * through the single-dab path with its own scratch, which is correct and is
         * slower — size the box to the drag.
         */
        bool beginStroke(const BrushChunkBox& box, CUstream stream);

        /// Closes the stroke, re-encodes every mutated chunk, and frees the scratch.
        bool endStroke(CUstream stream);

        bool strokeOpen() const { return m_strokeOpen; }

        // --- Deferred persistence -------------------------------------------

        /**
         * @brief One tick of the re-encode queue. Never blocks on the device.
         *
         * At most one sector encode is in flight — SectorEncoder is single-flight —
         * so a stroke over many sectors drains across several ticks.
         */
        void update(CUstream stream);

        /// Chunks mutated but not yet re-encoded. Non-zero at shutdown is lost work;
        /// flushPending() is what a save calls.
        uint32_t pendingChunks() const { return uint32_t(m_pending.size()); }

        /// Drains the re-encode queue to completion. For a save and for teardown.
        void flushPending(CUstream stream);

        const AutonomousBrushConfig& config() const { return m_config; }
        const AutonomousBrushStats&  stats()  const { return m_stats; }

        /// The chunk box a dab of this radius covers. Public so the editor can size
        /// its own preview against the same arithmetic the scratch is sized by.
        BrushChunkBox boxOf(const BrushDab& dab) const;

    private:
        // --- Scratch lifecycle ----------------------------------------------

        /// Grows the scratch to @p chunks slots if needed, and zeroes it. The
        /// buffer is kept between strokes and only ever grows: a sculpting session
        /// converges on one size within a few dabs, and freeing it between dabs
        /// puts a cuMemAlloc on the drag path.
        bool ensureScratch(uint32_t chunks, CUstream stream);

        CUdeviceptr scratchAddress(uint32_t slot) const {
            return m_dScratch + size_t(slot) * kCoarsePageBytes;
        }

        /// Releases the device buffer. Called by destroy(), not by endStroke().
        void freeScratch();

        // --- Step 2: direct fetch -------------------------------------------

        /**
         * @brief Fills one scratch slot from the highest-priority tier that has it.
         *
         * Order, and it is the same asymmetry DensityPager::makeResident() uses:
         *
         *   1. the resident page      — already correct and already on the device
         *   2. the durable store      — an earlier stroke on this chunk
         *   3. the layer's sector store, then the global one
         *   4. the layer file, via ensureSectorResident()
         *   5. the regenerator
         *
         * Reading a lower tier before a higher one hands back density from before
         * the last stroke. The scratch slot is zeroed first, unconditionally: the
         * decoder writes only what it reconstructs, so a slot holding the previous
         * dab's chunk keeps that chunk's density wherever this one is empty.
         */
        bool fetchChunk(BrushChunkRecord& record, CUstream stream);

        bool fetchFromResidentPage(BrushChunkRecord& record, CUstream stream);
        bool fetchFromStore(BrushChunkRecord& record, CUstream stream);
        bool fetchFromSector(BrushChunkRecord& record, CUstream stream);
        bool fetchFromLayer(BrushChunkRecord& record, CUstream stream);

        // --- Step 3: mutate --------------------------------------------------

        /// Launches the brush over the scratch. One launch for the whole box: the
        /// scratch is contiguous and the kernel maps a global voxel coordinate to a
        /// slot with the box's own spans, so a per-chunk launch would buy nothing.
        bool mutateScratch(const BrushDab& dab, CUstream stream);

        // --- Steps 4/5: injection --------------------------------------------

        /**
         * @brief Copies a mutated slot back into its LOD0 page, if it still has one.
         *
         * Re-queries CascadeBudgetCoordinator::pageOf(0, macroIdx) rather than
         * trusting record.residentPage. Between fetch and inject the coordinator may
         * have revoked the page and granted it to another chunk, and a copy to the
         * remembered index would write this chunk's density into that one.
         *
         * NO ALLOCATION. A non-resident chunk is skipped here and is correct in the
         * bitstream; it appears when something faults it in.
         */
        bool injectLod0(const BrushChunkRecord& record, CUstream stream);

        /// Refreshes the legacy 32->16->8 per-chunk mip pages for the injected LOD0
        /// pages, batched. Distinct from the cascade chain below: these live inside
        /// one macro chunk and go stale on every density write.
        void refreshLegacyMips(const std::vector<uint32_t>& pageIndices, CUstream stream);

        /**
         * @brief Downsamples the mutated LOD0 pages into every RESIDENT coarser
         *        cascade page covering them.
         *
         * Walks lod 1..maxCascadeInject. For each, the chunk's group is found with
         * coarseGroupOf() and the coordinator is asked whether that group holds a
         * page. It is asked, not assumed: the strict MIP-pyramid invariant the design
         * assumes is not enforced by the coordinator, whose directional rule only
         * guarantees that a FINE request never evicts a COARSE page. A missing level
         * stops the walk for that chunk rather than skipping it — a gap means the
         * levels above it are describing a world this stroke has not reached.
         *
         * ⚠️ The coarse result must also be banked (see the pending queue). A coarse
         * page is refilled by CSG re-evaluation, which has never heard of the stroke,
         * so an injected-but-unbanked coarse page reverts on its next refill.
         */
        void injectDownsampleChain(const std::vector<BrushChunkRecord>& records,
                                   CUstream stream);

        // --- Step 6: invalidate ----------------------------------------------

        /// Zeroes the mesh table entry for every cascade of every mutated chunk.
        void invalidateMeshes(const std::vector<BrushChunkRecord>& records);

        // --- Step 7: deferred persistence -------------------------------------

        struct PendingSector {
            uint32_t lod         = 0;
            uint32_t sectorIndex = 0;
            uint64_t occupancy   = 0;
            std::vector<uint32_t> scratchSlots;   ///< In ascending sector-slot order.
            BitstreamClass cls = BitstreamClass::Durable;
        };

        /// Groups mutated chunks by sector and queues one encode per sector. The
        /// encoder consumes a contiguous run in ascending slot order, so the queue
        /// is built in that order and not sorted later.
        void queueEncodes(const std::vector<BrushChunkRecord>& records);

        /// Advances the encoder by at most one hop and files a completed container.
        void pollEncode(CUstream stream);

        // --- State ------------------------------------------------------------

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

        /// The scratch. Owned, grown-only, and NOT a UnifiedPagePool page: this
        /// memory is invisible to the coordinator and to every pager by design.
        CUdeviceptr m_dScratch        = 0;
        uint32_t    m_scratchChunks   = 0;

        /// Device mirror of the stroke's records, for the brush and downsample
        /// kernels. Reused; sized with the scratch.
        CUdeviceptr m_dRecords        = 0;

        bool          m_strokeOpen = false;
        BrushChunkBox m_strokeBox;
        std::vector<BrushChunkRecord> m_records;

        /// Reused across dabs so a dab allocates nothing on the host either.
        std::vector<uint32_t> m_injectPages;
        std::vector<PendingSector> m_pending;

        SectorEncoder m_encoder;
        SectorDecoder m_decoder;

        /// One container's worth of host bytes, reused by the fetch path.
        std::vector<uint8_t> m_containerScratch;

        AutonomousBrushStats m_stats;
    };

} // namespace compute::svo
