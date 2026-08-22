#pragma once
/**
 * @file offlineVoxelizer.h
 * @brief Voxelizing one layer into finished bitstreams, on scratch nobody else can
 *        see.
 *
 * ============================================================================
 * WHAT REPLACED THE CURSOR, AND WHY IT IS NOT A REFACTOR
 * ============================================================================
 *
 * `VoxelizeJob` migrated a layer a few chunks a tick by making each chunk
 * RESIDENT in the global density arena, letting the compositor fill it, and
 * encoding the page out of that arena. It ran inside the frame, so it competed
 * with the camera for every resource the frame needs, and it lost:
 *
 *   * the arena is an LRU under the camera's control. A chunk the pass had made
 *     resident and not yet encoded is evictable the moment the viewer moves, so
 *     the pass either pinned it -- taking a slot out of the renderer's pool for
 *     the length of a sector -- or read a slot somebody else had refilled.
 *   * the density it read was the COMPOSITE: substrate, the whole CSG stack, and
 *     every other layer. A voxelized layer carries its ancestor's blend mode and is
 *     composited on top of all of that AGAIN, so a `Subtract` layer's voxelize
 *     filled back in exactly what the subtraction removed.
 *   * `Forced` residency drove `flushDirtyForSpace()`, which encodes and evicts
 *     to make room -- so a voxelize did not merely use the caches, it evicted the
 *     camera's working set to run.
 *
 * None of those is a bug in the pager. They are all consequences of a producer
 * running inside a consumer's cache. So the voxelize now owns everything it touches:
 *
 *     one 2 MiB device scratch pool  -- 64 pages, one sector's worth
 *     one CsgEvaluator               -- its own, on its own stream
 *     one SectorEncoder              -- its own
 *     one CUstream                   -- its own
 *
 * It reads `SvoManager` for the world's dimensions and its terrain canvas
 * handle, and writes to none of it. `DensityPager`, `DensityArena`, `CoarsePager`
 * and the SVO page tables are not reachable from this file, by construction --
 * there is no member that could reach them.
 *
 * ============================================================================
 * ⚠️ SYNCHRONOUS, AND THAT IS THE FEATURE
 * ============================================================================
 *
 * `voxelizeLayer()` blocks until the whole footprint is encoded. It is not a
 * coroutine, has no cursor, cannot be stepped and holds no state between calls.
 * That is what makes it TESTABLE: `test_offline_voxelizer.cpp` calls it, waits,
 * and inspects the bytes. The old pass's coordinate handling was reachable only
 * by driving a pager through a hundred ticks, which is why none of it was tested
 * and why a whole-chunk-row Y drift survived four shifts (voxelizeFootprint.h).
 *
 * Being blocking is also what makes the threading trivial: `voxelizeTask.h` runs
 * exactly this call on a worker and hands the finished bytes back. There is no
 * partially-voxelized state for anything to observe.
 *
 * ============================================================================
 * ⚠️ THE RESULT IS HOST BYTES, NOT A STORE
 * ============================================================================
 *
 * `voxelizeLayer()` fills an `OfflineVoxelizeResult` with one finished container per
 * sector. It does NOT write into a `SectorBitstreamStore`, and the reason is
 * threading rather than taste: a store is a `BitstreamArena` plus a schema, both
 * documented "not thread-safe", and a `VoxelLayer` cannot be constructed without
 * a `CudaManager` the main thread owns. So the worker produces bytes, the main
 * thread creates the layer and calls `installVoxelize()`, and nothing shared is ever
 * written from two threads. Filing the containers is a memcpy per sector.
 */

#include "compute/cudaManager.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeFootprint.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace compute::svo {

    /**
     * @brief What to voxelize.
     *
     * ⚠️ THE TREE IS A SNAPSHOT AND MUST OUTLIVE THE CALL. `CsgTree` was made a
     * self-contained value for this -- `CsgShapeSnapshot` copies every shape
     * scalar out of the registry at `rebuild()` time -- so a caller on a worker
     * thread hands over a COPY taken on the tick thread and the editor is free to
     * keep editing the scene it came from. Passing a tree that is still being
     * rebuilt is the one way to use this wrongly.
     */
    struct OfflineVoxelizeRequest {
        /// The AST. Borrowed; see above.
        const CsgTree* tree = nullptr;

        /// The procedural layer to voxelize, by uuid. Its CONTENT alone is
        /// evaluated -- no substrate, no other layer, no stack join. See
        /// compileCsgProgram()'s `onlyLayerUuid`.
        ///
        /// Zero voxelizes the whole world stack, which is meaningful only for a test.
        uint64_t layerUuid = 0;

        /// The footprint, in world metres. `CsgTree::influenceBounds(layerUuid)`
        /// -- a conservative over-estimate, which is the correct direction.
        WorldBounds bounds;

        /// One past the deepest cascade to voxelize. `1` is LOD0 alone.
        ///
        /// The coarse cascades are voxelized from the SAME CSG expression at a larger
        /// step, never downsampled from LOD0: that is what `CsgFillTarget` is for
        /// and it is why a coarse page needs nothing resident.
        uint32_t maxLod = SVO_MAX_LODS;

        /// Quantisation half-width, metres. MUST be the value the tree was built
        /// with, or the pruning bounds and the field disagree by exactly the
        /// difference -- which reads as a shape clipped at a chunk edge.
        float bandMetres = 0.0f;

        /// How the containers are filed. `Voxelized` for a layer whose bytes are
        /// its only copy; `Warm` only once a `.voxel` exists to re-read them from.
        BitstreamClass cls = BitstreamClass::Voxelized;

        /// Codec or raw blocks. Every other property of the voxelize -- which pages are
        /// walked, which cascades, the sector keys, the occupancy -- is identical
        /// either way, which is what lets the two modes be compared page for page.
        VoxelStorageMode storage = VoxelStorageMode::Compressed;
    };

    /// One sector's finished container, ready for `SectorBitstreamStore::putSector`.
    struct VoxelizedSector {
        uint32_t lod         = 0;
        uint32_t sectorIndex = 0;

        /// Which of the sector's 64 slots the container carries. Mirrored here so
        /// a test can assert the mapping without decoding anything.
        uint64_t occupancy = 0;

        std::vector<uint8_t> container;
    };

    struct OfflineVoxelizeStats {
        /// Pages the CSG actually wrote, per cascade.
        uint64_t written[SVO_MAX_LODS] = { 0 };

        /// Pages inside the footprint that compiled to nothing -- provably air
        /// for this layer. NOT stored, and that is the point: a layer's bounding
        /// box is mostly empty, and storing air for it would cost ~113 B a chunk
        /// for density the compositor gets right by doing nothing.
        uint64_t emptyPages = 0;

        uint64_t sectorsEncoded = 0;

        /// Encodes that failed. ⚠️ MUST BE ZERO. Each one is a sector of a layer
        /// that has no copy anywhere and will composite as air.
        uint64_t encodeFailures = 0;

        /// Bytes across every container produced.
        uint64_t bytes = 0;

        /// Pages written across EVERY cascade. Summing three of them by hand is
        /// how LOD3..LOD10 went unreported while the chain was eleven deep.
        uint64_t totalWritten() const {
            uint64_t total = 0;
            for (const uint64_t n : written) total += n;
            return total;
        }
    };

    /// "L0:9427 L1:1416 L2:192" -- cascades that wrote nothing are omitted, and
    /// no cascade is omitted because a format string ran out of placeholders.
    std::string formatPerCascade(const uint64_t (&perLod)[SVO_MAX_LODS]);

    struct OfflineVoxelizeResult {
        VoxelizeFootprint        footprint;
        std::vector<VoxelizedSector> sectors;
        OfflineVoxelizeStats         stats;

        /// False when the voxelize was refused, cancelled, or failed an encode.
        /// ⚠️ A FALSE RESULT MUST NOT BE INSTALLED. Half a layer looks exactly
        /// like a whole one to the compositor.
        bool ok = false;
    };

    /**
     * @brief The two things a caller needs while a voxelize is running.
     *
     * Atomics because the only caller that reads them mid-voxelize is on another
     * thread -- `voxelizeTask.h`. A voxelize driven synchronously may pass nullptr
     * and lose nothing.
     */
    struct VoxelizeControl {
        /// Set to stop at the next sector boundary. Polled between sectors and
        /// never inside one: a sector is the unit that is either encoded or not,
        /// and abandoning one half way leaves the encoder mid-flight.
        std::atomic<bool> cancel{ false };

        /// Pages of the footprint dealt with, and how many there are. For a
        /// progress bar, and honest about every cascade rather than about LOD0
        /// alone. `pagesTotal` is set once the footprint is known, so a reader
        /// that sees 0 has arrived before the voxelize started rather than found an
        /// empty layer.
        std::atomic<uint64_t> pagesDone{ 0 };
        std::atomic<uint64_t> pagesTotal{ 0 };

        float progress() const {
            const uint64_t total = pagesTotal.load(std::memory_order_relaxed);
            if (total == 0) return 0.0f;
            const uint64_t done = pagesDone.load(std::memory_order_relaxed);
            return std::min(1.0f, static_cast<float>(done) / static_cast<float>(total));
        }
    };

    /**
     * @brief The synchronous voxelize. One instance, one voxelize at a time.
     *
     * Not thread-safe -- but unlike everything else in this layer, it is safe on
     * ANY ONE thread, because it shares no state with the tick. That is the whole
     * difference between this and `VoxelizeJob`.
     */
    class OfflineVoxelizer {
    public:
        /**
         * @param svo READ ONLY. The world's dimensions and the terrain canvas
         *        texture handle, nothing else. This class never allocates a page,
         *        never touches a page table and never writes to an SVO pool --
         *        `voxelizeLayer()` writes to `m_dScratch` and nowhere else.
         */
        bool initialize(CudaManager* cuda, SvoManager* svo);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        /**
         * @brief Evaluates @p request's layer over its footprint and encodes it.
         *
         * BLOCKS. Every sector is gathered, encoded and read back before the next
         * is started, so peak device use is the 2 MiB scratch plus the encoder's
         * own 2 MiB gather however large the layer is.
         *
         * @param control optional. Cancellation in, progress out; see VoxelizeControl.
         *        A cancelled voxelize returns `ok == false` with whatever it had
         *        produced, which the caller must discard -- see
         *        OfflineVoxelizeResult::ok.
         *
         * @return false when the request is malformed, the footprint is empty, or
         *         any encode failed.
         */
        bool voxelizeLayer(const OfflineVoxelizeRequest& request, OfflineVoxelizeResult& out,
                       VoxelizeControl* control = nullptr);

        /// The stream every voxelize runs on. Its OWN, non-blocking, so a voxelize never
        /// serialises against the frame -- and so the evaluator's one scratch
        /// buffer has exactly one driver, which is the invariant a fourth CUDA
        /// stream cost shift 22 an illegal address to learn.
        CUstream stream() const { return m_stream; }

    private:
        /// Evaluates every in-footprint page of one sector into the scratch pool,
        /// then encodes the sector as one container. False on an encode failure;
        /// a sector with no pages in the footprint is skipped and is NOT a
        /// failure.
        bool voxelizeSector(const OfflineVoxelizeRequest& request, const SectorSpace& space,
                        uint32_t lod, uint32_t sectorIndex, OfflineVoxelizeResult& out);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        /// ⚠️ OWNED, NOT BORROWED. `CsgEvaluator` reuses one device chunk list
        /// and one program blob across the groups of a dispatch, which is safe
        /// only because every copy and every launch goes on ONE stream. Sharing
        /// the editor's would put two callers inside the same scratch -- the
        /// failure mode is one chunk's shape appearing in another chunk, minutes
        /// later. `coarsePager.h` owns its own for the same reason and says so.
        CsgEvaluator m_csg;

        /// Also owned, for the same reason: `DensityPager`'s encoder is
        /// single-flight and driven from the tick.
        SectorEncoder m_encoder;

        /// kPagesPerSector * SVO_PAGE_VOXELS = 2 MiB. THE ISOLATION: every voxel
        /// this class ever writes lands here, and nothing else in the engine has
        /// the pointer.
        CUdeviceptr m_dScratch = 0;

        /// Its own stream. See stream().
        CUstream m_stream = nullptr;

        /// Reused across pages so a voxelize of 300,000 chunks does not allocate per
        /// page. One entry: the evaluator is handed a single page at a time,
        /// because each page of a sector needs a different scratch slot and the
        /// slot is what `RockChunkParams::pageIndex` carries.
        std::vector<RockChunkParams> m_params;
        std::vector<ChunkRef>        m_refs;
    };

    /**
     * @brief Files a finished voxelize into a layer's store.
     *
     * MAIN THREAD. See the file header -- the store and its pool are not
     * thread-safe and the layer that owns them is built where the CudaManager is.
     *
     * @return false if any sector was rejected, in which case the layer is
     *         INCOMPLETE and the caller must not keep it. A rejected sector is a
     *         container the store could not parse or one naming a sector that
     *         space does not have; both are `rejects` on the store's counters and
     *         both mean bytes nothing can rebuild have been dropped.
     */
    bool installVoxelize(const OfflineVoxelizeResult& result, SectorBitstreamStore& store);

    /**
     * @brief The L2 RAM a footprint is expected to cost, in bytes.
     *
     * ⚠️ AN ESTIMATE, AND THE PANEL MUST SAY SO. It exists because a voxelized
     * layer's bytes are its only copy and cannot be dropped to make room, which
     * makes it the largest single memory commitment in the engine -- and one the
     * user has to see BEFORE they agree to it.
     *
     * ⚠️ AND IT WAS SIX TIMES LOW UNTIL IT WAS MEASURED AGAINST A REAL VOXELIZE PASS.
     * The constant was §0.12.5's 1,970 B, which is a TERRAIN chunk banked out of
     * the global arena -- a different population from an isolated layer's field.
     * `Big.scene` quoted 33.3 MiB and spent 151.90 MiB. See the definition for
     * the two measurements the current figure comes from.
     */
    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint);

} // namespace compute::svo
