#pragma once
/**
 * @file voxelizeJob.h
 * @brief Migrating a live CSG layer onto the codec's rails, a few chunks a tick.
 *
 * ============================================================================
 * WHAT THIS DOES, AND WHY IT IS A CURSOR RATHER THAN A LOOP
 * ============================================================================
 *
 * "Voxelize" turns a procedural layer into explicit density: evaluate the CSG
 * stack into voxels, declare those voxels irreproducible, let them compress into
 * L2 as 4x4x4 sectors, and finally destroy the primitives. After it the layer is
 * on the codec's rails and there is no math to fall back on.
 *
 * The obvious implementation is a loop over the layer's chunks. It is also
 * unusable: a layer covering the editor's shipping grid is 327,680 chunks at
 * LOD0, each needing a residency acquire, a CSG evaluation and eventually an
 * encode -- minutes of frozen editor with a progress bar nobody can draw, and an
 * arena held at 100% dirty throughout so nothing else can page anything in.
 *
 * So it is a CURSOR. `step()` advances a bounded number of chunks and returns;
 * the editor calls it once a tick; the world keeps rendering, the camera keeps
 * moving, and the bake keeps meshing what it can. The layer migrates over
 * several seconds instead of blocking for them.
 *
 * ============================================================================
 * ⚠️ THE COMPRESSION IS NOT DONE HERE, AND THAT IS THE DESIGN
 * ============================================================================
 *
 * At LOD0 this class writes density and says what KIND it is. It does not encode
 * anything. What compresses the layer is the engine's ordinary memory pressure:
 *
 *   1. a chunk is made resident (Forced) and filled from the CSG stack;
 *   2. markWritten(Voxelized) makes it dirty AND irreproducible, so the arena's
 *      one rule forbids discarding it (densityArena.h);
 *   3. L1 fills, so the next acquire finds no evictable slot and drives
 *      DensityPager::flushDirtyForSpace(), which batch-encodes a whole SECTOR;
 *   4. those slots are now clean, the eviction proceeds, and the sector is in L2.
 *
 * Step 3 is why the sector batch had to exist before this could: at one chunk
 * per encode the pass would run at the encoder's latency for every chunk it
 * wrote, forever. It is also why the cursor walks in SECTOR ORDER -- the dirty
 * chunks in the arena at any moment then belong to one or two sectors, so the
 * batch finds 64 siblings rather than one.
 *
 * The coarse cascades take the other route, and `runCoarseSector()` says why.
 *
 * ============================================================================
 * ⚠️ VISUAL STABILITY IS A PROPERTY OF THE ORDER, NOT OF A CROSSFADE
 * ============================================================================
 *
 * While the pass runs, the layer's primitives are STILL ALIVE. A chunk that has
 * already migrated is served from L2; one that has not is evaluated from the CSG
 * stack. Those two produce the SAME DENSITY -- the migration wrote exactly what
 * the evaluation would have -- so the boundary between them is invisible, and
 * there is no moment at which half the world is missing.
 *
 * The primitives are destroyed only once every chunk has migrated (`isComplete()`),
 * which is the one instant at which the CSG stack stops being the fallback. Doing
 * it first would leave every not-yet-migrated chunk evaluating to air.
 */

#include "compute/cudaManager.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/rockModifier.h"      // WorldBounds
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"

#include <array>
#include <cstdint>
#include <vector>

namespace compute::svo {

    struct VoxelizeJobConfig {
        /// Chunks (or coarse groups) one step() may process. The editor's
        /// responsiveness knob: at 256 a world-covering layer migrates in ~1,300
        /// ticks, which is around twenty seconds at 60 Hz, with every one of them
        /// still drawing.
        ///
        /// ⚠️ A WHOLE SECTOR AT A TIME IS THE FLOOR, not this number: step() never
        /// stops in the middle of a sector at the coarse cascades, because their
        /// encode needs the sector's pages resident together. 64 is therefore the
        /// smallest value that makes progress.
        uint32_t chunksPerStep = 256;
    };

    struct VoxelizeJobStats {
        /// Pages written and declared voxelized, per cascade.
        uint64_t written[SVO_MAX_LODS] = { 0 };

        /// Pages the arena refused. Each is retried on a later step -- the cursor
        /// does not advance past a page it could not write, because skipping one
        /// leaves a hole nothing will ever come back for.
        uint64_t deferred = 0;

        /// Coarse sectors encoded directly (see runCoarseSector()).
        uint64_t coarseSectors = 0;
        uint64_t coarseFailures = 0;
    };

    /**
     * @brief One layer's migration from the CSG stack to the codec, in steps.
     *
     * Not thread-safe. Driven from the tick that owns the pagers, like everything
     * else in this layer.
     */
    class VoxelizeJob {
    public:
        /**
         * @brief Plans the migration over @p bounds.
         *
         * @param bounds the layer's world-space influence box -- CsgTree::
         *        influenceBounds(), which is a conservative over-estimate. Over
         *        is the correct direction: a chunk voxelized that the layer barely
         *        touches costs bytes, and one MISSED is a hole that appears the
         *        moment the primitives are destroyed.
         * @return false when the bounds are empty or nothing is paged, in which
         *         case the job is inert and isComplete() is immediately true.
         */
        /**
         * @brief Works out the footprint, the sector lists and the totals --
         *        everything begin() does except commit to a destination.
         *
         * For the confirmation dialog's estimate, which has to quote a page count
         * and a byte figure BEFORE the user agrees to anything and therefore
         * before any layer exists. Asking this rather than reimplementing the
         * arithmetic is what stops the dialog quoting a number the pass does not
         * spend -- a second derivation of the same footprint is exactly the drift
         * coarsePageSpace.h exists to prevent.
         *
         * A planned job is NOT runnable: step() refuses without a layer.
         */
        bool plan(DensityPager* pager, CoarsePager* coarse, SvoManager* svo,
                  const CascadeSectorSpace* space, const WorldBounds& bounds,
                  const VoxelizeJobConfig& config = {});

        /// @param layer WHERE THE BYTES GO. The layer owns them; this pass only
        ///        produces them. Null is refused rather than falling back to the
        ///        global tier -- that fallback is exactly what shift 22 did, and
        ///        it is what made the primitives' deletion look like data loss.
        bool begin(VoxelLayer* layer, DensityPager* pager, CoarsePager* coarse, SvoManager* svo,
                   const CascadeSectorSpace* space, const WorldBounds& bounds,
                   const VoxelizeJobConfig& config = {});

        /// True once every page of every cascade has been written. The one
        /// condition under which the caller may destroy the primitives.
        bool isComplete() const { return m_complete; }

        bool isRunning() const { return m_pager != nullptr && m_layer != nullptr && !m_complete; }

        /// Fraction migrated, 0..1. For a progress bar, and it is honest about
        /// all three cascades rather than about LOD0 alone.
        float progress() const;

        /// Pages this job will write in total, across the cascades. Computed at
        /// begin() so the dialog can state the commitment BEFORE anything runs --
        /// see the estimate below.
        uint64_t totalPages() const { return m_totalPages; }

        /**
         * @brief The L2 RAM this migration is expected to cost, in bytes.
         *
         * ⚠️ THE NUMBER THE USER HAS TO SEE FIRST. A voxelized layer's bytes are
         * the ONLY copy of it, so they are held for the session and cannot be
         * dropped to make room -- this is the largest single memory commitment in
         * the engine, exactly as the old freeze TODO warned, and it must never be
         * a surprise.
         *
         * Derived from §0.12.5's measured 1,970 B per chunk of real terrain. A
         * layer over mostly-air chunks costs far less (air encodes to ~113 B) and
         * one over solid rock somewhat more, so this is an ESTIMATE and the panel
         * says so rather than presenting it as a figure the engine knows.
         */
        uint64_t estimatedBytes() const;

        /**
         * @brief Advances the migration by at most `chunksPerStep` pages.
         *
         * All device work is issued on @p stream. Returns the number of pages
         * written, which is zero when the arena refused everything -- a legitimate
         * outcome under pressure, and the reason the cursor does not advance past
         * what it could not write.
         */
        uint32_t step(CUstream stream);

        /// Abandons the migration. Whatever has already been written STAYS
        /// voxelized and stays in L2, which is correct and is not a rollback:
        /// those chunks are byte-identical to what the CSG produces, so a layer
        /// half-migrated and left alone renders exactly as it did.
        void cancel();

        const VoxelizeJobStats& stats() const { return m_stats; }

        /// The LOD0 chunk box this job covers, inclusive. THE LAYER'S FOOTPRINT,
        /// handed out so the layer is described by the box the pass will actually
        /// walk rather than by a second rounding of the same world bounds -- two
        /// derivations is how a layer claims coverage of a chunk it never stored,
        /// which the compositor would then blend as air.
        void fineFootprint(uint32_t& minCx, uint32_t& minCy, uint32_t& minCz,
                           uint32_t& maxCx, uint32_t& maxCy, uint32_t& maxCz) const {
            const PageBox& box = m_box[0];
            minCx = box.minX; minCy = box.minY; minCz = box.minZ;
            maxCx = box.maxX; maxCy = box.maxY; maxCz = box.maxZ;
        }

    private:
        /// Writes one LOD0 chunk and declares it voxelized. False when the arena
        /// refused, which the caller retries rather than skipping.
        /// Makes every chunk of one LOD0 sector resident, encodes them as one
        /// container, and files it in the LAYER's store.
        ///
        /// ⚠️ THE SAME SHAPE AS runCoarseSector(), AND THAT IS THE POINT. Shift
        /// 22's LOD0 path went chunk by chunk and relied on ARENA PRESSURE to
        /// batch the encodes -- markWritten(Voxelized) made a chunk dirty and
        /// irreproducible, a full arena drove flushDirtyForSpace(), and the
        /// sector batch fell out. That worked, and it is what put irreproducible
        /// density in the global arena in the first place.
        ///
        /// Encoding straight into the layer needs none of it: the pass takes
        /// what the CSG evaluated, files it where the layer keeps it, and leaves
        /// the global page exactly as reproducible as it found it.
        bool runFineSector(uint32_t sectorIndex, CUstream stream);

        /**
         * @brief Makes one coarse sector's groups resident and encodes them.
         *
         * ══ WHY THE COARSE CASCADES DO NOT GO THROUGH THE ARENA-PRESSURE ROUTE ══
         *
         * At LOD0 the pass writes density and lets ordinary eviction compress it,
         * because L1 is where the pressure is and because a fine chunk may be
         * sculpted afterwards -- it has an edit path, so it has to live in the
         * arena like everything else.
         *
         * A coarse page has no edit path at all. `coarsePager.h` opens by saying
         * so: no codec, no bitstream, no debounce, no WriteSource, and a coarse
         * slot is ALWAYS evictable. Its pages are produced once, by this pass, and
         * are read-only forever after. Giving CoarsePager a dirty-tracking encode
         * machine to serve a producer that runs once would be more machinery than
         * the thing it drives.
         *
         * So the coarse route is a straight producer: pin a sector's groups,
         * evaluate them at the cascade's step, hand the batch to
         * DensityPager::encodeSectorNow(), unpin. One sector per step, bounded and
         * deterministic.
         */
        bool runCoarseSector(uint32_t lod, uint32_t sectorIndex, CUstream stream);

        /// The destination. See begin() -- this is the ownership change.
        VoxelLayer*   m_layer  = nullptr;

        DensityPager* m_pager  = nullptr;
        CoarsePager*  m_coarse = nullptr;
        SvoManager*   m_svo    = nullptr;
        const CascadeSectorSpace* m_space = nullptr;

        /// Chunks runFineSector() has pinned for the encode in progress, as
        /// {cx,cy,cz}. Released on every path out -- a pin leaked here strands an
        /// arena slot for the session, and the symptom is edits that stop working
        /// some minutes later, nowhere near this code.
        std::vector<std::array<int32_t, 3>> m_finePinned;

        VoxelizeJobConfig m_config;
        VoxelizeJobStats  m_stats;

        /// The footprint in each cascade's own page grid, as an inclusive box.
        /// Index 0 is chunks; 1 and 2 are coarse groups.
        struct PageBox {
            uint32_t minX = 0, minY = 0, minZ = 0;
            uint32_t maxX = 0, maxY = 0, maxZ = 0;
            bool empty = true;

            uint64_t count() const {
                return empty ? 0 : uint64_t(maxX - minX + 1) * (maxY - minY + 1)
                                                             * (maxZ - minZ + 1);
            }
        };
        PageBox m_box[SVO_MAX_LODS];

        // ── The cursor ───────────────────────────────────────────────────────
        //
        // ⚠️ IT WALKS SECTORS, NOT ROWS, and that is a throughput requirement
        // rather than a style. The banking batch is (sector, class): if the cursor
        // walked x-then-z-then-y, consecutive chunks would land in different
        // sectors and every batch would find one or two siblings instead of 64 --
        // which is exactly the shift-21 behaviour §0.12.10 measured losing.
        uint32_t m_lod = 0;
        uint32_t m_sectorCursor = 0;   ///< index into the cascade's sector list
        uint32_t m_slotCursor = 0;     ///< 0..63 within that sector

        /// The sectors this cascade has to visit, in ascending order. Built at
        /// begin() so a step never searches.
        std::vector<uint32_t> m_sectors[SVO_MAX_LODS];

        /// Groups pinned by the coarse sector in progress, so a failure path
        /// cannot leave the cascade's arena permanently pinned.
        std::vector<uint32_t> m_pinned;

        uint64_t m_totalPages = 0;
        uint64_t m_donePages  = 0;
        bool     m_complete   = true;
    };

} // namespace compute::svo
