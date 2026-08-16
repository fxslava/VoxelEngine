/**
 * @file coarsePager.h
 * @brief Demand-based residency for the coarse cascades' uniform 32^3 pages.
 *
 * ══ THE BLOCKER §0.10.6 NAMED, AND WHY IT IS A SEPARATE CLASS ════════════════
 *
 * §0.9.9 said "DensityArena needs no change for this at all", because
 * kCoarsePageBytes is 32768 at every cascade and one slot therefore serves any
 * of them. That is true of the SLOT and false of the KEY: `DensityArena` maps a
 * uint32 to a slot, and a coarse page is identified by (cascade, groupIndex),
 * which is a different index space from the LOD0 macro index. One arena cannot
 * hold two things whose keys collide.
 *
 * The arena is key-agnostic, so the fix needs no change to it: ONE ARENA PER
 * COARSE CASCADE, each with its own pool and its own page table. This class is
 * that, plus the fill.
 *
 * ══ WHY THIS IS MUCH LESS THAN DensityPager, AND THE OBJECTIVE HIDES THAT ════
 *
 * A coarse page is CSG re-evaluated at the cascade's step. So there is:
 *
 *   * no codec           -- nothing is ever encoded
 *   * no bitstream       -- nothing is ever stored
 *   * no debounce        -- there is no encode to defer
 *   * no WriteSource     -- no write can ever be irreproducible
 *   * no dirty/eviction eligibility question at all
 *
 * A coarse slot is ALWAYS evictable, which is the whole reason the coarse
 * cascades can be paged on demand out of a pool a fraction of the world's size.
 * The pager reduces to: acquire a slot -> fill its page -> point the table at
 * it. Against DensityPager's three-state encode machine, two-hop readback,
 * pinned staging buffers and regenerator seam, this is a small class.
 *
 * ══ NOT FULL RESIDENCY, AND THE NUMBER THAT SAYS WHY ═════════════════════════
 *
 * LOD1 over the editor's 128x20x128 grid is 64x10x64 groups at 32 KiB each =
 * 1.28 GiB. Sizing the coarse pools for the group COUNT would spend more VRAM
 * than the paging work reclaimed. They are sized like the fine arena -- by what
 * is being looked at -- and groups page through them exactly as chunks page
 * through DensityArena.
 *
 * ⚠️ NOTHING IS PREFETCHED. A group becomes resident because somebody asked for
 * it: today that is VoxelBakePipeline building a job at a coarse cascade, which
 * is itself driven by the backlog. There is deliberately no radial prefetch and
 * no "fill the LOD2 shell at startup" pass -- that is exactly the full-residency
 * cost wearing a different hat, and it would arrive as a VRAM figure nobody
 * asked for.
 *
 * ══ THE FILL'S ONE VISIBLE BEHAVIOUR, STATED BECAUSE IT IS REAL ══════════════
 *
 * A coarse page re-evaluated from the CSG stack DOES NOT SEE FREEFORM SCULPT
 * DENSITY, which lives only in the fine cascade's bitstream. Distant geometry
 * therefore shows the procedural world and the near field the edited one. At a
 * 4 m step a stroke is mostly below the sampling resolution anyway, which is why
 * the developer accepted the trade (§0.8.5 decision 2) -- but it is a behaviour
 * and not an implementation detail.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    struct CoarsePagerConfig {
        /// Pages each coarse cascade's pool holds. Index 0 is unused -- LOD0 is
        /// the fine cascade and belongs to DensityPager.
        ///
        /// The defaults are a residency policy, not a capacity: 2,048 LOD1 pages
        /// is 64 MiB covering 16,384 chunks of world (a 64 m page each), and
        /// 1,024 LOD2 pages is 32 MiB covering 65,536 chunks. Together 96 MiB
        /// against the 1.28 GiB full LOD1 residency would have cost -- and
        /// against a fine arena that is 256 MiB for 8,192 chunks. That ratio is
        /// the migration's whole point restated as memory: the far field costs
        /// almost nothing because a page out there covers 64 chunks.
        uint32_t pagesPerCascade[SVO_MAX_LODS] = { 0, 2048, 1024 };
    };

    struct CoarsePagerStats {
        /// Groups made resident, per cascade: a slot taken and a fill launched.
        uint64_t fills[SVO_MAX_LODS]      = { 0 };
        /// Asks that were already resident and current. The hit rate.
        uint64_t hits[SVO_MAX_LODS]       = { 0 };
        /// Groups flipped back to COMPRESSED to make room.
        uint64_t evictions[SVO_MAX_LODS]  = { 0 };
        /// Asks refused because every slot was pinned. Non-zero means a job's
        /// group neighbourhood is larger than the cascade's pool.
        uint64_t arenaFull[SVO_MAX_LODS]  = { 0 };
        /// Resident groups re-filled because the world changed under them.
        uint64_t refills[SVO_MAX_LODS]    = { 0 };
    };

    enum class CoarseResidency : uint8_t {
        /// Resident and filled at the current world generation.
        AlreadyResident = 0,
        /// A slot was taken and a fill was issued on the caller's stream.
        Filled,
        /// Resident, but the world had changed since the fill, so it was
        /// re-issued. Distinct from Filled only for the statistics.
        Refilled,
        /// Every slot was pinned. The caller should defer, exactly as it does
        /// for DensityPager's ArenaFull.
        ArenaFull,
        /// Not initialised, cascade dormant, or the group is outside the table.
        Invalid,
    };

    const char* toString(CoarseResidency status);

    /**
     * @brief Residency and fill for one coarse cascade's pages.
     *
     * Not thread-safe. Driven from the tick that owns the bake pipeline, like
     * everything else in this layer.
     */
    class CoarsePager {
    public:
        /**
         * @param svo  must already have had initializeCoarseCascade() succeed
         *             for every cascade this is asked to page, because the pager
         *             reserves one page per slot and holds it forever.
         *
         * ⚠️ THE EVALUATOR IS OWNED, NOT BORROWED FROM RockModifierSystem, and
         * that is a correctness requirement rather than a layering preference.
         * CsgEvaluator holds ONE device chunk list and ONE program blob, and
         * reuses them across the groups of a dispatch -- which is safe only
         * because every upload and every launch goes on one stream and a stream
         * serialises. The coarse fill runs on the BAKE's stream and the edit
         * path runs on the main one, so sharing an evaluator would have two
         * callers interleaving inside the same scratch. That corruption surfaces
         * as one chunk's shape appearing in another chunk, minutes later, which
         * is the failure mode this codebase has spent two shifts on.
         *
         * The TREE is what has to be shared, and it is shared by being re-derived
         * from the same registry -- see setCsgTree(), which is cheap for exactly
         * the reason the editor already calls the fine path's version every frame.
         */
        bool initialize(CudaManager* cuda, SvoManager* svo,
                        const CoarsePagerConfig& config = {});
        void destroy();

        /**
         * @brief Re-derives the CSG tree the fills evaluate, and notices when it
         *        moved.
         *
         * Call once per frame beside RockModifierSystem::setCsgTree(), with the
         * same registry and context -- two evaluators over one scene, which is
         * what keeps the coarse field and the fine field the same field.
         *
         * ⚠️ THIS IS ALSO THE INVALIDATION. CsgTree::version() is bumped by any
         * structural or value change rebuild() observes, so a version that has
         * moved is exactly "every resident coarse page is now a snapshot of a
         * world that no longer exists". Deriving the invalidation from the tree
         * rather than from an edit callback means there is no edit path that can
         * forget to call it.
         */
        void setCsgTree(const entt::registry& registry, const CsgTreeContext& context);

        const CsgTree& csgTree() const { return m_csg.tree(); }

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        /// True when @p lod is being paged by this. False for LOD0 always.
        bool handles(uint32_t lod) const {
            return lod > 0 && lod < SVO_MAX_LODS && m_config.pagesPerCascade[lod] > 0
                && m_svo != nullptr && m_svo->coarseCascadeReady(lod);
        }

        /**
         * @brief Makes one coarse group's density readable by kernels.
         *
         * Acquires a slot, marks whatever it displaced COMPRESSED, zeroes the
         * page and issues the CSG evaluation at the cascade's step. All device
         * work goes on @p stream and nothing is waited on -- the page-table
         * flush is issued on the same stream, so a kernel queued after this on
         * that stream sees a consistent view. Same contract as
         * DensityPager::makeResident().
         *
         * @param outPageIndex the coarse page the group now occupies.
         */
        CoarseResidency makeResident(uint32_t lod, uint32_t groupIndex,
                                     uint32_t& outPageIndex, CUstream stream);

        /// Forwarded to the cascade's arena. A pinned group is never evicted,
        /// which is what keeps a job's own groups resident while it meshes them.
        bool pin(uint32_t lod, uint32_t groupIndex);
        bool unpin(uint32_t lod, uint32_t groupIndex);

        /**
         * @brief Declares every resident coarse page stale.
         *
         * ══ WHY INVALIDATION IS A GENERATION AND NOT A SET ═══════════════════
         *
         * A coarse page is a snapshot of the CSG stack over a volume, so any
         * change to the stack invalidates every page that saw it. Tracking WHICH
         * groups a given edit touched would mean projecting the edit's footprint
         * into three group spaces and keeping a dirty set per cascade -- and
         * would buy nothing, because a page is only ever re-filled when somebody
         * asks for it. A stale page nobody looks at costs zero either way.
         *
         * So the pager holds one counter, this bumps it, and makeResident()
         * compares. The cost of the blunt version is bounded by the coarse bakes
         * actually scheduled, which is the work the edit was going to cause
         * regardless.
         *
         * ⚠️ THE PAGES ARE NOT DROPPED. Their residency and their pins survive;
         * only the claim that their CONTENTS are current is withdrawn. Dropping
         * them would unpin pages a job in flight is meshing out of.
         */
        void invalidateFills();

        /// The generation makeResident() compares against. For tests.
        uint64_t fillGeneration() const { return m_fillGeneration; }

        /**
         * @brief Forgets which group is in which slot, KEEPING the slots and
         *        their pages.
         *
         * For a world wipe or a grid change. Same contract and same reasoning as
         * DensityPager::resetResidency(): an arena slot owns its page for the
         * session, and handing them back would be the early-reuse hazard the
         * design avoids by construction.
         *
         * ⚠️ THE CALLER MUST HAVE DRAINED THE DEVICE -- fills in flight are
         * writing into slots this is about to declare free.
         */
        void resetResidency();

        /// Advances the arenas' clocks. Call once per tick, beside the fine
        /// pager's update().
        void tick();

        const DensityArena* arena(uint32_t lod) const {
            return (lod > 0 && lod < SVO_MAX_LODS) ? &m_arena[lod] : nullptr;
        }
        const CoarsePagerStats& stats() const { return m_stats; }

        /// The coarse page a given slot of @p lod permanently owns.
        uint32_t pageForSlot(uint32_t lod, uint32_t slot) const {
            if (lod == 0 || lod >= SVO_MAX_LODS) return UINT32_MAX;
            return slot < m_slotPages[lod].size() ? m_slotPages[lod][slot] : UINT32_MAX;
        }

    private:
        /// Issues the CSG evaluation for one group into one page, on a stream.
        /// Returns false when there is nothing to evaluate against, in which
        /// case the page is left zeroed -- which is AIR, and is the correct
        /// answer for a world with no CSG stack rather than an error.
        bool fillGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        /// The fill. Owned for the scratch-aliasing reason in initialize().
        CsgEvaluator m_csg;

        /// The tree version the last setCsgTree() saw, so a change can be
        /// detected rather than assumed. Zero before the first call.
        uint64_t m_treeVersion = 0;

        CoarsePagerConfig m_config;
        CoarsePagerStats  m_stats;

        /// One arena per coarse cascade, keyed by GROUP INDEX. Index 0 unused.
        /// The arena needs no modification for this -- see the file header.
        DensityArena m_arena[SVO_MAX_LODS];

        /// slot -> the coarse page it owns for life, per cascade.
        std::vector<uint32_t> m_slotPages[SVO_MAX_LODS];

        /// slot -> the fill generation its contents were produced at. Compared
        /// against m_fillGeneration to decide whether a resident page is still
        /// telling the truth. See invalidateFills().
        std::vector<uint64_t> m_slotFillGen[SVO_MAX_LODS];

        /// ⚠️ STARTS AT 1 AND ZERO MEANS "NEVER FILLED", for the same reason
        /// DensityArena::kFirstTick and VoxelBakePipeline's residency epoch do:
        /// the slot vectors are value-initialised, so a generation of zero would
        /// read as though every slot had already been filled at the current one.
        uint64_t m_fillGeneration = 1;

        /// Scratch for the one-group fill, so a fault-in does not allocate.
        /// Members and not statics: nothing here is thread-safe and pretending
        /// otherwise invites it. Sized once at initialize().
        std::vector<RockChunkParams> m_fillParams;
        std::vector<ChunkRef>        m_fillRefs;
    };

} // namespace compute::svo
