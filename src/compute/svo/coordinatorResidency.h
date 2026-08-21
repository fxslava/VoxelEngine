#pragma once
/**
 * @file coordinatorResidency.h
 * @brief LOD0's slot choice, delegated to CascadeBudgetCoordinator.
 *
 * The adapter that makes the coordinator the residency master for the fine
 * cascade. It implements BOTH directions of the handoff:
 *
 *   IArenaResidency    arena -> coordinator: which slot does this chunk get?
 *   ICascadePageOwner  coordinator -> arena: may this one be taken?
 *
 * ── THE COORDINATOR'S "PAGE" IS THE ARENA'S SLOT ─────────────────────────────
 *
 * Not its device page, and the difference is load-bearing. DensityPager binds a
 * real page to a slot ONCE at bring-up and never moves it (`m_slotPages`), which
 * is what keeps a page index out of kernels launched two frames ago and what
 * keeps every LOD0 page inside `0..maxPages-1`, where the legacy mip pools can
 * still be addressed by it. Making the coordinator hand out real pages would
 * break both: the unified pool's free ring is shared, so a LOD0 page released
 * and re-acquired could come back numbered past maxPages, and `m_lodPools[1..2]`
 * would be indexed out of bounds.
 *
 * So the pool below is an INDEX SPACE, adopted at base zero with one entry per
 * slot and nothing ever dereferencing it. The coordinator allocates slots; the
 * slot's page stays exactly where it was.
 *
 * ── maxLod IS 1 UNTIL CoarsePager MIGRATES ───────────────────────────────────
 *
 * ⚠️ WHICH MEANS THE STRICT MIP PYRAMID IS INERT HERE, AND MUST BE. A one-level
 * chain has no ancestors, so `residentChildren` stays zero and every entry is a
 * leaf. That is correct rather than a shortcut: the coarse cascades still run
 * their own arenas, so their pages are not in this ledger, and a coordinator
 * told maxLod > 1 would try to fund ancestor chains out of an index space that
 * only has LOD0 slots in it. Priority ranking and ruthless eviction are live;
 * the pyramid switches on when the coarse cascades join.
 *
 * ── AND THE KEY IS STILL BUILT FROM A GRID INDEX ─────────────────────────────
 *
 * ⚠️ TRANSITIONAL. DensityArena is keyed by macroIdx, which is an index into a
 * FINITE grid -- exactly what governing rule 2 says has to die. This class
 * converts one to a PageKey and back using the grid dimensions, so the ledger
 * speaks chunk coordinates even though its client does not yet. When the arena
 * itself is re-keyed, this conversion is the only thing that has to go.
 */

#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/densityArena.h"

#include <cstdint>

namespace compute::svo {

    struct CoordinatorResidencyStats {
        /// chooseSlot() calls the coordinator answered with a slot, and refused.
        uint64_t grants   = 0;
        uint64_t refusals = 0;

        /// Refusals of chunks nobody asked for. Expected to be non-zero under a
        /// full cache and is NOT a fault: a dropped sibling is one I/O's worth of
        /// free data declined, not a miss.
        uint64_t opportunisticDrops = 0;

        /// ⚠️ MUST STAY ZERO. The coordinator believed a chunk was resident that
        /// the arena had already let go of -- the two ledgers have drifted, and
        /// from here the coordinator can hand out a slot somebody else holds.
        uint64_t desyncs = 0;
    };

    class CoordinatorResidency final : public IArenaResidency, public ICascadePageOwner {
    public:
        /**
         * @brief Takes over @p arena's slot choice.
         *
         * @param slotCount must equal the arena's, because a coordinator page is
         *        an arena slot and the two index spaces have to be the same size.
         */
        bool initialize(DensityArena* arena, uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                        uint32_t slotCount);
        void destroy();

        bool isReady() const { return m_arena != nullptr; }

        /// Opens a frame on the ledger: every page becomes a garbage candidate
        /// again. Pillar 2, and it is O(1).
        void beginFrame() { m_budget.beginFrame(); }

        /// A master reports this chunk on screen. Mirrors what the arena is told,
        /// because the coordinator ranks by visibility and would otherwise see an
        /// entirely invisible world and evict by rotation alone.
        bool noteVisible(uint32_t macroIdx) { return m_budget.noteVisible(keyOf(macroIdx)); }

        /// The coordinator itself, for a caller opening an AllocationTransaction.
        /// Safe before initialize(): an uninitialised coordinator refuses grants
        /// and its transaction depth is inert, so the caller writes one path.
        CascadeBudgetCoordinator& budget() { return m_budget; }

        // ── IArenaResidency ──────────────────────────────────────────────────
        uint32_t chooseSlot(uint32_t macroIdx, bool ignoreWorkingSetLock,
                            AcquireMode mode) override;
        void     onBound(uint32_t macroIdx, uint32_t slot) override;
        void     onUnbound(uint32_t macroIdx, uint32_t slot) override;

        // ── ICascadePageOwner ────────────────────────────────────────────────
        bool mayEvict(PageKey key) const override;
        void onPageRevoked(PageKey key, uint32_t pageIndex) override;

        PageKey  keyOf(uint32_t macroIdx) const;
        uint32_t macroOf(PageKey key) const;

        const CascadeBudgetCoordinator&  budgetView() const { return m_budget; }
        const CoordinatorResidencyStats& stats()      const { return m_stats; }

    private:
        DensityArena* m_arena = nullptr;

        /// Slots, not bytes. Adopted at base zero and never dereferenced -- see
        /// the file header.
        memory::UnifiedPagePool  m_slotSpace;
        CascadeBudgetCoordinator m_budget;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        CoordinatorResidencyStats m_stats;
    };

} // namespace compute::svo
