/**
 * @file tieredBitstreamStore.h
 * @brief The one store slot, shared by the save format and the warm cache.
 *
 * ============================================================================
 * WHY THIS HAS TO EXIST, AND IT IS NOT A CONVENIENCE
 * ============================================================================
 *
 * `DensityPager` holds exactly ONE `IBitstreamStore*`. There are now two real
 * stores and they are not alternatives -- they serve different halves of the same
 * arena, decided per chunk by `BitstreamClass`:
 *
 *   Durable  WaterfallBitstreamStore. The SAVE: packet-backed, written through to
 *            disk, and it PINS every packet it holds because a chunk it loses
 *            sight of is reported as never authored and the user's stroke is
 *            replaced by procedural terrain.
 *   Warm     BitstreamArena. The L2 CACHE: pooled, budgeted, and deliberately
 *            allowed to forget, because a forgotten procedural chunk costs a CSG
 *            re-evaluation and nothing else.
 *
 * `EditorVoxelWorld::bringUpWaterfall()` installs the first one whenever packet
 * streaming is on. So without this class, banking procedural density into an L2
 * arena means DISPLACING the save format -- and `DensityPager::setStore()`'s own
 * contract says nothing is migrated and whatever the old store held is orphaned.
 * That is not a tuning mistake, it is every sculpted chunk in the session.
 *
 * This routes instead. One line per direction, and both are the class:
 *
 *     put(cls)  ->  cls == Durable ? durable : warm
 *     get()     ->  durable first, then warm
 *
 * ============================================================================
 * ⚠️ THE READ ORDER IS DURABLE FIRST, AND THE REASON IS STALENESS
 * ============================================================================
 *
 * A chunk can legitimately exist in both tiers, and the sequence that puts it
 * there is ordinary: the bake evaluates a region and its chunks are banked Warm,
 * then the user sculpts one of them and it is stored Durable. The warm copy is now
 * **the density before the stroke** -- a perfectly valid container holding the
 * wrong answer, which is the worst kind. Reading warm first would hand it back and
 * the stroke would vanish on the next fault-in with nothing reporting an error.
 *
 * Belt and braces, because a read order is a rule somebody can change: a Durable
 * put also ERASES the warm copy. After that the stale container does not exist to
 * be found, rather than existing and being outranked -- and the budget stops
 * paying to hold density that has been superseded.
 *
 * That erase is why the warm side is typed as a concrete `BitstreamArena*` and the
 * durable side as the interface. Forgetting is not something `IBitstreamStore`
 * can do (see bitstreamStore.h: it has no erase, deliberately, because for the
 * save format there is no such operation), so the tier that CAN forget is named
 * by the type that can.
 *
 * ============================================================================
 * DEVICE-FREE, AND IT DOES NOT OWN EITHER TIER
 * ============================================================================
 *
 * Pointers, not ownership. Both tiers outlive this by construction -- the
 * waterfall store is torn down by `shutdownWaterfall()` in a documented order and
 * the arena is the caller's -- and an owning composite would have to reproduce
 * that ordering discipline in a second place.
 */

#pragma once

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/bitstreamStore.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    struct TieredStoreStats {
        uint64_t durablePuts = 0;
        uint64_t warmPuts = 0;

        /// Durable puts that dropped a superseded warm copy of the same chunk.
        /// Each one is a container that would otherwise have sat in the cache
        /// holding density from before an edit -- see the header.
        uint64_t supersededWarm = 0;

        uint64_t durableHits = 0;
        uint64_t warmHits = 0;

        /// Neither tier had it. For a warm chunk that is the cache working as
        /// designed; for a durable one it means the save lost something.
        uint64_t misses = 0;

        /// Puts that arrived with no tier able to take them. MUST STAY ZERO --
        /// a Durable put with no durable tier configured is lost user work, so
        /// the fallbacks below exist and this counts the case where even they
        /// could not help.
        uint64_t dropped = 0;
    };

    /**
     * @brief Routes the pager's one store slot to the save and to the cache.
     *
     * Not thread-safe, like everything else in this layer.
     */
    class TieredBitstreamStore final : public IBitstreamStore {
    public:
        /**
         * @param durable where irreproducible bytes go. Null is allowed and is
         *        NOT silently tolerated: durable bytes then fall back to the warm
         *        tier, which can forget them, and the fallback is logged once
         *        because it turns the save format into a cache.
         * @param warm    where reproducible bytes go. Null means banking is off,
         *        and warm puts fall back to the durable tier -- safe, and it grows
         *        the save with density the scene already describes, so it is also
         *        logged.
         *
         * Both null is refused.
         */
        bool initialize(IBitstreamStore* durable, BitstreamArena* warm);
        void shutdown();

        /**
         * @brief Swaps the durable tier, KEEPING the warm one.
         *
         * The reason this exists rather than a second initialize(): the durable
         * tier is brought up and torn down on every grid change (the waterfall's
         * RAM tier is rebuilt with the packet space), while the warm cache is a
         * plain RAM budget that outlives all of that and has no reason to be
         * discarded with it.
         *
         * ⚠️ NOTHING IS MIGRATED, exactly as DensityPager::setStore() says of
         * itself, and for the same reason: the chunks the old tier held would have
         * to be decoded and re-encoded to move. The caller establishes that the
         * old tier is empty or that its indices have stopped meaning anything.
         *
         * Null is the FALLBACK case and not a teardown: pass the pager's own
         * store, or accept that durable bytes go to the cache (logged, loudly --
         * see put()). shutdown() is what teardown uses.
         */
        void setDurableTier(IBitstreamStore* durable) { m_durable = durable; }

        bool isReady() const { return m_durable != nullptr || m_warm != nullptr; }

        IBitstreamStore* durableTier() const { return m_durable; }
        BitstreamArena*  warmTier() const { return m_warm; }

        TieredStoreStats stats() const { return m_counters; }

        // ── IBitstreamStore ──────────────────────────────────────────────────

        /// Durable, per the seam's default. See bitstreamStore.h on the polarity.
        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                 BitstreamClass cls) override;

        /**
         * @brief The chunk's bytes from whichever tier holds them, DURABLE FIRST.
         *
         * ⚠️ The returned pointer's lifetime is the underlying tier's, and both
         * of them are "valid until the next get()" -- each returns a view into one
         * scratch buffer. `DensityPager::decodeInto()` uploads and is done before
         * anything else runs, which is the only usage either tier serves.
         */
        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;

        bool has(uint32_t macroIdx) const override;

        /// Both tiers' payload bytes. The save's share is `durableTier()`'s own
        /// figure; this sum is what the pager reports as `storedBytes`.
        size_t totalBytes() const override;

        /// Forwarded to both. For a world wipe -- and note what each tier means by
        /// it: the waterfall store WRITES BACK dirty packets before releasing
        /// them, while the arena simply forgets. Both are correct for what they
        /// hold.
        void clear() override;

    private:
        IBitstreamStore* m_durable = nullptr;
        BitstreamArena*  m_warm = nullptr;

        /// Logged-once flags for the two degraded configurations. A per-put log
        /// line would be one per chunk.
        bool m_warnedNoDurable = false;
        bool m_warnedNoWarm = false;

        mutable TieredStoreStats m_counters;
    };

} // namespace compute::svo
