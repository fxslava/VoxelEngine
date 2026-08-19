/**
 * @file bitstreamArena.h
 * @brief The L2 warm cache: compressed density, pooled, bounded, and forgettable.
 *
 * ============================================================================
 * WHAT THIS IS FOR, AND WHY IT IS NOT EITHER OF THE TWO STORES THAT EXIST
 * ============================================================================
 *
 * `DensityArena` is L1: 32768 bytes a slot, sized by the largest job, holding
 * density kernels can read right now. Everything else is either a bitstream or a
 * region of the CSG stack that can be evaluated again. Which of those two it is
 * decides what a fault-in COSTS, and until now the answer for procedural density
 * was always the expensive one:
 *
 *     L1 miss on a procedural chunk  ->  csg_eval_chunk_kernel over 32^3
 *     L1 miss on a bitstream-backed chunk  ->  a 4x4x4 decode
 *
 * The second is worth an order of magnitude and the pipeline was not able to
 * take it, because procedural density never reached a store at all: §0.4.2 made
 * eviction DISCARD it, on the correct reasoning that the scene describes it
 * exactly and storing it would grow the save file with how far the user flew.
 *
 * That reasoning is about the SAVE. This class is the other half of it: the same
 * bytes, held in RAM, never written to disk, and thrown away the moment they
 * cost more than they save. A cache rather than a record -- so it can be bounded,
 * and being bounded is what makes banking procedural chunks affordable at all.
 *
 *   HostBitstreamStore        one heap vector per chunk, unbounded, forever.
 *                             design.md §3.1's non-starter, and still is.
 *   WaterfallBitstreamStore   the SAVE FORMAT over the packet tiers. PINS every
 *                             packet it touches, deliberately, because losing
 *                             sight of a sculpted chunk is destroyed work.
 *   BitstreamArena (here)     pooled, budgeted, and ALLOWED TO FORGET.
 *
 * The third is not a better version of the other two. It is the only one of the
 * three that can hold something whose value is exactly "a decode is cheaper than
 * a re-evaluation", because that value is worth precisely nothing once the bytes
 * cost more RAM than the engine has to spare.
 *
 * ============================================================================
 * ⚠️ IT IS ONLY SAFE BECAUSE IT KNOWS WHAT IT MAY DROP
 * ============================================================================
 *
 * `IBitstreamStore::get()` has two answers, bytes or null, and null means "never
 * encoded" -- see bitstreamStore.h. A store that forgets is therefore a store
 * that reports chunks as never authored, which for a sculpted chunk is silent
 * data loss and for a procedural one is the correct answer with a rebuild
 * attached.
 *
 * So every entry carries a `BitstreamClass`, and eviction walks the WARM ones
 * only. A Durable entry is not a worse victim, it is not a victim: the arena
 * would sooner exceed its own budget (counted as `budgetOverruns`) than drop one.
 * Same polarity as DensityArena's one rule, one tier down, and for the same
 * reason.
 *
 * ============================================================================
 * THE POOL: SIZE CLASSES, BECAUSE THE ENTRIES ARE NEARLY ALL THE SAME SIZE
 * ============================================================================
 *
 * A one-chunk container is 44 bytes of header and TOC over a payload that
 * measures ~2.7 KiB for real terrain and 65,536 bytes for a chunk that does not
 * compress at all. Nine power-of-two classes from 512 B to 128 KiB span that,
 * and within a class every block is interchangeable and fixed-size -- so
 * allocation is a pop off a free list, release is a push, and THERE IS NO
 * FRAGMENTATION to compact. The same shape as `MeshBlockAllocator`'s size
 * classes, which measured 1.09x against a perfect allocator on real geometry.
 *
 * Blocks are carved from SEGMENTS -- one heap allocation per segment, held
 * through a unique_ptr so that growing the segment list never moves the bytes
 * a block address refers to. That is what makes a block address stable, and it
 * is why the segments are not one big growable vector.
 *
 * ⚠️ WHAT THE CLASSES COST, STATED RATHER THAN DISCOVERED. Two things, both
 * bounded and both exposed as numbers instead of claims:
 *
 *   * INTERNAL WASTE: an entry occupies its whole block, so `heldBytes` exceeds
 *     `storedBytes` by up to 2x per entry (in practice far less -- read the two
 *     against each other rather than trusting this sentence).
 *   * RETAINED FREE BLOCKS: releasing a block returns it to its class's free
 *     list, not to the heap, so a class that was busy and is now idle keeps its
 *     segments. Bounded by `kSizeClassCount * segmentBytes` -- 2.25 MiB at the
 *     default 256 KiB segment -- and visible as `pooledBytes` against
 *     `heldBytes`.
 *
 * ============================================================================
 * DEVICE-FREE, ON PURPOSE
 * ============================================================================
 *
 * Not one line of CUDA. The bytes arrive from the encoder's readback already in
 * host memory and leave through `get()` on their way to a device upload, so
 * everything this class decides -- which block, which victim, whether the budget
 * allows it -- is decidable on a machine with no GPU. Same discipline as
 * densityArena, packetSpace and packetContainer, and for the same reason: an
 * eviction policy that drops the wrong entry produces a world of correct
 * geometry with a chunk of it silently re-derived, and the test for that must
 * not need a card.
 */

#pragma once

#include "compute/svo/bitstreamStore.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    /// Size classes, 512 B to 8 MiB by doubling.
    ///
    /// ⚠️ THE TOP CLASS IS SIZED BY THE SECTOR, NOT BY THE CHUNK, AND THAT IS
    /// WHAT MOVED IT FROM 128 KiB. An entry used to be one chunk's container, so
    /// the worst case was 24 B header + 20 B TOC + 65,536 B of uncompressed
    /// payload = 65,580 and 128 KiB covered it with room to spare. Entries are now
    /// 4x4x4 SECTORS (sectorSpace.h): 64 chunks, one container, and the worst case
    /// is 24 + 64*20 + 64*65,536 = 4,195,608 bytes. A class table that still
    /// stopped at 128 KiB would REFUSE such a container -- `oversizeRejects`,
    /// which the field's own comment says must stay zero -- and refusing to store
    /// a voxelized sector is losing it outright, because nothing can rebuild one.
    ///
    /// Real terrain is nowhere near that: §0.12.5 measured 1,970 B for a chunk, so
    /// a dense sector lands around 126 KiB and an air sector around 7 KiB. The top
    /// classes exist for the pathological case and are expected to stay empty --
    /// which costs nothing, because a class with no allocation has no segment.
    /// static_assert'd against kPagesPerSector in the .cpp.
    static constexpr uint32_t kBitstreamSizeClasses  = 15;
    static constexpr size_t   kBitstreamMinBlockBytes = 512;
    static constexpr size_t   kBitstreamMaxBlockBytes =
        kBitstreamMinBlockBytes << (kBitstreamSizeClasses - 1);   // 128 KiB

    struct BitstreamArenaConfig {
        /**
         * @brief Pool bytes before warm entries start being dropped.
         *
         * 64 MiB against the ~2.7 KiB a real chunk encodes to is on the order of
         * 24,000 banked chunks -- far more than any camera's working set and far
         * less than a world. Sized to be the thing the warm cache is: generous
         * enough that a session's revisits hit it, small enough that it is a
         * budget rather than a leak.
         *
         * ⚠️ A CEILING ON WARM BYTES, NOT ON THE ARENA. Durable and Voxelized
         * entries are never dropped to honour it, so a store holding either can
         * exceed this. `budgetOverruns` counts exactly that.
         *
         * ⚠️ AND A VOXELIZED LAYER IS EXPECTED TO EXCEED IT, WHICH IS WHY THE
         * DEFAULT MOVED TO 1 GiB. Voxelizing a layer makes the L2 tier the ONLY
         * copy of that layer's density at every cascade, so the tier's size stops
         * being a cache policy and becomes the layer's own footprint: the editor's
         * 128x20x128 grid is 327,680 chunks, and at §0.12.5's measured 1,970 B a
         * chunk a world-covering layer is ~615 MiB at LOD0 plus ~86 MiB across the
         * two coarse cascades. A budget under that would produce a `budgetOverrun`
         * per sector and grow to the same figure anyway, having logged about it
         * several thousand times.
         *
         * A real layer covers a fraction of the world and costs a fraction of
         * that. The number the user is shown before the pass runs is computed
         * from the layer's OWN bounds, not from this -- see the voxelize dialog,
         * whose whole reason for existing is that this must never be a surprise.
         */
        size_t budgetBytes = 1024ull * 1024 * 1024;

        /**
         * @brief Bytes per segment -- i.e. the granularity the pool grows in.
         *
         * Also, exactly, the per-class retained-free-block waste: see the header.
         * A class whose blocks are LARGER than this gets one block per segment,
         * which is correct rather than a special case -- a 128 KiB entry is rare
         * enough that a dedicated allocation for it is the right answer.
         */
        size_t segmentBytes = 256ull * 1024;
    };

    struct BitstreamArenaStats {
        uint32_t entries = 0;
        uint32_t warmEntries = 0;
        uint32_t durableEntries = 0;

        /// Entries holding a VOXELIZED layer's sectors. Never dropped, exactly
        /// like durable ones, and separated from them because they answer a
        /// different question: durable bytes here are a misrouting (they belong
        /// in the waterfall, see budgetOverruns), while voxelized bytes here are
        /// the design. Reading the two together is what tells "the cache is
        /// holding a voxelized layer" from "somebody is filing save data in the
        /// cache".
        uint32_t voxelizedEntries = 0;

        /// Container bytes the entries actually hold. This is what totalBytes()
        /// reports, so that the pager's `storedBytes` keeps meaning what it did.
        size_t storedBytes = 0;

        /// Block bytes charged to those entries. Against storedBytes this is the
        /// size classes' internal waste, measured rather than asserted.
        size_t heldBytes = 0;

        /// Segment bytes the process is holding, including free blocks. Against
        /// heldBytes this is the retained-free-block waste -- see the header.
        size_t pooledBytes = 0;

        uint64_t puts = 0;
        uint64_t replacements = 0;   ///< puts that overwrote an existing entry.
        uint64_t hits = 0;           ///< get() found the chunk.
        uint64_t misses = 0;         ///< ...and did not. NOT an error: see the header.

        /// Warm entries dropped to stay inside the budget. Each one is a future
        /// CSG re-evaluation, which is the price of the bound and is meant to be
        /// non-zero in a session that flies a long way.
        uint64_t warmEvictions = 0;

        /**
         * @brief Times the budget was exceeded because only Durable entries were
         *        left to drop.
         *
         * THE SAFETY RULE FIRING, and the one number here that is a problem
         * rather than a cost. Durable bytes belong in the waterfall store, which
         * writes them through to disk; reaching them here means either a caller
         * is filing save-format bytes in the cache, or the budget is smaller than
         * what the user has sculpted. Counted rather than asserted so a shipping
         * build degrades into using more RAM instead of losing a brush stroke.
         */
        uint64_t budgetOverruns = 0;

        /// Entries refused for exceeding the largest size class. Must stay zero:
        /// the top class is sized for the codec's worst case, so a non-zero value
        /// means the encoder produced a container it says is impossible.
        uint64_t oversizeRejects = 0;
    };

    /**
     * @brief A pooled, budgeted store for compressed chunks that may be dropped.
     *
     * Not thread-safe, like everything else in this layer: driven from the tick
     * that owns the pager.
     */
    class BitstreamArena final : public IBitstreamStore {
    public:
        BitstreamArena() = default;
        ~BitstreamArena() override = default;

        BitstreamArena(const BitstreamArena&) = delete;
        BitstreamArena& operator=(const BitstreamArena&) = delete;

        void initialize(const BitstreamArenaConfig& config = {});

        /// Drops every entry and gives the pool back to the heap. Distinct from
        /// clear(), which keeps the segments for reuse -- see the definitions.
        void shutdown();

        const BitstreamArenaConfig& config() const { return m_config; }
        BitstreamArenaStats stats() const;

        // ── IBitstreamStore ──────────────────────────────────────────────────

        /// Stores @p macroIdx as DURABLE. See bitstreamStore.h on the polarity:
        /// a caller that does not say which kind of bytes these are gets the
        /// answer that cannot lose anything.
        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                 BitstreamClass cls) override;

        /**
         * @brief The chunk's bytes, or null when the arena is not holding them.
         *
         * ⚠️ THE POINTER IS VALID UNTIL THE NEXT CALL TO get(). It is a view
         * into one scratch vector, copied out of the pool -- the same contract
         * WaterfallBitstreamStore::get() has, and for a related reason: the bytes
         * live in a block, the interface hands out a std::vector, and a store
         * whose pool can never be relocated is a store that can never be
         * compacted. DensityPager::decodeInto() uploads them and is finished with
         * them before anything else runs, which is the only usage there is.
         *
         * ALSO REFRESHES THE ENTRY'S HEAT, which is why the members behind it are
         * mutable. A read is the whole evidence this cache has about what is
         * worth keeping; dropping the entry a fault-in just used would be a cache
         * that evicts precisely what it is about to be asked for again.
         */
        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;

        bool has(uint32_t macroIdx) const override;

        /// Container bytes across every entry -- storedBytes, not heldBytes. The
        /// pager reports this as its own `storedBytes` and tests compare it
        /// against the encoder's output, so it has to be the payload figure and
        /// not the pool's.
        size_t totalBytes() const override;

        /// Forgets every entry and returns their blocks to the free lists. The
        /// SEGMENTS are kept: a world change refills this immediately, and giving
        /// the pool back only to allocate it again is churn. shutdown() is the
        /// one that actually releases.
        void clear() override;

        // ── Beyond the interface ─────────────────────────────────────────────

        /// Drops one entry whatever its class. For a chunk whose density has
        /// changed in a way that makes the stored bytes wrong -- the caller
        /// knowing that is the only way this class could.
        /// @return false when nothing was stored for @p macroIdx.
        bool erase(uint32_t macroIdx);

        /// @return false when @p macroIdx is not held; otherwise @p outClass is
        ///         set. Two answers rather than a defaulted return, because
        ///         "absent" and "warm" are the two things a caller must never
        ///         confuse here.
        bool classOf(uint32_t macroIdx, BitstreamClass& outClass) const;

        /**
         * @brief Moves an entry between classes without touching its bytes.
         *
         * FOR EXACTLY ONE EVENT: a layer that existed only in RAM has just been
         * written to a `.voxel`, so every sector of it stopped being
         * irreplaceable and became re-readable. Before the save those entries are
         * `Voxelized` and this arena may not drop one; after it they are `Warm`
         * and it may. Doing that by re-putting each container would copy the whole
         * layer through the pool a second time for a bookkeeping change.
         *
         * WARNING: DEMOTING TO Warm IS A PROMISE. It says something else can
         * produce these bytes. Making it while nothing can is silent data loss the
         * moment the budget bites, which is why the only caller is the one that
         * has just finished writing the file.
         *
         * @return false when @p macroIdx is not held.
         */
        bool setClass(uint32_t macroIdx, BitstreamClass cls);

        /// Container bytes stored for @p macroIdx, or 0 when it is not held.
        /// For the L2 debug view, which needs a per-entry size and must not pay
        /// a `get()` -- that would copy every container into the scratch vector
        /// to read one integer off each.
        size_t bytesOf(uint32_t macroIdx) const;

        /// Entries held, coldest warm entry first, then the durable ones in an
        /// unspecified order. For tests and the metrics panel.
        std::vector<uint32_t> heldChunks() const;

        /**
         * @brief Called with a key the instant the budget drops it.
         *
         * ══ ⚠️ WITHOUT THIS, A BOUNDED L2 MAKES `hasPage()` LIE ══════════════
         *
         * `SectorBitstreamStore` mirrors each sector's occupancy so that "do you
         * hold this page" costs eight bytes instead of a 126 KiB container copy
         * (see its header). The mirror is correct for as long as nothing leaves
         * the pool behind its back -- which was true while every entry a layer
         * filed was `Voxelized`, i.e. never a victim.
         *
         * A FILE-BACKED layer files `Warm`, because its bytes can be read again
         * from the `.voxel` on disk, and that is the whole reason radius
         * streaming into L2 is bounded rather than a one-way accumulation. So
         * entries now DO leave, and a mirror that did not hear about it would
         * report a page as stored, hand the decoder a sector the pool no longer
         * has, and composite the chunk as air -- a hole in the world several
         * minutes after the eviction that caused it.
         *
         * Fired ONLY for budget evictions. A `put()` that replaces an entry and
         * an explicit `erase()` are the caller's own doing and it already knows;
         * announcing those would make every re-put look like a loss.
         */
        void setEvictionCallback(std::function<void(uint32_t)> callback) {
            m_onEvict = std::move(callback);
        }

        /**
         * @brief Recomputes every derived figure from the entries and the pool
         *        and reports whether the maintained ones agreed.
         *
         * Same role as DensityArena::validateIndices(): the counters are
         * ADJUSTED rather than derived, so a missed adjustment does not crash,
         * it makes the numbers drift. This is the oracle -- every block accounted
         * for exactly once across the entries and the free lists, the LRU list
         * walkable and containing exactly the warm entries, and the byte totals
         * matching a full pass.
         *
         * @return true when everything agreed.
         */
        bool validate() const;

        /// The size class a container of @p bytes lands in, or UINT32_MAX when it
        /// is past the largest. Public because the sizing is a property worth
        /// testing directly rather than through a put().
        static uint32_t sizeClassFor(size_t bytes);

        /// Block bytes of @p sizeClass.
        static size_t blockBytesFor(uint32_t sizeClass);

    private:
        /// One heap allocation, carved into blocks of one class's size. Held
        /// through a unique_ptr so the segment list can grow without moving any
        /// block a live entry points at.
        struct Segment {
            std::vector<uint8_t> bytes;
        };

        struct SizeClass {
            size_t blockBytes = 0;
            uint32_t blocksPerSegment = 0;

            std::vector<std::unique_ptr<Segment>> segments;

            /// Block ids (segment * blocksPerSegment + index) that nothing holds.
            /// A stack: the most recently released block is the warmest in cache,
            /// which costs nothing to prefer.
            std::vector<uint32_t> freeBlocks;

            uint32_t blocksTotal = 0;
        };

        struct Entry {
            uint32_t sizeClass = UINT32_MAX;
            uint32_t block = UINT32_MAX;
            uint32_t bytes = 0;              ///< the container's real length
            BitstreamClass cls = BitstreamClass::Durable;

            /// Warm-LRU links, by macro index. kNoChunk at the ends. Durable
            /// entries are not members and hold kNoChunk in both.
            uint32_t lruPrev = UINT32_MAX;
            uint32_t lruNext = UINT32_MAX;
        };

        static constexpr uint32_t kNoChunk = UINT32_MAX;

        uint8_t* blockPtr(const SizeClass& sc, uint32_t block) const;

        /// Takes a block of @p sizeClass, evicting warm entries and growing the
        /// pool as the budget allows. ALWAYS SUCCEEDS: the last resort is a
        /// segment past the budget, counted as a `budgetOverrun`, because the
        /// alternative is refusing to store somebody's save data.
        uint32_t allocBlock(uint32_t sizeClass);
        void releaseBlock(uint32_t sizeClass, uint32_t block);

        /// Adds one segment to @p sizeClass.
        void growClass(uint32_t sizeClass);

        /// Drops the coldest warm entry. False when there is none -- i.e. every
        /// entry left is Durable, which is what budgetOverruns records.
        bool evictColdestWarm();

        void lruUnlink(uint32_t macroIdx, Entry& e);
        void lruPushBack(uint32_t macroIdx, Entry& e);
        void lruTouch(uint32_t macroIdx, Entry& e) const;

        /// Drops @p macroIdx's entry, returning its block. The map iterator is
        /// invalidated; callers must not hold one across this.
        void dropEntry(uint32_t macroIdx);

        BitstreamArenaConfig m_config;

        std::vector<SizeClass> m_classes;

        // ====================================================================
        // MUTABLE, AND ALL FOR ONE REASON: get() IS A READ THAT UPDATES HEAT.
        //
        // IBitstreamStore::get() is const, and const is right -- a fault-in does
        // not change what the store HOLDS. It does change what the store should
        // KEEP, and an LRU that only learns from writes ranks by age of
        // insertion, which for a warm cache is very nearly the opposite of the
        // answer: the chunks written longest ago are the ones a camera returning
        // to a region is about to ask for.
        //
        // WaterfallBitstreamStore has the same shape for its scratch buffer and
        // its counters. This adds the map and the list heads, because the touch
        // has to reach the entry.
        // ====================================================================
        mutable std::unordered_map<uint32_t, Entry> m_entries;
        mutable uint32_t m_lruHead = kNoChunk;   ///< coldest warm entry
        mutable uint32_t m_lruTail = kNoChunk;   ///< hottest
        mutable BitstreamArenaStats m_counters;

        /// What get() returns a pointer into. See its contract.
        mutable std::vector<uint8_t> m_view;

        /// See setEvictionCallback(). Not mutable: get() refreshes heat but
        /// never drops anything, so nothing on a const path can fire this.
        std::function<void(uint32_t)> m_onEvict;
    };

} // namespace compute::svo
