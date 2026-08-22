#pragma once
/**
 * @file cascadeBudgetCoordinator.h
 * @brief Who holds a page of the UnifiedPagePool, and who loses one when it runs out.
 *
 * The pool is one region shared by every cascade, so "is there room" is no longer
 * a question any single pager can answer. This class owns the ledger --
 * PageKey -> page -- and is the only thing that acquires or releases from the
 * pool.
 *
 * ── THE KEY IS A CHUNK COORDINATE, NOT A GRID INDEX ─────────────────────────
 *
 * The world is infinite, so nothing may be keyed by an index into a finite grid.
 * A PageKey is 20 signed bits each of chunk X/Y/Z plus a 4-bit cascade, packed
 * into one uint64 -- +/-524,288 chunks per axis, which is +/-16,777 km at 32 m
 * chunks. The packing is bit-identical to the GPU spatial hash table's key,
 * deliberately: that table is rebuilt from this ledger, and a second packing
 * would be a second thing to get wrong.
 *
 * ── PRIORITY, NOT RECENCY ────────────────────────────────────────────────────
 *
 * There is no LRU here and no last-touched timestamp. A page is either VISIBLE
 * this frame or it is a garbage candidate, and visibility means exactly one
 * thing: a master named it, or something requested it, since the last
 * beginFrame(). Ties inside a cascade are broken by a rotation cursor.
 *
 * Eviction runs finest-cascade-first, in two passes:
 *
 *   pass 1   invisible pages, LOD0 upward
 *   pass 2   visible pages, LOD0 upward        (the ruthless pass)
 *
 * The second pass preserves the horizon: a distant LOD10 page covers 64x the
 * world of a LOD0 one, so giving up a visible near-field chunk costs one blocky
 * chunk while giving up the horizon costs a hole in the skyline.
 *
 * ── THE STRICT MIP PYRAMID ───────────────────────────────────────────────────
 *
 * If a page is resident, every coarser ancestor up to the root cascade is
 * resident. Two mechanisms, and BOTH are required:
 *
 *   requestPage()  ensures the whole ancestor chain before allocating the page
 *                  itself, and either the chain succeeds or it is rolled back
 *                  and the request refused. A partial chain is the one state a
 *                  sampler walking parents cannot read.
 *
 *   residentChildren  a page is evictable ONLY at zero. The cascade-major victim
 *                  order already exhausts a page's children before reaching it,
 *                  so this covers the candidates the scan SKIPS -- one immune
 *                  under a transaction, or visible in a pass not taking visible
 *                  pages -- which the order alone cannot.
 *
 * ⚠️ THE DIRECTIONAL RULE ALONE DOES NOT ENFORCE THE PYRAMID.
 * `victim.lod <= requestingLod` permits a LOD5 request to evict a LOD5 page; if
 * that page has a resident LOD4 child, the pyramid now has a hole in the middle
 * and the child's ancestor chain is broken.
 *
 * ── COARSE-FIRST ALLOCATION, FINE-FIRST EVICTION ─────────────────────────────
 *
 * requestPage() funds ancestors before descendants; evictOne() takes cascade 0
 * before cascade 1, and visible pages only within the cascade it is already in.
 * Under pressure the world goes blurry, never holey.
 *
 * ── THE DIRECTIONAL RULE ─────────────────────────────────────────────────────
 *
 * A victim is never COARSER than the cascade asking:
 *
 *     victim.lod <= requestingLod, audited by directionViolations, which must
 *     stay zero.
 *
 * The forbidden direction is the bake-evict loop: a fine request steals a coarse
 * page, the scout re-requests it on the very next march because the horizon is
 * still on screen, and the two cascades trade one page forever.
 *
 * The strict `<` additionally forbids a cascade from recycling its OWN pages,
 * which is unusable: LOD0 is the finest cascade, so under it no LOD0 request
 * could evict anything and the first LOD0 pages to land would hold them for the
 * life of the process. Same-cascade recycling cannot loop -- it touches no other
 * cascade's residency -- so `<=` is the enforced invariant.
 *
 * Not thread-safe. Driven from the tick that owns density paging, inside PHASE 1.
 */

#include "compute/memory/unifiedPagePool.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    // ========================================================================
    // THE KEY
    // ========================================================================

    /// (cx, cy, cz, lod) in one word. See the header note on the packing.
    using PageKey = uint64_t;

    inline constexpr uint32_t kPageKeyCoordBits = 20u;
    inline constexpr int32_t  kPageKeyCoordMin  = -(1 << (kPageKeyCoordBits - 1));       // -524288
    inline constexpr int32_t  kPageKeyCoordMax  =  (1 << (kPageKeyCoordBits - 1)) - 1;   //  524287
    inline constexpr uint64_t kPageKeyCoordMask = (1ull << kPageKeyCoordBits) - 1ull;

    /// A key no chunk produces: the coordinate field is full and the cascade is
    /// the invalid nibble, mirroring kPageIdNone's habit of being unreachable
    /// rather than merely unused.
    inline constexpr PageKey kInvalidPageKey = 0xFFFFFFFFFFFFFFFFull;

    /// Recovers a signed coordinate from the low 20 bits of @p field.
    inline constexpr int32_t signExtend20(uint64_t field) {
        const int32_t raw = static_cast<int32_t>(field & kPageKeyCoordMask);
        return (raw & (1 << (kPageKeyCoordBits - 1)))
                   ? (raw | ~static_cast<int32_t>(kPageKeyCoordMask))
                   : raw;
    }

    inline constexpr PageKey makePageKey(int32_t cx, int32_t cy, int32_t cz, uint32_t lod) {
        return  ((static_cast<PageKey>(cx) & kPageKeyCoordMask)      )
             |  ((static_cast<PageKey>(cy) & kPageKeyCoordMask) << 20)
             |  ((static_cast<PageKey>(cz) & kPageKeyCoordMask) << 40)
             |  ((static_cast<PageKey>(lod) & 0xFull)           << 60);
    }

    inline constexpr int32_t  pageKeyX(PageKey k)   { return signExtend20(k); }
    inline constexpr int32_t  pageKeyY(PageKey k)   { return signExtend20(k >> 20); }
    inline constexpr int32_t  pageKeyZ(PageKey k)   { return signExtend20(k >> 40); }
    inline constexpr uint32_t pageKeyLod(PageKey k) { return static_cast<uint32_t>((k >> 60) & 0xFull); }

    /**
     * @brief The key of the group one cascade coarser that contains @p k.
     *
     * ⚠️ ARITHMETIC SHIFT, AND IT HAS TO BE. A coarse group is a FLOOR halving of
     * the chunk coordinate, so chunks -1 and -2 must land in the same parent as
     * 0 and 1 do not. `-1 >> 1 == -1` and `-3 >> 1 == -2` give exactly that;
     * dividing by two would round toward zero and fold two different parents
     * together across the origin -- geometry from one side of the world axis
     * appearing on the other.
     */
    inline constexpr PageKey parentKeyOf(PageKey k) {
        return makePageKey(pageKeyX(k) >> 1, pageKeyY(k) >> 1, pageKeyZ(k) >> 1,
                           pageKeyLod(k) + 1u);
    }

    inline constexpr bool pageKeyCoordInRange(int32_t c) {
        return c >= kPageKeyCoordMin && c <= kPageKeyCoordMax;
    }

    // ========================================================================

    /**
     * @brief The pager on the other side of a cascade's pages.
     *
     * DensityPager registers as cascade 0 and CoarsePager as 1..max.
     */
    class ICascadePageOwner {
    public:
        virtual ~ICascadePageOwner() = default;

        /**
         * @brief May this page be taken right now?
         *
         * Where THE ONE RULE lives: a page whose density is the only copy of
         * irreproducible user work is not a worse candidate than the others, it is
         * ineligible, and so is a pinned page. Returning false costs a scan step;
         * returning true wrongly costs the user their work.
         */
        virtual bool mayEvict(PageKey key) const = 0;

        /**
         * @brief The page is gone: flip the page table entry and drop the record.
         *
         * Called AFTER the ledger entry has been erased and the page returned to
         * the pool, so an implementation may query the coordinator freely. It must
         * not acquire a page of its own from inside the callback.
         */
        virtual void onPageRevoked(PageKey key, uint32_t pageIndex) = 0;
    };

    struct CascadeBudgetConfig {
        /**
         * @brief Cascades in the chain. Levels are 0 .. maxLod-1, and maxLod-1 is
         *        the ROOT level: it has no parent and terminates every chain.
         *
         * Configurable because the depth is a VRAM decision -- a shallower chain
         * is a smaller permanently-resident root set.
         */
        uint32_t maxLod = SVO_MAX_LODS;

        /**
         * @brief Ceiling on the pages one cascade may hold. Zero means no ceiling.
         *
         * A quota is not a reservation: it does not hold pages back for a cascade
         * that is not asking. It only decides who pays when a cascade at its
         * ceiling wants one more -- itself, rather than the cascades below it.
         */
        uint32_t maxPagesPerCascade[SVO_MAX_LODS] = { 0 };

        /**
         * @brief Whether pass 2 may take a page that is on screen.
         *
         * Off, an exhausted pool refuses the request and the world draws with what
         * it has -- degraded and stable. On, the near field gives way to the
         * horizon.
         */
        bool ruthlessEviction = true;

        /**
         * @brief Free pages an Opportunistic request must LEAVE BEHIND.
         *
         * "Abundant space", as a number. Zero lets an unrequested sibling take
         * the last free page in the pool, which is not abundance -- the next
         * chunk something actually asks for then has to evict to get in.
         *
         * ⚠️ UNMEASURED. The caller sets it; there is no principled default
         * because the right reserve depends on how bursty the requested stream
         * is, which is a per-scene property nobody has profiled yet.
         */
        uint32_t opportunisticReserve = 0;
    };

    /**
     * @brief Whether a request may take a page away from somebody else.
     *
     * Normal is the streaming path: a free page, or the full priority order --
     * invisible first, then the ruthless pass.
     *
     * Opportunistic is for pages NOBODY ASKED FOR. When one I/O brings back a
     * whole sector, the siblings of the requested chunk are free to keep and
     * worthless to fight for: they are inserted only while the cache has room
     * to spare, and dropped otherwise. An opportunistic request NEVER evicts,
     * so it cannot cost a page that something actually asked for -- which is
     * exactly the bug that reverted the first attempt at this wiring, where a
     * sector fault-in evicted the siblings it had itself just decoded.
     */
    enum class RequestMode : uint8_t {
        Normal = 0,

        /// A free page or nothing. Never evicts, and never touches the reserve.
        Opportunistic,

        /**
         * @brief A free page, or an INVISIBLE one. Never a page on screen.
         *
         * The middle ground the sibling path wants. A packet is a 4x4x4 spatial
         * cube, so the 63 chunks that arrive alongside the one that was asked for
         * are exactly the player's movement horizon -- worth displacing cold
         * pages for, never worth displacing the working set for.
         *
         * ⚠️ THE INVARIANT IS "UNREQUESTED NEVER COSTS REQUESTED", AND THIS KEEPS
         * IT: a chunk visible this frame was requested this frame, by definition
         * of how visibility is stamped. Restricting the search to invisible pages
         * is therefore the same guarantee Opportunistic gives, spent on a larger
         * candidate set rather than surrendered.
         */
        ReplaceInvisible,
    };

    enum class PageGrant : uint8_t {
        /// Already held; @p outPage is it, and it is now visible.
        AlreadyResident = 0,
        /// Free pages served the whole chain.
        Granted,
        /// At least one page in the chain came from a victim.
        GrantedByEviction,
        /// The chain could not be completed. Nothing was kept: see the rollback
        /// note on requestPage(). The caller defers; it does not force.
        Denied,
    };

    const char* toString(PageGrant grant);

    /// What one eviction cost, for the caller that has to undo it.
    struct EvictedPage {
        PageKey  key        = kInvalidPageKey;
        uint32_t lod        = UINT32_MAX;
        uint32_t pageIndex  = memory::kInvalidPage;
        bool     wasVisible = false;

        bool valid() const { return lod < SVO_MAX_LODS; }
    };

    struct CascadeBudgetStats {
        uint64_t requests[SVO_MAX_LODS] = { 0 };
        uint64_t grants[SVO_MAX_LODS]   = { 0 };
        uint64_t denials[SVO_MAX_LODS]  = { 0 };

        /// Requests that were already resident.
        uint64_t hits = 0;

        /// Pages inserted to complete somebody else's ancestor chain, and the
        /// chains that failed and were unwound. A climbing rollback count with
        /// flat grants is a pool too small to hold a chain, which presents as
        /// "nothing loads" rather than as thrash.
        uint64_t ancestorGrants = 0;
        uint64_t rollbacks      = 0;
        uint64_t rolledBackPages = 0;

        /// Evictions by VICTIM cascade, and how many were on screen.
        uint64_t evictions[SVO_MAX_LODS] = { 0 };
        uint64_t ruthless[SVO_MAX_LODS]  = { 0 };

        /// Candidates the victim search skipped for holding resident children.
        /// This is the pyramid being enforced, counted.
        uint64_t pyramidSkips = 0;

        /// Evictions forced by a cascade quota rather than by an empty pool.
        uint64_t quotaEvictions = 0;

        uint64_t searches  = 0;
        uint64_t scanSteps = 0;

        /// Victims coarser than their requester. MUST STAY ZERO.
        uint64_t directionViolations = 0;

        uint32_t residentPages[SVO_MAX_LODS] = { 0 };
        uint32_t visiblePages[SVO_MAX_LODS]  = { 0 };
    };

    /**
     * @brief The bridge between DensityPager (LOD0) and CoarsePager (LOD1..max).
     */
    class CascadeBudgetCoordinator {
    public:
        void initialize(memory::UnifiedPagePool* pool, const CascadeBudgetConfig& config = {});

        /// Returns every page to the pool without notifying the owners.
        void reset();

        void setOwner(uint32_t lod, ICascadePageOwner* owner);

        /// Opens a frame: every page becomes a garbage candidate again. O(1).
        void beginFrame();

        /**
         * @brief A master reports this page on screen.
         * @return false if it holds no page, in which case the report is a
         *         REQUEST and belongs in requestPage().
         */
        bool noteVisible(PageKey key);

        bool isVisible(PageKey key) const;

        /**
         * @brief Finds this key a page, with its whole ancestor chain.
         *
         * Ancestors are ensured FIRST and from the root down, so a page is never
         * inserted before its parent exists to count it. If any level of the chain
         * cannot be funded, every page this call inserted is released and the
         * request is Denied -- the ledger is left exactly as it was found.
         *
         * A granted page is marked visible: asking for a page IS seeing it, so it
         * cannot be taken away in the same frame it was granted.
         */
        PageGrant requestPage(PageKey key, uint32_t& outPage, EvictedPage* outEvicted = nullptr,
                              RequestMode mode = RequestMode::Normal);

        /// Pages granted inside an open transaction, and therefore immune. For
        /// tests and diagnostics; the guard is the way to open one.
        uint32_t protectedPages() const { return static_cast<uint32_t>(m_txProtected.size()); }
        bool     inTransaction()  const { return m_txDepth > 0; }

        /**
         * @brief Hands a page back voluntarily. No owner callback: the caller is
         *        the owner.
         * @return false if not resident, or if it still has resident children --
         *         releasing it would hole the pyramid, and the caller must release
         *         the leaves first.
         */
        bool releasePage(PageKey key);

        uint32_t pageOf(PageKey key) const;

        bool isResident(PageKey key) const { return pageOf(key) != memory::kInvalidPage; }

        /// Resident children this page is holding. Zero means evictable.
        uint32_t residentChildren(PageKey key) const;

        uint32_t residentPages(uint32_t lod) const;
        uint32_t visiblePages(uint32_t lod) const;

        /// Keys holding a page at @p lod, in rotation order from the cursor.
        void collectResident(uint32_t lod, std::vector<PageKey>& outKeys) const;

        uint64_t frame() const { return m_frame; }
        uint32_t maxLod() const { return m_config.maxLod; }
        const CascadeBudgetConfig& config() const { return m_config; }
        const CascadeBudgetStats&  stats()  const { return m_stats; }

        /// True when @p lod is the root cascade: no parent, chains terminate here.
        bool isRootLod(uint32_t lod) const { return lod + 1u >= m_config.maxLod; }

        /// THE DIRECTIONAL RULE, in one place. See the header note.
        static constexpr bool mayEvictFor(uint32_t victimLod, uint32_t requestingLod) {
            return victimLod <= requestingLod;
        }

        /**
         * @brief Ledger against pool, and the pyramid against itself.
         *
         * Every recorded page is held by its cascade exactly once; every non-root
         * entry has a resident parent; and every entry's residentChildren equals
         * the number of entries that name it as parent.
         */
        bool validate() const;

    private:
        struct Entry {
            PageKey  key              = kInvalidPageKey;
            uint32_t pageIndex        = memory::kInvalidPage;
            uint64_t visibleFrame     = 0;
            uint32_t residentChildren = 0;
        };

        struct Cascade {
            /// Dense, swap-erased. Order is the rotation ring, not an age.
            std::vector<Entry> ring;
            std::unordered_map<PageKey, uint32_t> index;   ///< key -> ring position
            uint32_t cursor = 0;
            ICascadePageOwner* owner = nullptr;
        };

        Entry*       find(PageKey key);
        const Entry* find(PageKey key) const;

        bool overQuota(uint32_t lod) const;

        /// Inserts and links: the parent's residentChildren is incremented here
        /// and nowhere else.
        void insertEntry(PageKey key, uint32_t page);

        /// The only two callers are eviction and release. Decrements the parent's
        /// counter, which is what lets a parent become a leaf again.
        void eraseAt(uint32_t lod, uint32_t pos);

        /// Recursive, parent-first. Appends every key it inserts to m_inFlight.
        bool ensureResident(PageKey key, RequestMode mode);

        uint32_t acquireOrEvict(uint32_t lod, EvictedPage& outVictim, bool& outEvicted,
                                RequestMode mode);

        /// Releases what this transaction inserted, leaves first.
        void unwind();

        /// One cascade's rotating scan. The cascade loop lives in evictOne(),
        /// which is what makes the cascade the outer key.
        bool findVictim(uint32_t lod, bool takeVisible, uint32_t& outPos);

        bool evictOne(uint32_t requestingLod, uint32_t firstLod, uint32_t lastLod,
                      EvictedPage& outVictim, bool allowVisible);

        void revoke(uint32_t lod, uint32_t pos, EvictedPage& outVictim);

        void markVisible(Entry& e, uint32_t lod);

        memory::UnifiedPagePool* m_pool = nullptr;
        CascadeBudgetConfig m_config;
        CascadeBudgetStats  m_stats;
        Cascade  m_cascade[SVO_MAX_LODS];

        /// Keys inserted by the transaction in flight, root-first.
        ///
        /// ⚠️ ALSO THE IMMUNITY LIST. A chain funds itself one level at a time,
        /// and a freshly inserted ancestor has residentChildren == 0 until its
        /// own child lands -- so without this the search would happily evict the
        /// root this very call just made to pay for the level below it, and the
        /// chain could never complete on a tight pool.
        std::vector<PageKey> m_inFlight;

        // ── SCOPED IMMUNITY FOR A MULTI-PAGE OPERATION ──────────────────────
        //
        // m_inFlight protects ONE requestPage()'s ancestor chain from itself.
        // This protects a whole OPERATION -- a sector fault-in that needs eight
        // chunks before any of them is useful -- from the same hazard one level
        // up: without it, request four and the fourth evicts the first, because
        // every entry granted this frame is equally visible and the ruthless
        // pass does not discriminate by visibility at all.
        //
        // ⚠️ NOT A PIN, AND THE DIFFERENCE IS THE WHOLE OF PILLAR 3. It cannot
        // outlive the scope that opened it, it has no refcount, nothing outside
        // this class can hold one, and it protects an ALLOCATION IN PROGRESS
        // rather than data somebody wants kept. A pin is a claim about value; a
        // transaction is a claim about a call that has not finished.
        std::vector<PageKey> m_txProtected;
        uint32_t m_txDepth = 0;

        friend class AllocationTransaction;
        void beginTransaction();
        void endTransaction();

        /// True while @p key is immune -- either the chain in flight or the
        /// operation in progress. Both lists are small and bounded by one
        /// operation, so a linear scan beats a set.
        bool isImmune(PageKey key) const;

        uint32_t acquireOpportunistic(uint32_t lod);

        /// The victim taken during the transaction in flight, for the grant code.
        /// A chain may evict at several levels; the LAST one is reported, which is
        /// the one the caller's own bookkeeping most likely has to undo.
        EvictedPage m_lastVictim;

        /// Starts past zero so a default-constructed Entry reads as invisible
        /// rather than as visible in frame zero.
        uint64_t m_frame = 1;
    };

    /**
     * @brief Scoped immunity for an operation that needs several pages at once.
     *
     * Every page granted while one of these is open is exempt from the victim
     * search until it closes. The case it exists for: a sector fault-in decodes
     * eight chunks, and without a transaction the eighth request evicts the
     * first -- all eight are equally visible, so the invisible pass finds
     * nothing and the ruthless pass does not discriminate. The operation then
     * scribbles over the density it has already unpacked. That was measured, at
     * 2,469 mismatched voxels in the chunk the fault-in was for.
     *
     * ⚠️ THIS IS NOT A PIN, and pillar 3 stands. It cannot outlive its scope, it
     * has no refcount, no caller can hold one across a frame, and it protects an
     * ALLOCATION THAT HAS NOT FINISHED rather than data somebody wants kept.
     *
     * Nests. Only the outermost scope clears the protection, so a helper that
     * opens its own transaction inside a caller's does not end the caller's.
     *
     * ⚠️ REQUESTS THAT MUST NOT DISPLACE ANYTHING ARE A DIFFERENT TOOL: use
     * RequestMode::Opportunistic. A transaction protects what you HAVE taken; it
     * does not stop you taking more.
     */
    class AllocationTransaction {
    public:
        explicit AllocationTransaction(CascadeBudgetCoordinator& coordinator)
            : m_coordinator(coordinator) { m_coordinator.beginTransaction(); }

        ~AllocationTransaction() { m_coordinator.endTransaction(); }

        AllocationTransaction(const AllocationTransaction&)            = delete;
        AllocationTransaction& operator=(const AllocationTransaction&) = delete;
        AllocationTransaction(AllocationTransaction&&)                 = delete;
        AllocationTransaction& operator=(AllocationTransaction&&)      = delete;

    private:
        CascadeBudgetCoordinator& m_coordinator;
    };

} // namespace compute::svo
