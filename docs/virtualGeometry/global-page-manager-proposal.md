# Global Page Residency — Refactor Proposal

**Status: IMPLEMENTED.** Landed across `57f21fe`..`d04448a`. Kept as the reasoning behind the
shape, not as a plan. The §1 conflict, the §4 facade sketch and the ancestor-chain cost model are
all still worth reading; the "not done" column of §0 is history.
**Written against:** `develop` @ `f7de4f6`
**Verified implemented at:** `develop` @ `d04448a`
**Brief:** kill the static per-cascade partition and the cascade-local `DensityArena` LRUs;
promote allocation and eviction to one global mechanism with a PTE-invalidation callback.

**What shipped, against the four brief items:**

| Brief | Then | Now |
|---|---|---|
| 1. Remove cascade-local LRUs | ten in `CoarsePager::m_arena[SVO_MAX_LODS]` | **done** — `CoarsePager` holds no `DensityArena` at all. The two left are `DensityPager`'s LOD0 slot table and `VoxelLayerCache`'s round-robin, and the second is permanent by design |
| 2. Global allocator across all LODs | ledger keyed over eleven cascades but built with `maxLod = 1` | **done** — `budget.maxLod = SVO_MAX_LODS` ([simulationEngine.cpp:141](../../src/compute/simulationEngine.cpp:141)); both pagers register |
| 3. Global priority over local LRU | a hard cascade-major order, not a score | **unchanged, deliberately.** §1's conclusion held: coarse-first allocation and fine-first eviction are a law, and a score that could reorder across cascades would trade a guaranteed baseline for a broken pyramid |
| 4. PTE invalidation callback | socket existed, body empty | **done** — `CoordinatorResidency::onPageRevoked` releases the arena slot and counts a stray revoke ([coordinatorResidency.cpp:114](../../src/compute/svo/coordinatorResidency.cpp:114)) |

The recommendation in §0 was followed: no second ledger was authored. `GlobalPageManager` is the
thin facade §4 sketched — a `CascadeBudgetCoordinator` plus one `CascadePageOwner` per cascade —
so the call sites read the way the brief described while exactly one ranking exists.

---

## 0. Finding: three of the four requested pieces already exist *(as of `f7de4f6`)*

`CascadeBudgetCoordinator` ([cascadeBudgetCoordinator.h](../../src/compute/svo/cascadeBudgetCoordinator.h))
**is** the global page manager described in the brief. It is listed under **Completed** in
`ARCHITECTURE_ROADMAP.md` ("Sole owner of the `PageKey -> page` ledger: cascade-major victim order,
transactional ancestor chains, the directional rule. **Wired for LOD0.**") and it carries 32 passing
tests in `tests/suites/test_cascade_budget_coordinator.cpp`, including the multi-cascade cases that
production never reaches today.

| Brief | Status | Where |
|---|---|---|
| 1. Remove cascade-local LRUs | **Not done** — `CoarsePager::m_arena[SVO_MAX_LODS]` still owns ten LRUs, `DensityPager::m_arena` owns the eleventh | [coarsePager.h:112](../../src/compute/svo/coarsePager.h:112) |
| 2. Global allocator across all LODs | **Exists, strangled** — ledger is keyed `PageKey{x,y,z,lod}` over all 11 cascades, but `CoordinatorResidency::initialize()` sets `config.maxLod = 1` and registers one owner | [coordinatorResidency.cpp:29](../../src/compute/svo/coordinatorResidency.cpp:29) |
| 3. Global priority over local LRU | **Exists as a hard order, not a score** — see §1, this is the one real conflict | [cascadeBudgetCoordinator.cpp:369](../../src/compute/svo/cascadeBudgetCoordinator.cpp:369) |
| 4. PTE invalidation callback | **Socket exists, plugged into nothing** — `onPageRevoked()` is invoked on every revoke; the only implementer's body is empty | [cascadeBudgetCoordinator.cpp:398](../../src/compute/svo/cascadeBudgetCoordinator.cpp:398), [coordinatorResidency.cpp:118](../../src/compute/svo/coordinatorResidency.cpp:118) |

Two further details make "wired for LOD0" weaker than it sounds:

* `CoordinatorResidency` does not hand the coordinator the **real** pool. It builds a private
  `m_slotSpace` and calls `adopt(0, slotCount)` — a bare *slot-index* space with a null base
  address. The coordinator is currently a slot picker for one arena, not an allocator.
* `CoarsePager` never references the coordinator at all. Its ten arenas and their
  `m_slotPages[lod]` reservations are outside the ledger entirely.

**Recommendation: promote the existing coordinator rather than author a new `GlobalPageManager`.**
Writing a second global allocator would duplicate a tested subsystem, and the roadmap's law —
*"One law over both currencies… Neither the page coordinator nor the mesh budget governor may be
given a private ranking"* — is specifically a prohibition on a second ranking existing. If the
`GlobalPageManager` name is wanted, §4 offers it as a thin facade over the three collaborators so
call sites read the way the brief describes without a second ledger existing.

---

## 1. Conflict to resolve before implementation: score vs. hard order

The brief asks for eviction "based on a **global priority score**, rather than strict local LRU",
noting coarse LODs need higher retention. The roadmap already specifies the mechanism, and it is
**not** a score:

> **Victim selection is a LOD-first radix sort.** Primary key: cascade, finest first — every lawful
> LOD0 candidate is exhausted before a single LOD1 page is examined. Secondary key within a
> cascade: visibility, invisible before visible.

and rule 7:

> **eviction** | fine first — LOD0 goes before LOD1+ | detail is surrendered before coverage is
> … A hole is a correctness failure, a coarse chunk is a quality one, **and the two are not
> tradeable**.

These are different mechanisms with different guarantees, and the difference is not cosmetic:

| | Hard radix order (implemented) | Weighted score (requested) |
|---|---|---|
| Can a hot LOD0 page outlive a cold LOD4 page? | **Never** | Yes, if its score is higher |
| Worst case under pressure | World goes blurry | World can go **holey** |
| Directional rule `victim.lod <= requestingLod` | Enforced and re-asserted after search | Must become a filter *over* the score, or the bake-evict loop returns |
| Tuning surface | None — order is total | Per-cascade weights, retune per world |

The brief's own parenthetical ("coarse LODs will inherently need higher retention priority to
prevent catastrophic holes") is the intent the radix order already delivers *absolutely* — a
weighting only approximates it, and approximating it is what reintroduces holes.

The structure below therefore keeps the hard order as the default and exposes the weighting as an
**optional secondary key applied strictly within one cascade band**, where it cannot trade a hole
for detail. Ranking *across* cascades is left unavailable unless you explicitly overrule rule 7.
`IVictimRanker` in §3.3 is the seam; flipping to a fully global score means deleting the cascade
loop in `evictOne()`, which I have not done.

---

## 2. Second blocker: LOD0 page indices are range-constrained today

`SvoManager::initialize()` refuses any LOD0 page whose index is `>= m_maxPages`:

```cpp
if (page >= m_maxPages) {
    LOG_ERROR("[SvoManager] LOD0 page {} is past maxPages {}; it cannot address the "
              "legacy mip pools. The pool was drawn from before LOD0 claimed it.", ...);
    return false;                                  // svoManager.cpp:47
}
```

That is not defensive noise. The legacy mip pools `m_lodPools[1..2]` are separate allocations of
`maxPages × 16³` and `maxPages × 8³` bytes, indexed by **the same page index**, and
`DensityPager::makeResident()` still calls `regenerateMips()` on every fault-in even when coarse
cascades are up. Under global allocation LOD0 pages come from anywhere in the ring, so the first
LOD0 page handed out above `maxPages` writes out of bounds of the mip pools.

Three ways out, in ascending order of work and descending order of debt:

1. **Retire the legacy mip chain.** `samplingFor()` never returns those pools when coarse cascades
   are ready, so they are already dead weight in the shipping configuration. Drop
   `regenerateMips()`, free `m_lodPools[1..2]`, delete `SVO_LEGACY_LODS`. Recovers
   `maxPages × 4608` bytes as a side effect.
2. **Size the mip pools to the whole unified pool.** Cheapest, keeps the chain, costs
   `(unifiedPages − maxPages) × 4608` bytes of VRAM for something nothing reads.
3. **Keep LOD0 in a bounded index band.** Preserves the constraint but reintroduces a partition at
   LOD0 — i.e. it defeats the point of the refactor.

I recommend (1) and have assumed it below. It is a prerequisite, not a follow-up: without it,
step 2 of the brief cannot land safely.

---

## 3. Proposed declarations

### 3.1 `PageResidencyRegistry` — what `DensityArena` becomes

`DensityArena` currently does five jobs. Only the first moves to the coordinator; the rest must
survive somewhere or the refactor loses data.

| Job today | Destination |
|---|---|
| Slot allocation, free list, LRU, eviction victim search | **Deleted** — the coordinator's ledger |
| Pin / unpin | Registry (feeds `mayEvict`) |
| Dirty generation, `WriteSource`, `holdsOnlyCopy` | Registry (feeds `mayEvict` — **this is the data-loss guard**) |
| Encode candidacy, sector batching, debounce | Registry |
| Visibility notes, refault window, working-set lock | Registry (visibility also feeds the coordinator's secondary key) |

```cpp
// src/compute/svo/pageResidencyRegistry.h  (replaces densityArena.h)
namespace compute::svo {

    // Per-page metadata for every cascade. Allocates nothing, evicts nothing, owns no pages.
    // Keyed by the coordinator's PageKey so LOD0 and coarse units share one table.
    class PageResidencyRegistry {
    public:
        void initialize(const PageResidencyConfig& config = {});
        void reset();

        // --- binding: called by the coordinator's owner adapter, never by callers ---
        void onBound  (PageKey key, uint32_t pageIndex);
        void onRevoked(PageKey key, uint32_t pageIndex);

        // --- the eviction veto. Sums to DensityArena::Slot::evictable(). ---
        bool mayEvict(PageKey key) const;          // !pinned && !holdsOnlyCopy()
        bool holdsOnlyCopy(PageKey key) const;     // irreproducible() && dirty()

        // --- pins (bake neighbourhood, edit materialise) ---
        bool     pin(PageKey key);
        bool     unpin(PageKey key);
        uint32_t pinCount(PageKey key) const;

        // --- write tracking / write-back ---
        void markWritten(PageKey key, WriteSource source = WriteSource::UserEdit);
        bool isDirty(PageKey key) const;
        bool isEdited(PageKey key) const;
        bool isVoxelized(PageKey key) const;
        bool isIrreproducible(PageKey key) const;

        bool beginEncode(PageKey key, uint64_t& outGeneration);
        void endEncode  (PageKey key, uint64_t generation, bool ok);

        // Batches by sector *within one cascade* — a container may not mix cascades.
        void collectSectorEncodeCandidates(bool underPressure,
                                           const std::function<uint32_t(PageKey)>& sectorKeyOf,
                                           uint32_t& outSectorKey,
                                           WriteSource& outClass,
                                           std::vector<PageKey>& outKeys) const;

        // --- visibility / age (secondary eviction key, refault detection) ---
        void     noteVisible(PageKey key);
        uint64_t lastSeenTick(PageKey key) const;
        bool     workingSetLocked(PageKey key) const;
        void     tick();

        // --- per-page state the pagers keep in side vectors today ---
        // CoarsePager::m_slotFillGen — generation-stamped lazy refill
        uint64_t fillGeneration(PageKey key) const;
        void     setFillGeneration(PageKey key, uint64_t generation);
        // DensityPager::m_slotOwesAnnounce — deferred meshability announcement
        bool     owesAnnounce(PageKey key) const;
        void     setOwesAnnounce(PageKey key, bool owes);

        const PageResidencyStats& stats() const;
        bool validate() const;
    };
}
```

`m_slotPages[lod][slot]` disappears entirely on both pagers: **the page index *is* the slot** once
the coordinator owns the pool, and the ledger already stores `PageKey -> pageIndex`.

### 3.2 `CascadePageOwner` — the PTE invalidation callback (brief item 4)

One instance per cascade, registered with `setOwner(lod, &owner)`. This is the genuinely new code.

```cpp
// src/compute/svo/cascadePageOwner.h  (new)
namespace compute::svo {

    // Binds one cascade's page table to the global ledger. On revoke it stamps that cascade's
    // PTE, which is the only place a page table learns a page went away.
    class CascadePageOwner final : public ICascadePageOwner {
    public:
        bool initialize(SvoManager* svo, PageResidencyRegistry* registry, uint32_t lod);
        void destroy();

        // ICascadePageOwner
        bool mayEvict(PageKey key) const override;                    // -> registry->mayEvict
        void onPageRevoked(PageKey key, uint32_t pageIndex) override; // -> stamps the PTE

        // Which sentinel a revoked entry becomes. NOT a constant: a page whose bytes exist in the
        // L2 sector store must become SVO_PAGE_L2_AVAILABLE, one that is merely re-derivable
        // becomes SVO_PAGE_COMPRESSED, and neither may ever become SVO_PAGE_EMPTY -- EMPTY is
        // authoritative "there is nothing here" and stamping it over live data reads as sky.
        using StateResolver = std::function<uint32_t(PageKey)>;
        void setEvictionStateResolver(StateResolver resolver);

        // PageKey{cx,cy,cz,lod} <-> the flat index this cascade's table is addressed by:
        // macroIdx at LOD0, groupIndex at LOD>=1. Wraps coarseGroupOf/coarseGroupAnchor.
        uint32_t unitIndexOf(PageKey key) const;
        PageKey  keyOfUnit(uint32_t unitIndex) const;

        uint32_t lod() const;
        const CascadePageOwnerStats& stats() const;   // revokes, stampFailures, byState[]
    };
}
```

`onPageRevoked` dispatches on `lod`:

```
lod == 0 : m_svo->stampPageTopology(cx, cy, cz, state)          // -> m_hostPageTable
lod >= 1 : m_svo->stampCoarseTopology(lod, unitIndex, state)    // -> m_coarseHostTable[lod]
```

Both already exist and both already mark the dirty range for the next
`flushTableToGPU` / `flushCoarseTableToGPU(lod)`. **No new device-side path is needed** — this is
the whole of brief item 4.

> **Ordering hazard to hold in review.** `onPageRevoked` fires inside `requestPage()`, i.e. inside
> the caller's stream-recording sequence. The stamp is a host-side table write; the GPU does not
> observe it until the next table flush. Any kernel already recorded against the old page index
> will still read it. The bake's existing neighbour pins cover this for meshing, but the ABM's
> injection path (roadmap, "Active — the two injectors") writes through resolved pointers and will
> need the same guarantee. Worth a test: *a page revoked between record and launch is not written
> by the launch*.

### 3.3 Coordinator changes — small, additive

```cpp
// cascadeBudgetCoordinator.h — additions only
    struct CascadeBudgetConfig {
        uint32_t maxLod = SVO_MAX_LODS;              // was effectively 1 at the call site
        uint32_t maxPagesPerCascade[SVO_MAX_LODS] = { 0 };  // 0 = no quota; see §5 for seeding
        bool     ruthlessEviction = true;
        uint32_t opportunisticReserve = 0;

        // Coarse-first allocation (rule 7): a request at lod L may fund itself by first
        // ensuring its ancestors. Already implemented as the ancestor chain; this only
        // names it in config so it can be asserted rather than inferred.
        bool     fundAncestorsFirst = true;
    };

    // Optional secondary key, applied WITHIN one cascade band only. Returning equal scores
    // reproduces today's behaviour exactly (invisible-before-visible, then ring cursor).
    // It cannot reorder cascades: evictOne() still sweeps cascade-major.
    class IVictimRanker {
    public:
        virtual ~IVictimRanker() = default;
        virtual float score(PageKey key, uint32_t pageIndex,
                            bool visible, uint64_t lastVisibleFrame,
                            uint64_t nowFrame) const = 0;
    };
    void setVictimRanker(uint32_t lod, IVictimRanker* ranker);   // null = ring order
```

No change to `requestPage`, `releasePage`, `mayEvictFor`, the transaction machinery or the
`residentChildren` pyramid rules. The directional rule stays a hard assertion.

### 3.4 Optional facade, if the `GlobalPageManager` name is wanted

```cpp
// src/compute/svo/globalPageManager.h  (new, ~80 lines, no state of its own)
namespace compute::svo {

    // Owns nothing; wires UnifiedPagePool + CascadeBudgetCoordinator + one CascadePageOwner
    // per cascade + the shared PageResidencyRegistry, and gives the pagers one entry point.
    class GlobalPageManager {
    public:
        bool initialize(SvoManager* svo, memory::UnifiedPagePool* pool,
                        const CascadeBudgetConfig& config = {});
        void destroy();

        // The one call that replaces DensityArena::acquire() on both pagers.
        PageGrant requestPage(PageKey key, uint32_t& outPage,
                              EvictedPage* outEvicted = nullptr,
                              RequestMode mode = RequestMode::Normal);
        bool      releasePage(PageKey key);
        uint32_t  pageOf(PageKey key) const;
        bool      isResident(PageKey key) const;

        bool pin(PageKey key);
        bool unpin(PageKey key);

        void beginFrame();
        bool noteVisible(PageKey key);

        PageResidencyRegistry&          registry();
        CascadeBudgetCoordinator&       coordinator();
        const CascadeBudgetStats&       stats() const;
        const PageResidencyStats&       residencyStats() const;

        bool validate() const;   // ledger <-> registry <-> page tables agree
    };
}
```

---

## 4. Call-site impact

| Call site | Today | After |
|---|---|---|
| `DensityPager::makeResident` | `m_arena.acquire(macroIdx, slot, evicted, ...)` then `m_slotPages[slot]` | `requestPage(makePageKey(cx,cy,cz,0), page, &victim, mode)` |
| `DensityPager` eviction stamp | `m_svo->markPageCompressed(ex,ey,ez)` at the call site | **deleted** — the owner does it on revoke |
| `CoarsePager::makeResident` | `m_arena[lod].acquire(...)` + `m_slotPages[lod][slot]` + `setCoarsePageIndex` | `requestPage(key, page, ...)`; refill stamp moves to `registry.fillGeneration(key)` |
| `CoarsePager::initialize` | reserves `pagesPerCascade[lod]` pages up front, disables the cascade if short | **deleted** — pages arrive on demand; `pagesPerCascade` becomes `maxPagesPerCascade` (a ceiling, not a reservation) |
| `SvoManager::initialize` / `initializeCoarseCascade` | `m_lod0Reserve`, `m_coarseReserve[lod]` claim from the pool | **deleted**; page tables and their dirty ranges stay exactly as they are |
| `VoxelBakePipeline::acquireResidency` | branches `coarse ? m_coarsePager->pin(lod, idx) : m_pager->pin(cx,cy,cz)` | one `pin(makePageKey(x,y,z,lod))`, branch gone |
| `RockModifierSystem::materialise` | `ResidencyMode::Forced` + pin | unchanged for now; the roadmap retires it with the ABM |

The `AllocationTransaction` RAII guard should wrap `VoxelBakePipeline::acquireResidency`'s
eleven-unit neighbourhood: it is exactly the "a batch does not displace the siblings it just took"
case the coordinator already tests, and the bake's current hand-rolled rollback
(`m_residencyStamp` + `releasePins(from)`) can then be deleted.

---

## 5. Suggested landing order

Each step is independently testable and leaves the tree shippable.

1. **Retire the legacy mip chain** (§2). Unblocks unrestricted LOD0 page indices.
2. **Add `CascadePageOwner` + the `StateResolver`,** register it for LOD0 only, and make
   `CoordinatorResidency::onPageRevoked` delegate to it. Behaviour-neutral: the stamp it writes is
   the one `DensityPager` writes by hand today. Test: revoking a page stamps `COMPRESSED`, and
   stamps `L2_AVAILABLE` when the sector store holds it.
3. **Hand the coordinator the real `UnifiedPagePool`** instead of `CoordinatorResidency::m_slotSpace`.
   Still `maxLod = 1`. This is where "the ledger allocates" actually becomes true.
4. **Split `DensityArena` into `PageResidencyRegistry`,** keyed by `PageKey`. Delete the free list,
   LRU and victim search; keep pins, dirty, encode, visibility. Existing `test_density_arena.cpp`
   should be portable case-for-case except the allocation tests, which move to the coordinator's suite.
5. **Raise `maxLod` to `SVO_MAX_LODS` and migrate `CoarsePager`'s ten arenas,** registering one
   owner per cascade. This is the step that deletes the static partition and the one that needs the
   most eyes: the pyramid, the ancestor chain and the cascade-major order all go live at once, and
   all three are tested only in isolation today.
6. **Seed `maxPagesPerCascade` from the current `pagesPerCascade` defaults** as ceilings, then relax
   them one cascade at a time under the metrics panel. Going from a hard partition to no ceiling in
   one step makes any regression unattributable.

---

## 6. What I need decided before step 4

1. **§1 — score vs. hard order.** Does the "global priority score" overrule roadmap rule 7 and the
   LOD-first radix order, or is `IVictimRanker` (within-cascade only) the intended shape?
2. **§2 — legacy mip chain.** Retire it, or size the mip pools to the whole pool?
3. **Naming.** Promote `CascadeBudgetCoordinator` in place, or add the `GlobalPageManager` facade so
   call sites read as the brief describes?
