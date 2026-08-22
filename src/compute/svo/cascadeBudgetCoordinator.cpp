#include "compute/svo/cascadeBudgetCoordinator.h"

#include "core/logger.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace compute::svo {

const char* toString(PageGrant grant) {
    switch (grant) {
        case PageGrant::AlreadyResident:   return "AlreadyResident";
        case PageGrant::Granted:           return "Granted";
        case PageGrant::GrantedByEviction: return "GrantedByEviction";
        case PageGrant::Denied:            return "Denied";
    }
    return "?";
}

void CascadeBudgetCoordinator::initialize(memory::UnifiedPagePool* pool,
                                          const CascadeBudgetConfig& config) {
    reset();
    m_pool   = pool;
    m_config = config;

    if (m_config.maxLod == 0 || m_config.maxLod > SVO_MAX_LODS) {
        LOG_ERROR("[CascadeBudget] maxLod {} is outside 1..{}; clamping", m_config.maxLod, SVO_MAX_LODS);
        m_config.maxLod = SVO_MAX_LODS;
    }
}

void CascadeBudgetCoordinator::reset() {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        Cascade& c = m_cascade[lod];
        if (m_pool) {
            for (const Entry& e : c.ring) m_pool->release(e.pageIndex);
        }
        c.ring.clear();
        c.index.clear();
        c.cursor = 0;
        // The owner outlives a reset: it is wiring, not state.
    }
    m_inFlight.clear();
    m_txProtected.clear();
    m_txDepth = 0;
    m_stats = CascadeBudgetStats{};
    m_frame = 1;
}

void CascadeBudgetCoordinator::setOwner(uint32_t lod, ICascadePageOwner* owner) {
    if (lod >= SVO_MAX_LODS) return;
    m_cascade[lod].owner = owner;
}

void CascadeBudgetCoordinator::beginFrame() {
    ++m_frame;
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) m_stats.visiblePages[lod] = 0;
}

CascadeBudgetCoordinator::Entry* CascadeBudgetCoordinator::find(PageKey key) {
    const uint32_t lod = pageKeyLod(key);
    if (lod >= m_config.maxLod) return nullptr;

    Cascade& c = m_cascade[lod];
    const auto it = c.index.find(key);
    return it == c.index.end() ? nullptr : &c.ring[it->second];
}

const CascadeBudgetCoordinator::Entry* CascadeBudgetCoordinator::find(PageKey key) const {
    return const_cast<CascadeBudgetCoordinator*>(this)->find(key);
}

void CascadeBudgetCoordinator::markVisible(Entry& e, uint32_t lod) {
    if (e.visibleFrame != m_frame) {
        e.visibleFrame = m_frame;
        ++m_stats.visiblePages[lod];
    }
}

bool CascadeBudgetCoordinator::noteVisible(PageKey key) {
    Entry* e = find(key);
    if (!e) return false;

    markVisible(*e, pageKeyLod(key));
    return true;
}

bool CascadeBudgetCoordinator::isVisible(PageKey key) const {
    const Entry* e = find(key);
    return e && e->visibleFrame == m_frame;
}

uint32_t CascadeBudgetCoordinator::pageOf(PageKey key) const {
    const Entry* e = find(key);
    return e ? e->pageIndex : memory::kInvalidPage;
}

uint32_t CascadeBudgetCoordinator::residentChildren(PageKey key) const {
    const Entry* e = find(key);
    return e ? e->residentChildren : 0u;
}

uint32_t CascadeBudgetCoordinator::residentPages(uint32_t lod) const {
    return lod < SVO_MAX_LODS ? static_cast<uint32_t>(m_cascade[lod].ring.size()) : 0u;
}

uint32_t CascadeBudgetCoordinator::visiblePages(uint32_t lod) const {
    return lod < SVO_MAX_LODS ? m_stats.visiblePages[lod] : 0u;
}

void CascadeBudgetCoordinator::collectResident(uint32_t lod, std::vector<PageKey>& outKeys) const {
    outKeys.clear();
    if (lod >= SVO_MAX_LODS) return;

    const Cascade& c = m_cascade[lod];
    const uint32_t n = static_cast<uint32_t>(c.ring.size());
    outKeys.reserve(n);
    for (uint32_t step = 0; step < n; ++step) {
        outKeys.push_back(c.ring[(c.cursor + step) % n].key);
    }
}

bool CascadeBudgetCoordinator::overQuota(uint32_t lod) const {
    const uint32_t quota = m_config.maxPagesPerCascade[lod];
    return quota != 0 && m_cascade[lod].ring.size() >= quota;
}

void CascadeBudgetCoordinator::insertEntry(PageKey key, uint32_t page) {
    const uint32_t lod = pageKeyLod(key);
    Cascade& c = m_cascade[lod];

    Entry entry;
    entry.key          = key;
    entry.pageIndex    = page;
    entry.visibleFrame = m_frame;

    c.index[key] = static_cast<uint32_t>(c.ring.size());
    c.ring.push_back(entry);

    // THE LINK, and the only place it is made. A page that arrives without its
    // parent's counter moving is a page the parent will happily be evicted out
    // from under.
    if (!isRootLod(lod)) {
        if (Entry* parent = find(parentKeyOf(key))) ++parent->residentChildren;
    }

    ++m_stats.visiblePages[lod];
    m_stats.residentPages[lod] = static_cast<uint32_t>(c.ring.size());
}

void CascadeBudgetCoordinator::eraseAt(uint32_t lod, uint32_t pos) {
    Cascade& c = m_cascade[lod];

    const PageKey doomed     = c.ring[pos].key;
    const bool    wasVisible = c.ring[pos].visibleFrame == m_frame;

    if (wasVisible && m_stats.visiblePages[lod] > 0) --m_stats.visiblePages[lod];
    c.index.erase(doomed);

    const uint32_t last = static_cast<uint32_t>(c.ring.size()) - 1u;
    if (pos != last) {
        c.ring[pos] = c.ring[last];
        c.index[c.ring[pos].key] = pos;
    }
    c.ring.pop_back();

    // THE UNLINK. A parent losing its last child becomes a leaf and is evictable
    // from the next search onward -- which is the pyramid collapsing toward the
    // root, one level per eviction, exactly as intended.
    if (!isRootLod(lod)) {
        if (Entry* parent = find(parentKeyOf(doomed))) {
            if (parent->residentChildren > 0) --parent->residentChildren;
        }
    }

    if (c.cursor >= c.ring.size()) c.cursor = 0;
    m_stats.residentPages[lod] = static_cast<uint32_t>(c.ring.size());
}

void CascadeBudgetCoordinator::beginTransaction() {
    ++m_txDepth;
}

void CascadeBudgetCoordinator::endTransaction() {
    if (m_txDepth == 0) return;
    // Only the outermost scope lifts the protection: an inner helper closing its
    // own transaction must not expose everything its caller has taken so far.
    if (--m_txDepth == 0) m_txProtected.clear();
}

bool CascadeBudgetCoordinator::isImmune(PageKey key) const {
    for (const PageKey k : m_inFlight)    { if (k == key) return true; }
    for (const PageKey k : m_txProtected) { if (k == key) return true; }
    return false;
}

uint32_t CascadeBudgetCoordinator::acquireOpportunistic(uint32_t lod) {
    // NEVER EVICTS. A page nobody asked for may not cost a page somebody did,
    // and it may not eat the reserve the next real request will need.
    if (m_pool->freePages() <= m_config.opportunisticReserve) return memory::kInvalidPage;
    return m_pool->acquire(lod);
}

uint32_t CascadeBudgetCoordinator::acquireOrEvict(uint32_t lod, EvictedPage& outVictim,
                                                  bool& outEvicted, RequestMode mode) {
    // ReplaceInvisible may evict, but only the invisible: a page on screen was
    // requested this frame, and an unrequested sibling must never cost one.
    const bool allowVisible = (mode == RequestMode::Normal);
    if (mode == RequestMode::Opportunistic) return acquireOpportunistic(lod);

    // A cascade at its ceiling funds itself. Evicting a neighbour here would let
    // the quota be exceeded in every cascade at once, which is not a budget.
    if (overQuota(lod)) {
        if (!evictOne(lod, lod, lod, outVictim, allowVisible)) return memory::kInvalidPage;
        ++m_stats.quotaEvictions;
        outEvicted = true;
    }

    uint32_t page = m_pool->acquire(lod);
    if (page != memory::kInvalidPage) return page;

    // Finest cascade first, invisible before visible WITHIN each cascade, never
    // coarser than the cascade asking, and never a page with resident children.
    if (!evictOne(lod, 0, lod, outVictim, allowVisible)) return memory::kInvalidPage;
    outEvicted = true;

    page = m_pool->acquire(lod);
    if (page == memory::kInvalidPage) {
        LOG_ERROR("[CascadeBudget] LOD{} evicted LOD{} and the pool is still empty",
                  lod, outVictim.lod);
    }
    return page;
}

bool CascadeBudgetCoordinator::ensureResident(PageKey key, RequestMode mode) {
    if (find(key)) return true;

    const uint32_t lod = pageKeyLod(key);
    if (lod >= m_config.maxLod) return false;

    // PARENT FIRST, ALWAYS. insertEntry() increments the parent's counter, so
    // the parent has to exist before the child lands or the link is silently
    // dropped and the pyramid is broken from birth.
    // The mode flows up the chain: an ancestor funded for an opportunistic
    // sibling must not evict anything either.
    if (!isRootLod(lod) && !ensureResident(parentKeyOf(key), mode)) return false;

    EvictedPage victim;
    bool evicted = false;
    const uint32_t page = acquireOrEvict(lod, victim, evicted, mode);
    if (page == memory::kInvalidPage) return false;

    insertEntry(key, page);
    m_inFlight.push_back(key);
    return true;
}

void CascadeBudgetCoordinator::unwind() {
    if (m_inFlight.empty()) return;

    ++m_stats.rollbacks;
    m_stats.rolledBackPages += m_inFlight.size();

    // LEAVES FIRST: m_inFlight is root-first, so walking it backwards releases a
    // child before its parent and every erase sees a counter that is already
    // correct. Forwards would try to erase a parent that still has children.
    for (auto it = m_inFlight.rbegin(); it != m_inFlight.rend(); ++it) {
        const uint32_t lod = pageKeyLod(*it);
        Cascade& c = m_cascade[lod];

        const auto pos = c.index.find(*it);
        if (pos == c.index.end()) continue;

        const uint32_t page = c.ring[pos->second].pageIndex;
        eraseAt(lod, pos->second);
        m_pool->release(page);
    }
    m_inFlight.clear();
}

PageGrant CascadeBudgetCoordinator::requestPage(PageKey key, uint32_t& outPage,
                                                EvictedPage* outEvicted, RequestMode mode) {
    outPage = memory::kInvalidPage;
    if (outEvicted) *outEvicted = EvictedPage{};

    if (!m_pool) return PageGrant::Denied;

    const uint32_t lod = pageKeyLod(key);
    if (lod >= m_config.maxLod) return PageGrant::Denied;

    if (Entry* e = find(key)) {
        // Asking for a page is seeing it, so it cannot be taken away this frame.
        markVisible(*e, lod);
        outPage = e->pageIndex;
        ++m_stats.hits;
        return PageGrant::AlreadyResident;
    }

    ++m_stats.requests[lod];

    m_inFlight.clear();
    m_lastVictim = EvictedPage{};

    // The whole chain, or nothing. A half-built chain would leave a page whose
    // parent is missing, which the ancestor walk cannot read past.
    if (!ensureResident(key, mode)) {
        unwind();
        ++m_stats.denials[lod];
        return PageGrant::Denied;
    }

    // Everything above this key in m_inFlight was funded FOR it.
    const size_t ancestors = m_inFlight.size() - 1u;
    m_stats.ancestorGrants += ancestors;
    m_inFlight.clear();

    Entry* e = find(key);
    outPage = e->pageIndex;
    ++m_stats.grants[lod];

    // Immune until the scope that paid for it closes. Ancestors funded for it
    // are protected too -- an operation whose chain is torn out mid-way is in
    // the same state as one whose leaf is.
    if (m_txDepth > 0) m_txProtected.push_back(key);

    if (m_lastVictim.valid()) {
        if (outEvicted) *outEvicted = m_lastVictim;
        return PageGrant::GrantedByEviction;
    }
    return PageGrant::Granted;
}

bool CascadeBudgetCoordinator::releasePage(PageKey key) {
    if (!m_pool) return false;

    const uint32_t lod = pageKeyLod(key);
    if (lod >= m_config.maxLod) return false;

    Cascade& c = m_cascade[lod];
    const auto it = c.index.find(key);
    if (it == c.index.end()) return false;

    // A page with children is not the caller's to give back: releasing it would
    // orphan them. Release the leaves first.
    if (c.ring[it->second].residentChildren != 0) return false;

    const uint32_t pos  = it->second;
    const uint32_t page = c.ring[pos].pageIndex;

    eraseAt(lod, pos);
    m_pool->release(page);
    return true;
}

bool CascadeBudgetCoordinator::findVictim(uint32_t lod, bool takeVisible, uint32_t& outPos) {
    if (lod >= m_config.maxLod) return false;

    Cascade& c = m_cascade[lod];
    const uint32_t n = static_cast<uint32_t>(c.ring.size());
    if (n == 0) return false;

    if (c.cursor >= n) c.cursor = 0;

    for (uint32_t step = 0; step < n; ++step) {
        const uint32_t pos = (c.cursor + step) % n;
        ++m_stats.scanSteps;

        const Entry& e = c.ring[pos];

        // THE PYRAMID, enforced where the choice is made. Checked first because
        // it is the cheapest test and rejects the most.
        if (e.residentChildren != 0) { ++m_stats.pyramidSkips; continue; }

        // A page this chain or this OPERATION just inserted is not a candidate:
        // the chain's ancestors have no children yet, and an operation's earlier
        // pages are the density it is still decoding.
        if (isImmune(e.key)) continue;

        if ((e.visibleFrame == m_frame) != takeVisible) continue;
        if (c.owner && !c.owner->mayEvict(e.key)) continue;

        outPos = pos;
        return true;
    }
    return false;
}

bool CascadeBudgetCoordinator::evictOne(uint32_t requestingLod, uint32_t firstLod,
                                        uint32_t lastLod, EvictedPage& outVictim,
                                        bool allowVisible) {
    ++m_stats.searches;

    // ══ THE CASCADE IS THE OUTER KEY ═════════════════════════════════════════
    //
    // Cascade l is exhausted -- invisible first, then visible -- before a single
    // page at l+1 is considered. Coverage is not merely preferred over detail, it
    // is immune while any detail remains, because the two fail in different
    // currencies: losing a LOD0 page is one blurry close-up a coarser cascade
    // still covers, losing a LOD1 page is a hole under all 8 of its children.
    //
    // Visibility is the INNER key. A visibility-major sweep surrenders an
    // invisible coarse page before it touches visible fine detail, which is the
    // inversion planMeshBudget() measured and replaced on the geometry side.
    uint32_t lod      = 0;
    uint32_t pos      = 0;
    bool     ruthless = false;
    bool     found    = false;

    for (lod = firstLod; lod <= lastLod && lod < m_config.maxLod; ++lod) {
        if (findVictim(lod, /*takeVisible*/ false, pos)) { found = true; break; }

        // The ruthless pass is for requests that cannot be refused. A caller that
        // said ReplaceInvisible has already told us it would rather go without
        // than take something off the screen.
        if (!allowVisible || !m_config.ruthlessEviction) continue;
        if (findVictim(lod, /*takeVisible*/ true, pos)) { found = ruthless = true; break; }
    }
    if (!found) return false;

    if (!mayEvictFor(lod, requestingLod)) {
        ++m_stats.directionViolations;
        LOG_ERROR("[CascadeBudget] refused to evict LOD{} for LOD{} -- the search produced a "
                  "victim coarser than its requester", lod, requestingLod);
        return false;
    }

    revoke(lod, pos, outVictim);
    ++m_stats.evictions[lod];
    if (ruthless) ++m_stats.ruthless[lod];

    m_lastVictim = outVictim;
    return true;
}

void CascadeBudgetCoordinator::revoke(uint32_t lod, uint32_t pos, EvictedPage& outVictim) {
    Cascade& c = m_cascade[lod];
    const Entry& e = c.ring[pos];

    outVictim.key        = e.key;
    outVictim.lod        = lod;
    outVictim.pageIndex  = e.pageIndex;
    outVictim.wasVisible = (e.visibleFrame == m_frame);

    // ⚠️ THE CURSOR ADVANCES PAST THE VICTIM, AND +1 IS THE WHOLE OF IT.
    //
    // eraseAt() is a SWAP-erase: the ring's last entry -- the most recently
    // inserted one -- lands in the victim's position. Leaving the cursor AT that
    // position therefore examines the newest entry next, which is the opposite
    // of a rotation: a burst of acquires into a full cascade evicts each newcomer
    // in turn and never sweeps the older residents at all.
    //
    // Stepping past it gives every position a turn before any is revisited, which
    // is the guarantee the arena's LRU list had by construction and this ring has
    // to be told. Caught by RegeneratedEditTest.ADiscardedChunkIsRebuiltByteForByte,
    // which evicts sixteen strangers through an eight-slot cache and found its
    // target still resident afterwards.
    eraseAt(lod, pos);
    c.cursor = c.ring.empty() ? 0 : ((pos + 1u) % static_cast<uint32_t>(c.ring.size()));

    m_pool->release(outVictim.pageIndex);

    // Last, and deliberately: the ledger no longer names this page, so an owner
    // that queries the coordinator from inside the callback sees the truth.
    if (c.owner) c.owner->onPageRevoked(outVictim.key, outVictim.pageIndex);
}

bool CascadeBudgetCoordinator::validate() const {
    if (!m_pool) return false;

    std::unordered_set<uint32_t> seenPages;
    std::unordered_map<PageKey, uint32_t> childCount;

    for (uint32_t lod = 0; lod < m_config.maxLod; ++lod) {
        const Cascade& c = m_cascade[lod];

        if (c.index.size() != c.ring.size()) return false;
        if (!c.ring.empty() && c.cursor >= c.ring.size()) return false;

        for (uint32_t pos = 0; pos < c.ring.size(); ++pos) {
            const Entry& e = c.ring[pos];

            if (pageKeyLod(e.key) != lod) return false;

            const auto it = c.index.find(e.key);
            if (it == c.index.end() || it->second != pos) return false;

            if (!m_pool->isHeld(e.pageIndex))          return false;
            if (m_pool->ownerOf(e.pageIndex) != lod)   return false;
            if (!seenPages.insert(e.pageIndex).second) return false;   // two owners

            // THE PYRAMID: no entry may exist without its parent.
            if (!isRootLod(lod)) {
                const PageKey parent = parentKeyOf(e.key);
                if (!find(parent)) return false;
                ++childCount[parent];
            }
        }
    }

    // ...and every counter must equal what the ledger actually holds.
    for (uint32_t lod = 0; lod < m_config.maxLod; ++lod) {
        const Cascade& c = m_cascade[lod];

        uint32_t visible = 0;
        for (const Entry& e : c.ring) {
            const auto it = childCount.find(e.key);
            const uint32_t actual = it == childCount.end() ? 0u : it->second;
            if (e.residentChildren != actual) return false;

            if (e.visibleFrame == m_frame) ++visible;
        }

        if (m_stats.residentPages[lod] != c.ring.size()) return false;
        if (m_stats.visiblePages[lod]  != visible)       return false;
    }

    return seenPages.size() == m_pool->pagesInUse();
}

} // namespace compute::svo
