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

    if (--m_txDepth == 0) m_txProtected.clear();
}

bool CascadeBudgetCoordinator::isImmune(PageKey key) const {
    for (const PageKey k : m_inFlight)    { if (k == key) return true; }
    for (const PageKey k : m_txProtected) { if (k == key) return true; }
    return false;
}

uint32_t CascadeBudgetCoordinator::acquireOpportunistic(uint32_t lod) {
    if (m_pool->freePages() <= m_config.opportunisticReserve) return memory::kInvalidPage;
    return m_pool->acquire(lod);
}

uint32_t CascadeBudgetCoordinator::acquireOrEvict(uint32_t lod, EvictedPage& outVictim,
                                                  bool& outEvicted, RequestMode mode) {
    const bool allowVisible = (mode == RequestMode::Normal);
    if (mode == RequestMode::Opportunistic) {
        if (overQuota(lod)) return memory::kInvalidPage;
        return acquireOpportunistic(lod);
    }

    if (overQuota(lod)) {
        if (!evictOne(lod, lod, lod, outVictim, allowVisible)) return memory::kInvalidPage;
        ++m_stats.quotaEvictions;
        outEvicted = true;
    }

    uint32_t page = m_pool->acquire(lod);
    if (page != memory::kInvalidPage) return page;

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
        markVisible(*e, lod);
        outPage = e->pageIndex;
        ++m_stats.hits;
        return PageGrant::AlreadyResident;
    }

    ++m_stats.requests[lod];

    m_inFlight.clear();
    m_lastVictim = EvictedPage{};

    if (!ensureResident(key, mode)) {
        unwind();
        ++m_stats.denials[lod];
        return PageGrant::Denied;
    }

    const size_t ancestors = m_inFlight.size() - 1u;
    m_stats.ancestorGrants += ancestors;
    m_inFlight.clear();

    Entry* e = find(key);
    outPage = e->pageIndex;
    ++m_stats.grants[lod];

    if (m_txDepth > 0) m_txProtected.push_back(key);

    if (m_lastVictim.valid()) {
        if (outEvicted) *outEvicted = m_lastVictim;
        return PageGrant::GrantedByEviction;
    }
    return PageGrant::Granted;
}

uint64_t CascadeBudgetCoordinator::lastVisibleFrame(PageKey key) const {
    const Entry* e = find(key);
    return e ? e->visibleFrame : 0ull;
}

bool CascadeBudgetCoordinator::releasePage(PageKey key) {
    if (!m_pool) return false;

    const uint32_t lod = pageKeyLod(key);
    if (lod >= m_config.maxLod) return false;

    Cascade& c = m_cascade[lod];
    const auto it = c.index.find(key);
    if (it == c.index.end()) return false;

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

        if (e.residentChildren != 0) { ++m_stats.pyramidSkips; continue; }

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

    uint32_t lod      = 0;
    uint32_t pos      = 0;
    bool     ruthless = false;
    bool     found    = false;

    for (lod = firstLod; lod <= lastLod && lod < m_config.maxLod; ++lod) {
        if (findVictim(lod,  false, pos)) { found = true; break; }

        if (!allowVisible || !m_config.ruthlessEviction) continue;
        if (findVictim(lod,  true, pos)) { found = ruthless = true; break; }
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

    eraseAt(lod, pos);
    c.cursor = c.ring.empty() ? 0 : ((pos + 1u) % static_cast<uint32_t>(c.ring.size()));

    m_pool->release(outVictim.pageIndex);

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
            if (!seenPages.insert(e.pageIndex).second) return false;

            if (!isRootLod(lod)) {
                const PageKey parent = parentKeyOf(e.key);
                if (!find(parent)) return false;
                ++childCount[parent];
            }
        }
    }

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

}
