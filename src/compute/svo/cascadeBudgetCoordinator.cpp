#include "compute/svo/cascadeBudgetCoordinator.h"

#include "core/logger.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace compute::svo {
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
        ++m_stats.temperatureUpdates;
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

uint32_t CascadeBudgetCoordinator::brokenMipChains() const {
    uint32_t broken = 0;

    for (uint32_t lod = 0; lod < m_config.maxLod; ++lod) {
        if (isRootLod(lod)) continue;

        for (const Entry& e : m_cascade[lod].ring) {
            if (e.key == kInvalidPageKey) continue;
            if (!find(parentKeyOf(e.key))) ++broken;
        }
    }
    return broken;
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

void CascadeBudgetCoordinator::insertEntry(PageKey key, uint32_t page) {
    const uint32_t lod = pageKeyLod(key);
    Cascade& c = m_cascade[lod];

    Entry entry;
    entry.key          = key;
    entry.pageIndex    = page;
    // Grants include ghost neighbours and ancestors. Only camera feedback heats a page.
    entry.visibleFrame = 0;

    c.index[key] = static_cast<uint32_t>(c.ring.size());
    c.ring.push_back(entry);

    if (!isRootLod(lod)) {
        if (Entry* parent = find(parentKeyOf(key))) ++parent->residentChildren;
    }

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

void CascadeBudgetCoordinator::collectResidentPages(std::vector<ResidentPage>& out) const {
    out.clear();

    size_t total = 0;
    for (uint32_t lod = 0; lod < m_config.maxLod; ++lod) total += m_cascade[lod].ring.size();
    out.reserve(total);

    for (uint32_t lod = 0; lod < m_config.maxLod; ++lod) {
        for (const Entry& e : m_cascade[lod].ring) {
            ResidentPage view;
            view.key              = e.key;
            view.pageIndex        = e.pageIndex;
            view.visibleFrame     = e.visibleFrame;
            view.residentChildren = e.residentChildren;
            view.ownerAllowsEviction =
                !m_cascade[lod].owner || m_cascade[lod].owner->mayEvict(e.key);
            out.push_back(view);
        }
    }
}

bool CascadeBudgetCoordinator::hasHeadroom() const {
    return m_pool && m_pool->freePages() > 0;
}

uint32_t CascadeBudgetCoordinator::freePages() const {
    return m_pool ? m_pool->freePages() : 0u;
}

bool CascadeBudgetCoordinator::revoke(PageKey key) {
    const uint32_t lod = pageKeyLod(key);
    if (lod >= m_config.maxLod) return false;

    Cascade& c = m_cascade[lod];
    const auto it = c.index.find(key);
    if (it == c.index.end()) return false;

    const Entry& e = c.ring[it->second];
    if (e.residentChildren != 0) return false;
    if (c.owner && !c.owner->mayEvict(key)) return false;

    const uint32_t pos  = it->second;
    const uint32_t page = e.pageIndex;

    eraseAt(lod, pos);
    m_pool->release(page);

    if (c.owner) c.owner->onPageRevoked(key, page);

    ++m_stats.evictions[lod];
    return true;
}

uint32_t CascadeBudgetCoordinator::applyOperations(std::vector<PageOperation>& ops) {
    uint32_t granted = 0;
    if (!m_pool) return 0;

    for (PageOperation& op : ops) {
        op.page    = memory::kInvalidPage;
        op.granted = false;
        op.evicted = false;

        const uint32_t lod = pageKeyLod(op.addKey);
        if (op.addKey == kInvalidPageKey || lod >= m_config.maxLod) continue;

        if (Entry* resident = find(op.addKey)) {
            op.page    = resident->pageIndex;
            op.granted = true;
            ++m_stats.hits;
            ++granted;
            continue;
        }

        ++m_stats.requests[lod];

        if (!isRootLod(lod) && !find(parentKeyOf(op.addKey))) {
            ++m_stats.orphanRefusals;
            ++m_stats.denials[lod];
            continue;
        }

        // An earlier hit or refusal can leave a free slot that was
        // assigned to another operation when the queue was zipped.
        if (op.evicts() && !m_pool->freePages()) {
            if (isVisible(op.evictKey) || !revoke(op.evictKey)) {
                ++m_stats.victimRefusals;
                ++m_stats.denials[lod];
                continue;
            }
            op.evicted = true;
        }

        const uint32_t page = m_pool->acquire(lod);
        if (page == memory::kInvalidPage) {
            ++m_stats.denials[lod];
            continue;
        }

        insertEntry(op.addKey, page);
        op.page    = page;
        op.granted = true;
        ++m_stats.grants[lod];
        ++granted;
    }

    return granted;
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
