#include "compute/svo/globalPageManager.h"

#include "compute/svo/svoManager.h"
#include "compute/svo/wave41Trace.h"
#include "core/logger.h"

namespace compute::svo {
    bool GlobalPageManager::initialize(SvoManager* svo, memory::UnifiedPagePool* pool,
                                       const CascadeBudgetConfig& config) {
        destroy();
        if (!svo || !pool || !pool->isReady()) return false;

        m_svo  = svo;
        m_pool = pool;

        svo->setPoolArenaOwned(true);

        m_budget.initialize(pool, config);

        LOG_INFO("[GlobalPageManager] One unpartitioned ledger over {} pool pages across {} "
                 "cascades. There is no per-cascade ceiling: what protects the coarse horizon is "
                 "the addition queue's coarse-first order, not a quota.",
                 pool->pageCount(), config.maxLod);

        return true;
    }

    void GlobalPageManager::destroy() {
        m_budget.reset();
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_owner[lod].destroy();
            m_cascadeVeto[lod] = nullptr;
            m_pinSink[lod]     = nullptr;
        }
        m_pins.clear();
        m_svo   = nullptr;
        m_pool  = nullptr;
        m_stats = GlobalPageManagerStats{};
        resetResidencyStats();
    }

    bool GlobalPageManager::registerCascade(uint32_t lod, IPageEvictionVeto* veto,
                                            IPagePinSink* pins) {
        if (!m_svo || lod >= SVO_MAX_LODS) return false;
        if (lod >= m_budget.maxLod()) {
            LOG_ERROR("[GlobalPageManager] Cascade {} is outside the ledger's {} cascades; its "
                      "pages would be granted with no entry to revoke.", lod, m_budget.maxLod());
            return false;
        }

        if (!m_owner[lod].initialize(m_svo, lod, this)) {
            LOG_ERROR("[GlobalPageManager] Cascade {} could not take ownership of its page table; "
                      "it stays unregistered rather than paging with no way to stamp a revoke.",
                      lod);
            return false;
        }

        m_cascadeVeto[lod] = veto;
        m_pinSink[lod]     = pins;

        m_budget.setOwner(lod, &m_owner[lod]);
        return true;
    }

    void GlobalPageManager::setEvictionStateResolver(uint32_t lod,
                                                     CascadePageOwner::StateResolver resolver) {
        if (lod >= SVO_MAX_LODS) return;
        m_owner[lod].setEvictionStateResolver(std::move(resolver));
    }

    uint32_t GlobalPageManager::planResidency(const std::vector<PageKey>& needed, uint32_t budget,
                                              std::vector<PageOperation>& out,
                                              const std::unordered_set<PageKey>* protectedPages,
                                              const std::unordered_map<PageKey, VistaDemand>* priorities) {
        out.clear();
        if (!m_pool || needed.empty()) return 0;

        ++m_residency.plans;

        m_needed.clear();
        m_needed.reserve(needed.size());
        for (const PageKey key : needed) {
            if (key == kInvalidPageKey) continue;
            NeededChunk chunk{key};
            if (priorities) {
                const auto hit = priorities->find(key);
                if (hit != priorities->end()) chunk.demand = hit->second;
            }
            m_needed.push_back(chunk);
        }

        expandNeededAncestors(m_needed, m_budget.maxLod());

        m_neededSet.clear();
        m_neededSet.reserve(m_needed.size());
        for (const NeededChunk& chunk : m_needed) m_neededSet.insert(chunk.key);

        const LedgerView view(&m_budget);
        buildAdditionQueue(m_needed, view, m_additions);

        m_budget.collectResidentPages(m_resident);

        m_residentView.clear();
        m_residentView.reserve(m_resident.size());
        for (const ResidentPage& page : m_resident) {
            if (!page.ownerAllowsEviction || page.visibleFrame == m_budget.frame()) continue;

            ResidentPageView v;
            v.key              = page.key;
            v.slot             = page.pageIndex;
            v.lastVisibleFrame = page.visibleFrame;
            v.residentChildren = page.residentChildren;
            m_residentView.push_back(v);
        }

        if (protectedPages) m_neededSet.insert(protectedPages->begin(),protectedPages->end());
        buildEvictionQueue(m_residentView, m_neededSet, m_evictions);
        m_residency.candidates += m_evictions.size();

        const size_t matched =
            zipDensity(m_additions, m_evictions, m_budget.freePages(), budget, out);

        const uint32_t granted = matched ? m_budget.applyOperations(out) : 0;
        if (traceDecisions()) {
            for (size_t i=0; i<m_additions.size(); ++i) {
                const auto& c=m_additions[i];
                const auto k=c.key;
                tracePage(i>=matched ? "densityWait" : out[i].granted ? "densityGrant" : "densityRefuse",
                          {pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)}, uint32_t(i), c.demand.priority);
            }
        }
        m_residency.requested     += m_additions.size();
        m_residency.lastAdditions  = static_cast<uint32_t>(m_additions.size());
        m_residency.lastEvictions  = static_cast<uint32_t>(m_evictions.size());
        m_residency.lastMatched    = static_cast<uint32_t>(matched);

        if (matched == m_additions.size()) m_residency.lastBound = MatchBound::Additions;
        else if (matched == budget)        m_residency.lastBound = MatchBound::Budget;
        else                               m_residency.lastBound = MatchBound::Supply;

        if (matched == 0) return 0;

        for (const PageOperation& op : out) {
            if (wave41Tracing()) {
                const auto note = [&](const char* event, PageKey k) {
                    tracePage(event,{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)},op.page,0);
                };
                if (op.evicted && traceDecisions()) note("densityExchange",op.evictKey);
                if (op.evicted) note("densityEvict", op.evictKey);
                if (op.granted) note("densityAdd", op.addKey);
            }
            if (!op.granted)     ++m_residency.refused;
            else if (op.evicted) ++m_residency.fundedByEviction;
            else                 ++m_residency.fundedFree;
        }
        m_residency.granted += granted;

        return granted;
    }

    void GlobalPageManager::retireColdLeaves(const std::unordered_set<PageKey>& protectedPages,
                                              uint64_t retainSince) {
        // One generation of leaves per sweep. Revoke through the registered
        // owner to invalidate its page table and drop pending slot metadata.
        std::vector<PageKey> keys;
        for (auto l=m_budget.maxLod(); l-- > 0;) {
            m_budget.collectResident(l,keys);
            for (auto k : keys) {
                if (protectedPages.count(k) || m_budget.residentChildren(k) ||
                    !retireCold(m_budget.lastVisibleFrame(k),retainSince)) continue;
                const auto slot=m_budget.pageOf(k);
                if (m_budget.retireLeaf(k)) {
                    if (traceDecisions()) tracePage("densityCold",{l,pageKeyX(k),pageKeyY(k),pageKeyZ(k)},slot,0);
                    tracePage("densityEvict",{l,pageKeyX(k),pageKeyY(k),pageKeyZ(k)},slot,0);
                }
            }
        }
    }

    bool GlobalPageManager::releasePage(PageKey key) {
        return m_budget.releasePage(key);
    }

    bool GlobalPageManager::pin(PageKey key) {
        const uint32_t lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS) return false;

        if (m_pinSink[lod]) {
            const bool ok = m_pinSink[lod]->pinPage(key);
            if (ok) ++m_stats.pins;
            return ok;
        }

        if (!m_budget.isResident(key)) return false;

        ++m_pins[key];
        ++m_stats.pins;
        m_stats.pinnedPages = static_cast<uint32_t>(m_pins.size());
        return true;
    }

    bool GlobalPageManager::unpin(PageKey key) {
        const uint32_t lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS) return false;

        if (m_pinSink[lod]) {
            const bool ok = m_pinSink[lod]->unpinPage(key);
            if (ok) ++m_stats.unpins;
            return ok;
        }

        const auto it = m_pins.find(key);
        if (it == m_pins.end()) {
            LOG_WARN("[GlobalPageManager] unpin of cascade-{} page ({}, {}, {}) which holds no pin.",
                     lod, pageKeyX(key), pageKeyY(key), pageKeyZ(key));
            return false;
        }

        if (--it->second == 0) m_pins.erase(it);
        ++m_stats.unpins;
        m_stats.pinnedPages = static_cast<uint32_t>(m_pins.size());
        return true;
    }

    uint32_t GlobalPageManager::pinCount(PageKey key) const {
        const uint32_t lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS) return 0;

        if (m_pinSink[lod]) return m_pinSink[lod]->pinCountOf(key);

        const auto it = m_pins.find(key);
        return it == m_pins.end() ? 0u : it->second;
    }

    uint32_t GlobalPageManager::pinnedPages(uint32_t lod) const {
        if (lod >= SVO_MAX_LODS) return 0;

        if (m_pinSink[lod]) {
            uint32_t pinned = 0;
            m_budget.collectResident(lod, m_pinScratch);
            for (const PageKey key : m_pinScratch) {
                if (m_pinSink[lod]->pinCountOf(key) > 0) ++pinned;
            }
            return pinned;
        }

        uint32_t pinned = 0;
        for (const auto& [key, count] : m_pins) {
            if (count > 0 && pageKeyLod(key) == lod) ++pinned;
        }
        return pinned;
    }

    bool GlobalPageManager::hasHeadroom() const {
        return m_pool && m_pool->freePages() > 0;
    }

    bool GlobalPageManager::mayEvict(PageKey key) const {
        GlobalPageManagerStats& stats = const_cast<GlobalPageManagerStats&>(m_stats);

        const auto it = m_pins.find(key);
        if (it != m_pins.end() && it->second > 0) {
            ++stats.pinVetoes;
            return false;
        }

        const uint32_t lod = pageKeyLod(key);
        if (lod < SVO_MAX_LODS && m_cascadeVeto[lod] && !m_cascadeVeto[lod]->mayEvict(key)) {
            ++stats.vetoedByCascade;
            return false;
        }

        return true;
    }

    bool GlobalPageManager::validate() const {
        if (!m_pool) return true;
        return m_budget.validate() && m_pool->validate();
    }

}
