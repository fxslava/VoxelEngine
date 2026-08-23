#include "compute/svo/globalPageManager.h"

#include "compute/svo/svoManager.h"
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
        m_planner.attach(&m_budget);

        uint32_t quotaTotal = 0;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) quotaTotal += config.maxPagesPerCascade[lod];

        LOG_INFO("[GlobalPageManager] One ledger over {} pool pages, {} cascades, ceilings summing "
                 "to {} pages. A ceiling is what a cascade may hold, not what it holds from the "
                 "start -- nothing is reserved.",
                 pool->pageCount(), config.maxLod, quotaTotal);

        if (quotaTotal > pool->pageCount()) {
            LOG_INFO("[GlobalPageManager] The ceilings oversubscribe the pool by {} pages. That is "
                     "the point: a cascade that is idle lends its share to one that is thrashing.",
                     quotaTotal - pool->pageCount());
        }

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

    uint32_t GlobalPageManager::acquirePageFor(PageKey key) {
        if (!m_pool) return memory::kInvalidPage;
        return m_planner.acquireFor(key);
    }

    uint32_t GlobalPageManager::planResidency(const std::vector<PageKey>& needed, uint32_t budget,
                                              std::vector<PageOperation>& out) {
        out.clear();
        if (!m_pool) return 0;
        return m_planner.plan(needed, budget, out);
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

    bool GlobalPageManager::hasHeadroom(uint32_t lod) const {
        if (!m_pool || lod >= SVO_MAX_LODS) return false;
        if (m_pool->freePages() == 0) return false;

        const uint32_t quota = m_budget.config().maxPagesPerCascade[lod];
        return quota == 0 || m_budget.residentPages(lod) < quota;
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
