#include "compute/svo/pageResidencyPlanner.h"

#include <algorithm>

namespace compute::svo {

    void PageResidencyPlanner::buildQueues(const std::vector<PageKey>& needed) {
        m_needed.clear();
        m_needed.reserve(needed.size());
        for (const PageKey key : needed) {
            if (key != kInvalidPageKey) m_needed.push_back({ key, 0.0f });
        }

        expandNeededAncestors(m_needed, m_ledger->maxLod());

        m_neededSet.clear();
        m_neededSet.reserve(m_needed.size());
        for (const NeededChunk& chunk : m_needed) m_neededSet.insert(chunk.key);

        const LedgerView view(m_ledger);
        buildAdditionQueue(m_needed, view, m_additions);

        m_ledger->collectResidentPages(m_resident);

        m_residentView.clear();
        m_residentView.reserve(m_resident.size());
        for (const ResidentPage& page : m_resident) {
            if (!page.ownerAllowsEviction) continue;

            ResidentPageView v;
            v.key              = page.key;
            v.slot             = page.pageIndex;
            v.lastVisibleFrame = page.visibleFrame;
            v.residentChildren = page.residentChildren;
            m_residentView.push_back(v);
        }

        buildEvictionQueue(m_residentView, m_neededSet, m_evictions);

        m_stats.candidates += m_evictions.size();
    }

    size_t PageResidencyPlanner::zip(uint32_t budget, std::vector<PageOperation>& out) {
        m_taken.assign(m_evictions.size(), 0u);

        uint32_t poolFree = m_ledger->freePages();

        uint32_t room[SVO_MAX_LODS] = { 0 };
        for (uint32_t lod = 0; lod < m_ledger->maxLod(); ++lod) {
            const uint32_t ceiling = m_ledger->config().maxPagesPerCascade[lod];
            room[lod] = (ceiling == 0) ? UINT32_MAX
                                       : (ceiling > m_ledger->residentPages(lod)
                                              ? ceiling - m_ledger->residentPages(lod)
                                              : 0u);
        }

        const auto takeVictim = [&](uint32_t sameLod) -> PageKey {
            for (size_t i = 0; i < m_evictions.size(); ++i) {
                if (m_taken[i]) continue;
                if (sameLod < SVO_MAX_LODS && pageKeyLod(m_evictions[i].key) != sameLod) continue;

                m_taken[i] = 1u;
                return m_evictions[i].key;
            }
            return kInvalidPageKey;
        };

        out.reserve(m_additions.size());

        for (const AdditionCandidate& add : m_additions) {
            if (out.size() >= budget) break;

            const uint32_t lod = pageKeyLod(add.key);

            PageOperation op;
            op.addKey = add.key;

            if (room[lod] == 0) {
                op.evictKey = takeVictim(lod);
                if (op.evictKey == kInvalidPageKey) continue;
            } else if (poolFree == 0) {
                op.evictKey = takeVictim(SVO_MAX_LODS);
                if (op.evictKey == kInvalidPageKey) continue;
            } else {
                --poolFree;
                if (room[lod] != UINT32_MAX) --room[lod];
            }

            out.push_back(op);
        }

        return out.size();
    }

    uint32_t PageResidencyPlanner::plan(const std::vector<PageKey>& needed, uint32_t budget,
                                        std::vector<PageOperation>& out) {
        out.clear();
        if (!m_ledger || needed.empty()) return 0;

        ++m_stats.plans;

        buildQueues(needed);

        const size_t matched = zip(budget, out);

        m_stats.requested     += m_additions.size();
        m_stats.lastAdditions  = static_cast<uint32_t>(m_additions.size());
        m_stats.lastEvictions  = static_cast<uint32_t>(m_evictions.size());
        m_stats.lastMatched    = static_cast<uint32_t>(matched);

        if (matched == m_additions.size()) m_stats.lastBound = MatchBound::Additions;
        else if (matched == budget)        m_stats.lastBound = MatchBound::Budget;
        else                               m_stats.lastBound = MatchBound::Supply;

        if (matched == 0) return 0;

        const uint32_t granted = m_ledger->applyOperations(out);

        for (const PageOperation& op : out) {
            if (!op.granted)     ++m_stats.refused;
            else if (op.evicted) ++m_stats.fundedByEviction;
            else                 ++m_stats.fundedFree;
        }
        m_stats.granted += granted;

        return granted;
    }

    uint32_t PageResidencyPlanner::acquireFor(PageKey key) {
        if (!m_ledger || key == kInvalidPageKey) return memory::kInvalidPage;

        const uint32_t resident = m_ledger->pageOf(key);
        if (resident != memory::kInvalidPage) return resident;

        m_oneKey.assign(1, key);

        std::vector<PageOperation> ops;
        plan(m_oneKey, UINT32_MAX, ops);

        return m_ledger->pageOf(key);
    }

}
