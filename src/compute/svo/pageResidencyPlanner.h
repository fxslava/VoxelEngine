#pragma once

#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <cstdint>
#include <unordered_set>
#include <vector>

namespace compute::svo {
    struct PageResidencyPlanStats {
        uint64_t plans      = 0;
        uint64_t requested  = 0;
        uint64_t granted    = 0;
        uint64_t refused    = 0;
        uint64_t fundedFree = 0;
        uint64_t fundedByEviction = 0;

        uint64_t candidates = 0;

        uint32_t lastAdditions = 0;
        uint32_t lastEvictions = 0;
        uint32_t lastMatched   = 0;

        MatchBound lastBound = MatchBound::Additions;
    };

    class PageResidencyPlanner {
    public:
        void attach(CascadeBudgetCoordinator* ledger) { m_ledger = ledger; }

        bool isReady() const { return m_ledger != nullptr; }

        uint32_t plan(const std::vector<PageKey>& needed, uint32_t budget,
                      std::vector<PageOperation>& out);

        uint32_t acquireFor(PageKey key);

        uint32_t pageOf(PageKey key) const {
            return m_ledger ? m_ledger->pageOf(key) : memory::kInvalidPage;
        }

        const PageResidencyPlanStats& stats() const { return m_stats; }
        void resetStats() { m_stats = PageResidencyPlanStats{}; }

    private:
        class LedgerView final : public IGeometryLedger {
        public:
            explicit LedgerView(const CascadeBudgetCoordinator* ledger) : m_ledger(ledger) {}

            bool isResident(PageKey key) const override {
                return m_ledger && m_ledger->isResident(key);
            }

            void collectResidentPages(std::vector<ResidentPageView>&) const override {}

        private:
            const CascadeBudgetCoordinator* m_ledger;
        };

        void buildQueues(const std::vector<PageKey>& needed);

        size_t zip(uint32_t budget, std::vector<PageOperation>& out);

        CascadeBudgetCoordinator* m_ledger = nullptr;

        std::vector<NeededChunk>       m_needed;
        std::unordered_set<PageKey>    m_neededSet;
        std::vector<AdditionCandidate> m_additions;
        std::vector<EvictionCandidate> m_evictions;
        std::vector<ResidentPage>      m_resident;
        std::vector<ResidentPageView>  m_residentView;
        std::vector<uint8_t>           m_taken;
        std::vector<PageKey>           m_oneKey;

        PageResidencyPlanStats m_stats;
    };

}
