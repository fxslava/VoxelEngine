#pragma once

#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/cascadePageOwner.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo {
    class SvoManager;

    class IPagePinSink {
    public:
        virtual ~IPagePinSink() = default;

        virtual bool     pinPage(PageKey key)          = 0;
        virtual bool     unpinPage(PageKey key)        = 0;
        virtual uint32_t pinCountOf(PageKey key) const = 0;
    };

    struct PageResidencyStats {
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

    struct GlobalPageManagerStats {
        uint64_t pins   = 0;
        uint64_t unpins = 0;

        uint64_t pinVetoes = 0;

        uint64_t vetoedByCascade = 0;

        uint32_t pinnedPages = 0;
    };

    class GlobalPageManager final : public IPageEvictionVeto {
    public:
        bool initialize(SvoManager* svo, memory::UnifiedPagePool* pool,
                        const CascadeBudgetConfig& config = {});
        void destroy();

        bool isReady() const { return m_pool != nullptr; }

        bool registerCascade(uint32_t lod, IPageEvictionVeto* veto, IPagePinSink* pins);

        void setEvictionStateResolver(uint32_t lod, CascadePageOwner::StateResolver resolver);

        uint32_t planResidency(const std::vector<PageKey>& needed, uint32_t budget,
                               std::vector<PageOperation>& out,
                               const std::unordered_set<PageKey>* protectedPages = nullptr,
                               const std::unordered_map<PageKey, VistaDemand>* priorities = nullptr);

        void retireColdLeaves(const std::unordered_set<PageKey>& protectedPages, uint64_t retainSince);

        const PageResidencyStats& residencyStats() const { return m_residency; }
        void resetResidencyStats() { m_residency = PageResidencyStats{}; }

        bool     releasePage(PageKey key);
        uint32_t pageOf(PageKey key) const { return m_budget.pageOf(key); }
        bool     isResident(PageKey key) const { return m_budget.isResident(key); }

        bool     pin(PageKey key);
        bool     unpin(PageKey key);
        uint32_t pinCount(PageKey key) const;
        uint32_t pinnedPages(uint32_t lod) const;

        void beginFrame() { m_budget.beginFrame(); }
        bool noteVisible(PageKey key) { return m_budget.noteVisible(key); }

        CascadePageOwner* owner(uint32_t lod) {
            return lod < SVO_MAX_LODS && m_owner[lod].isReady() ? &m_owner[lod] : nullptr;
        }

        CascadeBudgetCoordinator&       coordinator()       { return m_budget; }
        const CascadeBudgetCoordinator& coordinatorView() const { return m_budget; }

        const CascadeBudgetStats&     stats()     const { return m_budget.stats(); }
        const GlobalPageManagerStats& pinStats()  const { return m_stats; }

        bool hasHeadroom() const;

        bool mayEvict(PageKey key) const override;

        bool validate() const;

    private:
        SvoManager*              m_svo  = nullptr;
        memory::UnifiedPagePool* m_pool = nullptr;

        CascadeBudgetCoordinator m_budget;
        CascadePageOwner         m_owner[SVO_MAX_LODS];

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

        std::vector<NeededChunk>       m_needed;
        std::unordered_set<PageKey>    m_neededSet;
        std::vector<AdditionCandidate> m_additions;
        std::vector<EvictionCandidate> m_evictions;
        std::vector<ResidentPage>      m_resident;
        std::vector<ResidentPageView>  m_residentView;

        PageResidencyStats m_residency;

        IPageEvictionVeto* m_cascadeVeto[SVO_MAX_LODS] = {};
        IPagePinSink*      m_pinSink[SVO_MAX_LODS]     = {};

        std::unordered_map<PageKey, uint32_t> m_pins;

        mutable std::vector<PageKey> m_pinScratch;

        GlobalPageManagerStats m_stats;
    };

}
