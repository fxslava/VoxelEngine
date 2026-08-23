#pragma once

#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/globalPageManager.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    struct CoordinatorResidencyStats {
        uint64_t grants   = 0;
        uint64_t refusals = 0;

        uint64_t desyncs = 0;

        uint64_t evictions = 0;

        uint64_t discards = 0;

        uint64_t strayRevokes = 0;

        uint64_t onDemandGrants = 0;

        uint64_t unpredicted = 0;
    };

    class CoordinatorResidency final : public IArenaResidency,
                                       public IPageEvictionVeto,
                                       public IPagePinSink {
    public:
        bool initialize(DensityArena* arena, GlobalPageManager* pages,
                        uint32_t gridX, uint32_t gridY, uint32_t gridZ);
        void destroy();

        bool isReady() const { return m_arena != nullptr && m_pages != nullptr; }

        void beginFrame() { if (m_pages) m_pages->beginFrame(); }

        bool noteVisible(uint32_t macroIdx) {
            return m_pages && m_pages->noteVisible(keyOf(macroIdx));
        }

        GlobalPageManager*        pages()  { return m_pages; }
        CascadeBudgetCoordinator& budget() { return m_pages->coordinator(); }

        uint32_t chooseSlot(uint32_t macroIdx) override;
        void     onBound(uint32_t macroIdx, uint32_t slot) override;
        void     onUnbound(uint32_t macroIdx, uint32_t slot) override;

        bool mayEvict(PageKey key) const override;

        bool     pinPage(PageKey key) override;
        bool     unpinPage(PageKey key) override;
        uint32_t pinCountOf(PageKey key) const override;

        PageKey  keyOf(uint32_t macroIdx) const;
        uint32_t macroOf(PageKey key) const;

        bool hasSpaceForOneMore() const;

        // A page the frame reads must have been granted in Phase 1. Only a caller
        // outside the frame -- an edit, the streamer, an authoring pass -- may still
        // ask for one on the spot, and every time it does it is counted here.
        void setDemandGrants(bool allowed) { m_demandGrants = allowed; }

        void onPageRevoked(PageKey key, uint32_t pageIndex);

        const CoordinatorResidencyStats& stats() const { return m_stats; }

    private:
        DensityArena*      m_arena = nullptr;
        GlobalPageManager* m_pages = nullptr;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        bool     m_demandGrants = true;

        std::vector<PageKey> m_oneKey;
        std::vector<PageOperation> m_ops;

        CoordinatorResidencyStats m_stats;
    };

}
