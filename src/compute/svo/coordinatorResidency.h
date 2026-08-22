#pragma once

#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/densityArena.h"

#include <cstdint>

namespace compute::svo {
    struct CoordinatorResidencyStats {
        uint64_t grants   = 0;
        uint64_t refusals = 0;

        uint64_t opportunisticDrops = 0;

        uint64_t desyncs = 0;
    };

    class CoordinatorResidency final : public IArenaResidency, public ICascadePageOwner {
    public:
        bool initialize(DensityArena* arena, uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                        uint32_t slotCount);
        void destroy();

        bool isReady() const { return m_arena != nullptr; }

        void beginFrame() { m_budget.beginFrame(); }

        bool noteVisible(uint32_t macroIdx) { return m_budget.noteVisible(keyOf(macroIdx)); }

        CascadeBudgetCoordinator& budget() { return m_budget; }

        uint32_t chooseSlot(uint32_t macroIdx, bool ignoreWorkingSetLock,
                            AcquireMode mode) override;
        void     onBound(uint32_t macroIdx, uint32_t slot) override;
        void     onUnbound(uint32_t macroIdx, uint32_t slot) override;

        bool mayEvict(PageKey key) const override;
        void onPageRevoked(PageKey key, uint32_t pageIndex) override;

        PageKey  keyOf(uint32_t macroIdx) const;
        uint32_t macroOf(PageKey key) const;

        const CascadeBudgetCoordinator&  budgetView() const { return m_budget; }
        const CoordinatorResidencyStats& stats()      const { return m_stats; }

    private:
        DensityArena* m_arena = nullptr;

        memory::UnifiedPagePool  m_slotSpace;
        CascadeBudgetCoordinator m_budget;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        CoordinatorResidencyStats m_stats;
    };

}
