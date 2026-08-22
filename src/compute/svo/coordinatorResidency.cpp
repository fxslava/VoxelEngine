#include "compute/svo/coordinatorResidency.h"

#include "core/logger.h"

namespace compute::svo {
bool CoordinatorResidency::initialize(DensityArena* arena, uint32_t gridX, uint32_t gridY,
                                      uint32_t gridZ, uint32_t slotCount) {
    destroy();
    if (!arena || slotCount == 0) return false;
    if (gridX == 0 || gridY == 0 || gridZ == 0) return false;

    m_arena = arena;
    m_gridX = gridX;
    m_gridY = gridY;
    m_gridZ = gridZ;

    m_slotSpace.adopt(0, slotCount);

    CascadeBudgetConfig config;
    config.maxLod           = 1;
    config.ruthlessEviction = true;

    config.opportunisticReserve = slotCount / 8u;

    m_budget.initialize(&m_slotSpace, config);
    m_budget.setOwner(0, this);

    m_stats = CoordinatorResidencyStats{};

    LOG_INFO("[CoordinatorResidency] LOD0 residency is the coordinator's: {} slots, grid {}x{}x{}, "
             "{} slots reserved against opportunistic siblings",
             slotCount, gridX, gridY, gridZ, config.opportunisticReserve);
    return true;
}

void CoordinatorResidency::destroy() {
    m_budget.reset();
    m_slotSpace.destroy();
    m_arena = nullptr;
    m_gridX = m_gridY = m_gridZ = 0;
    m_stats = CoordinatorResidencyStats{};
}

PageKey CoordinatorResidency::keyOf(uint32_t macroIdx) const {
    const uint32_t plane = m_gridX * m_gridZ;
    const uint32_t cy    = macroIdx / plane;
    const uint32_t rem   = macroIdx % plane;
    const uint32_t cz    = rem / m_gridX;
    const uint32_t cx    = rem % m_gridX;

    return makePageKey(static_cast<int32_t>(cx), static_cast<int32_t>(cy),
                       static_cast<int32_t>(cz), 0u);
}

uint32_t CoordinatorResidency::macroOf(PageKey key) const {
    const uint32_t cx = static_cast<uint32_t>(pageKeyX(key));
    const uint32_t cy = static_cast<uint32_t>(pageKeyY(key));
    const uint32_t cz = static_cast<uint32_t>(pageKeyZ(key));
    return cy * m_gridX * m_gridZ + cz * m_gridX + cx;
}

uint32_t CoordinatorResidency::chooseSlot(uint32_t macroIdx, bool ignoreWorkingSetLock,
                                          AcquireMode mode) {
    (void)ignoreWorkingSetLock;

    const PageKey key = keyOf(macroIdx);
    RequestMode request = RequestMode::Normal;
    if (mode == AcquireMode::Opportunistic)         request = RequestMode::Opportunistic;
    else if (mode == AcquireMode::ReplaceInvisible) request = RequestMode::ReplaceInvisible;

    uint32_t    page = memory::kInvalidPage;
    EvictedPage victim;
    const PageGrant grant = m_budget.requestPage(key, page, &victim, request);

    if (grant == PageGrant::Denied) {
        if (request == RequestMode::Normal) ++m_stats.refusals;
        else                                ++m_stats.opportunisticDrops;
        return kInvalidSlot;
    }

    if (grant == PageGrant::AlreadyResident) {
        ++m_stats.desyncs;
        LOG_ERROR("[CoordinatorResidency] chunk {} is resident in the ledger and not in the "
                  "arena -- the two have drifted", macroIdx);
    }

    ++m_stats.grants;
    return page;
}

void CoordinatorResidency::onBound(uint32_t, uint32_t) {
}

void CoordinatorResidency::onUnbound(uint32_t macroIdx, uint32_t) {
    m_budget.releasePage(keyOf(macroIdx));
}

bool CoordinatorResidency::mayEvict(PageKey key) const {
    if (!m_arena) return false;

    const uint32_t slot = m_arena->slotOf(macroOf(key));
    return slot != kInvalidSlot && m_arena->mayEvictSlot(slot);
}

void CoordinatorResidency::onPageRevoked(PageKey, uint32_t) {
}

}
