#include "compute/svo/coordinatorResidency.h"

#include "core/logger.h"

namespace compute::svo {
bool CoordinatorResidency::initialize(DensityArena* arena, GlobalPageManager* pages,
                                      uint32_t gridX, uint32_t gridY, uint32_t gridZ) {
    destroy();
    if (!arena || !pages || !pages->isReady()) return false;
    if (gridX == 0 || gridY == 0 || gridZ == 0) return false;

    m_arena = arena;
    m_pages = pages;
    m_gridX = gridX;
    m_gridY = gridY;
    m_gridZ = gridZ;

    m_stats = CoordinatorResidencyStats{};

    LOG_INFO("[CoordinatorResidency] LOD0 draws from the global ledger: grid {}x{}x{}, ceiling {} "
             "pages over {} arena slots. A slot index IS a pool page index -- the two spaces the "
             "arena and the coordinator used to keep apart are now one.",
             gridX, gridY, gridZ, m_pages->quotaOf(0), m_arena->config().slotCount);
    return true;
}

void CoordinatorResidency::destroy() {
    m_arena = nullptr;
    m_pages = nullptr;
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
    if (!m_pages) return kInvalidSlot;

    const PageKey key = keyOf(macroIdx);
    RequestMode request = RequestMode::Normal;
    if (mode == AcquireMode::Opportunistic)         request = RequestMode::Opportunistic;
    else if (mode == AcquireMode::ReplaceInvisible) request = RequestMode::ReplaceInvisible;

    uint32_t    page = memory::kInvalidPage;
    EvictedPage victim;
    const PageGrant grant = m_pages->requestPage(key, page, &victim, request);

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
    if (m_pages) m_pages->releasePage(keyOf(macroIdx));
}

bool CoordinatorResidency::mayEvict(PageKey key) const {
    if (!m_arena) return false;

    const uint32_t slot = m_arena->slotOf(macroOf(key));
    return slot != kInvalidSlot && m_arena->mayEvictSlot(slot);
}

bool CoordinatorResidency::pinPage(PageKey key) {
    return m_arena && m_arena->pin(macroOf(key));
}

bool CoordinatorResidency::unpinPage(PageKey key) {
    return m_arena && m_arena->unpin(macroOf(key));
}

uint32_t CoordinatorResidency::pinCountOf(PageKey key) const {
    return m_arena ? m_arena->pinCount(macroOf(key)) : 0u;
}

void CoordinatorResidency::onPageRevoked(PageKey key, uint32_t pageIndex) {
    (void)pageIndex;
    if (!m_arena) return;

    bool wasDirty = false;
    if (!m_arena->releaseSlotFor(macroOf(key), &wasDirty)) {
        ++m_stats.strayRevokes;
        return;
    }

    ++m_stats.evictions;
    if (wasDirty) ++m_stats.discards;
}

bool CoordinatorResidency::hasSpaceForOneMore() const {
    if (!m_arena || !m_pages) return false;
    return m_pages->hasHeadroom(0) || m_arena->hasEvictableResident();
}

}
