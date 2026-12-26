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

    LOG_INFO("[CoordinatorResidency] LOD0 draws from the global ledger: grid {}x{}x{} over {} "
             "arena slots, under no ceiling of its own. A slot index IS a pool page index -- the "
             "two spaces the arena and the coordinator used to keep apart are now one.",
             gridX, gridY, gridZ, m_arena->config().slotCount);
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

uint32_t CoordinatorResidency::chooseSlot(uint32_t macroIdx) {
    if (!m_pages) return kInvalidSlot;

    const PageKey key = keyOf(macroIdx);

    // Phase 3 grants pages in bulk, then the pager binds the selected slots.
    uint32_t page = m_pages->pageOf(key);

    const bool planned = page != memory::kInvalidPage;
    if (!planned) {
        if (!m_demandGrants) {
            ++m_stats.unpredicted;
            ++m_stats.refusals;
            return kInvalidSlot;
        }

        m_oneKey.assign(1, key);
        m_pages->planResidency(m_oneKey, UINT32_MAX, m_ops);
        page = m_pages->pageOf(key);

        if (page == memory::kInvalidPage) {
            ++m_stats.refusals;
            return kInvalidSlot;
        }
        ++m_stats.onDemandGrants;
    }

    // A real revoke removes the old arena tenant before this bind. Never
    // let acquire() silently unbind an unrelated owner on a lost revoke.
    const auto tenant = m_arena->macroAt(page);
    if (tenant != UINT32_MAX && tenant != macroIdx) {
        ++m_stats.desyncs;
        ++m_stats.refusals;
        LOG_ERROR("[CoordinatorResidency] Refusing page {} for chunk {}, still bound to {}",
                  page, macroIdx, tenant);
        return kInvalidSlot;
    }
    if (planned) ++m_stats.planned;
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
    // A grant awaiting data has no slot owner yet. Leaving visibility must release it too.
    return slot == kInvalidSlot || m_arena->mayEvictSlot(slot);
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

    if (!m_arena->releaseSlotFor(macroOf(key))) return; // still awaiting data

    ++m_stats.evictions;
    ++m_stats.discards;
}

bool CoordinatorResidency::hasSpaceForOneMore() const {
    if (!m_arena || !m_pages) return false;
    return m_pages->hasHeadroom() || m_arena->hasEvictableResident();
}

}
