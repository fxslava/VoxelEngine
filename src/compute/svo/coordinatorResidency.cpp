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

    // One entry per slot, base zero, never dereferenced. See the file header.
    m_slotSpace.adopt(0, slotCount);

    CascadeBudgetConfig config;
    config.maxLod           = 1;      // LOD0 only until CoarsePager migrates
    config.ruthlessEviction = true;

    // What "abundant free space" means here, and it is a FIRST GUESS: an eighth
    // of the cache stays clear of chunks nobody asked for, so a burst of real
    // requests is not already fighting the siblings of the last one. Nothing has
    // profiled this; it is the number to move first if sibling hit rate or
    // refusals look wrong.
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
    // macroIdx = cy * gridX * gridZ + cz * gridX + cx, the order the fine page
    // table uses. Spelled once here and inverted once below.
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
    // ⚠️ THE LOCK IS DELIBERATELY IGNORED. workingSetLockTicks is the mechanism
    // pillar 2 deletes: under visibility dictatorship an unrequested chunk is a
    // garbage candidate immediately, and the ruthless pass -- not a lock -- is
    // what keeps the near field from eating the horizon. The parameter stays in
    // the interface because the built-in LRU still honours it.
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
        // The arena only asks on a MISS, so the coordinator claiming this chunk
        // is already resident means the two ledgers disagree about who holds
        // what. The arena's bind is authoritative and re-syncs us, but the
        // divergence itself is the bug and must not pass silently.
        ++m_stats.desyncs;
        LOG_ERROR("[CoordinatorResidency] chunk {} is resident in the ledger and not in the "
                  "arena -- the two have drifted", macroIdx);
    }

    ++m_stats.grants;
    return page;   // a coordinator page IS an arena slot
}

void CoordinatorResidency::onBound(uint32_t, uint32_t) {
    // Nothing: requestPage() already inserted the entry, and it is the same
    // call that produced the slot the arena is binding into.
}

void CoordinatorResidency::onUnbound(uint32_t macroIdx, uint32_t) {
    // Returns false when the coordinator's own eviction already removed it,
    // which is the common path: requestPage() evicts, the arena then unbinds
    // the tenant of the slot it was handed. The call matters for every OTHER
    // route out of residency -- reset() above all -- where the arena is the one
    // letting go and the ledger would otherwise keep the entry forever.
    m_budget.releasePage(keyOf(macroIdx));
}

bool CoordinatorResidency::mayEvict(PageKey key) const {
    if (!m_arena) return false;

    // THE ONE RULE is the arena's to answer, not this class's to re-derive.
    const uint32_t slot = m_arena->slotOf(macroOf(key));
    return slot != kInvalidSlot && m_arena->mayEvictSlot(slot);
}

void CoordinatorResidency::onPageRevoked(PageKey, uint32_t) {
    // ⚠️ DELIBERATELY EMPTY, AND NOT AN OVERSIGHT. The coordinator revokes the
    // slot and hands it straight back to the acquire that paid for it; the arena
    // then sees that slot occupied and runs its own unbind -- the eviction
    // accounting, the refault window, the generation reset. Doing any of it here
    // would do it twice, and the second time against a slot whose occupant has
    // already changed.
}

} // namespace compute::svo
