#include "compute/svo/densityArena.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::svo {
const char* toString(SlotState state) {
    switch (state) {
        case SlotState::Free:     return "Free";
        case SlotState::Resident: return "Resident";
        case SlotState::Encoding: return "Encoding";
    }
    return "?";
}

const char* toString(WriteSource source) {
    switch (source) {
        case WriteSource::Procedural: return "Procedural";
        case WriteSource::UserEdit:   return "UserEdit";
        case WriteSource::Voxelized:  return "Voxelized";
    }
    return "?";
}

const char* toString(AcquireStatus status) {
    switch (status) {
        case AcquireStatus::AlreadyResident: return "AlreadyResident";
        case AcquireStatus::Acquired:        return "Acquired";
        case AcquireStatus::Full:            return "Full";
    }
    return "?";
}

void DensityArena::lruUnlink(uint32_t slot) {
    if (!m_inLru[slot]) return;

    const uint32_t prev = m_lruPrev[slot];
    const uint32_t next = m_lruNext[slot];

    if (prev != kInvalidSlot) m_lruNext[prev] = next; else m_lruHead = next;
    if (next != kInvalidSlot) m_lruPrev[next] = prev; else m_lruTail = prev;

    m_lruPrev[slot] = m_lruNext[slot] = kInvalidSlot;
    m_inLru[slot] = 0;
}

void DensityArena::lruPushBack(uint32_t slot) {
    if (m_inLru[slot]) return;

    m_lruPrev[slot] = m_lruTail;
    m_lruNext[slot] = kInvalidSlot;
    if (m_lruTail != kInvalidSlot) m_lruNext[m_lruTail] = slot; else m_lruHead = slot;
    m_lruTail = slot;
    m_inLru[slot] = 1;
}

void DensityArena::encodeIndexInsert(uint32_t slot) {
    if (m_encodeSlotPos[slot] >= 0) return;
    m_encodeSlotPos[slot] = static_cast<int32_t>(m_encodeSlots.size());
    m_encodeSlots.push_back(slot);
}

void DensityArena::encodeIndexErase(uint32_t slot) {
    const int32_t pos = m_encodeSlotPos[slot];
    if (pos < 0) return;

    const uint32_t moved = m_encodeSlots.back();
    m_encodeSlots[static_cast<size_t>(pos)] = moved;
    m_encodeSlotPos[moved] = pos;
    m_encodeSlots.pop_back();
    m_encodeSlotPos[slot] = -1;
}

void DensityArena::applySlotCounters(const Slot& s, int sign) {
    auto bump = [sign](uint32_t& v) { if (sign > 0) ++v; else --v; };

    if (s.state == SlotState::Free) { bump(m_stats.freeSlots); return; }

    bump(m_stats.slotsInUse);
    if (s.pins > 0) bump(m_stats.pinnedSlots);
    if (s.dirty())  bump(m_stats.dirtySlots);
    if (s.edited)   bump(m_stats.editedSlots);
    if (s.voxelized) bump(m_stats.voxelizedSlots);
    if (s.state == SlotState::Encoding) bump(m_stats.encodingSlots);
    if (s.pins == 0 && s.holdsOnlyCopy()) bump(m_onlyCopyUnpinned);
}

DensityArena::SlotEdit::SlotEdit(DensityArena& arena, uint32_t slot)
    : a(arena), i(slot), seenTickBefore(arena.m_slots[slot].lastSeenTick) {
    a.applySlotCounters(a.m_slots[i], -1);
}

DensityArena::SlotEdit::~SlotEdit() {
    const Slot& s = a.m_slots[i];
    a.applySlotCounters(s, +1);

    const bool shouldBeIn = s.evictable();
    if (!shouldBeIn) {
        a.lruUnlink(i);
    } else if (!a.m_inLru[i]) {
        a.lruPushBack(i);
    } else if (s.lastSeenTick != seenTickBefore) {
        a.lruUnlink(i);
        a.lruPushBack(i);
    }

    if (a.owesEncode(s)) a.encodeIndexInsert(i);
    else                 a.encodeIndexErase(i);
}

void DensityArena::rebuildIndices() {
    const uint32_t n = static_cast<uint32_t>(m_slots.size());

    m_lruPrev.assign(n, kInvalidSlot);
    m_lruNext.assign(n, kInvalidSlot);
    m_inLru.assign(n, 0);
    m_lruHead = m_lruTail = kInvalidSlot;

    m_encodeSlots.clear();
    m_encodeSlotPos.assign(n, -1);

    m_freeSlots.clear();
    m_freeSlots.reserve(n);

    m_stats.slotsInUse = m_stats.freeSlots = 0;
    m_stats.pinnedSlots = m_stats.dirtySlots = m_stats.encodingSlots = 0;
    m_stats.editedSlots = m_stats.voxelizedSlots = 0;
    m_onlyCopyUnpinned = 0;

    for (uint32_t k = n; k-- > 0; ) {
        if (m_slots[k].state == SlotState::Free) m_freeSlots.push_back(k);
    }

    for (uint32_t k = 0; k < n; ++k) {
        const Slot& s = m_slots[k];
        applySlotCounters(s, +1);
        if (s.evictable()) lruPushBack(k);
        if (owesEncode(s)) encodeIndexInsert(k);
    }
}

bool DensityArena::validateIndices() const {
    DensityArena oracle;
    oracle.m_config = m_config;
    oracle.m_slots  = m_slots;
    oracle.m_stats  = DensityArenaStats{};
    oracle.rebuildIndices();

    bool ok = true;
    auto check = [&ok](const char* what, uint64_t got, uint64_t want) {
        if (got == want) return;
        LOG_ERROR("[DensityArena] index drift: {} is {} but should be {}.", what, got, want);
        ok = false;
    };

    check("slotsInUse",    m_stats.slotsInUse,    oracle.m_stats.slotsInUse);
    check("freeSlots",     m_stats.freeSlots,     oracle.m_stats.freeSlots);
    check("pinnedSlots",   m_stats.pinnedSlots,   oracle.m_stats.pinnedSlots);
    check("dirtySlots",    m_stats.dirtySlots,    oracle.m_stats.dirtySlots);
    check("editedSlots",   m_stats.editedSlots,   oracle.m_stats.editedSlots);
    check("voxelizedSlots", m_stats.voxelizedSlots, oracle.m_stats.voxelizedSlots);
    check("encodingSlots", m_stats.encodingSlots, oracle.m_stats.encodingSlots);
    check("onlyCopyUnpinned", m_onlyCopyUnpinned, oracle.m_onlyCopyUnpinned);
    check("freeList",      m_freeSlots.size(),    oracle.m_freeSlots.size());
    check("encodeIndex",   m_encodeSlots.size(),  oracle.m_encodeSlots.size());

    size_t walked = 0;
    uint32_t prev = kInvalidSlot;
    for (uint32_t i = m_lruHead; i != kInvalidSlot; i = m_lruNext[i]) {
        if (m_lruPrev[i] != prev) {
            LOG_ERROR("[DensityArena] LRU back link at slot {} disagrees with the forward one.", i);
            ok = false;
            break;
        }
        if (!m_slots[i].evictable()) {
            LOG_ERROR("[DensityArena] slot {} is in the LRU list and is not evictable.", i);
            ok = false;
        }
        prev = i;
        if (++walked > m_slots.size()) {
            LOG_ERROR("[DensityArena] the LRU list has a cycle.");
            return false;
        }
    }
    if (prev != m_lruTail) {
        LOG_ERROR("[DensityArena] the LRU tail is not the last node the head reaches.");
        ok = false;
    }

    size_t evictableSlots = 0;
    for (const Slot& s : m_slots) if (s.evictable()) ++evictableSlots;
    check("lruMembers", walked, evictableSlots);

    return ok;
}

void DensityArena::initialize(const DensityArenaConfig& config) {
    m_config = config;
    if (m_config.slotCount == 0) m_config.slotCount = 1;
    if (m_config.maxEncodesPerTick == 0) m_config.maxEncodesPerTick = 1;

    if (m_policy) {
        for (const auto& [macroIdx, slot] : m_residency) m_policy->onUnbound(macroIdx, slot);
    }
    m_slots.assign(m_config.slotCount, Slot{});
    m_residency.clear();
    m_recentlyEvicted.clear();
    m_residency.reserve(m_config.slotCount);
    m_stats = DensityArenaStats{};
    m_tick = kFirstTick;
    rebuildIndices();
}

void DensityArena::reset() {
    if (m_policy) {
        for (const auto& [macroIdx, slot] : m_residency) m_policy->onUnbound(macroIdx, slot);
    }
    m_slots.assign(m_config.slotCount, Slot{});
    m_residency.clear();
    m_recentlyEvicted.clear();
    m_tick = kFirstTick;
    rebuildIndices();
}

uint32_t DensityArena::slotOf(uint32_t macroIdx) const {
    const auto it = m_residency.find(macroIdx);
    return it == m_residency.end() ? kInvalidSlot : it->second;
}

uint32_t DensityArena::findFreeSlot() {
    if (m_freeSlots.empty()) return kInvalidSlot;
    const uint32_t slot = m_freeSlots.back();
    m_freeSlots.pop_back();
    return slot;
}

void DensityArena::takeFreeSlot(uint32_t slot) {
    for (size_t i = 0; i < m_freeSlots.size(); ++i) {
        if (m_freeSlots[i] != slot) continue;
        m_freeSlots[i] = m_freeSlots.back();
        m_freeSlots.pop_back();
        return;
    }
}

uint32_t DensityArena::findEvictionVictim(bool ignoreWorkingSetLock) {
    static constexpr uint32_t kTieBreakScanLimit = 32;

    uint32_t victim = kInvalidSlot;
    bool     victimDiscards = false;
    uint64_t coldest = 0;
    uint32_t locked  = 0;
    uint32_t steps   = 0;

    ++m_stats.evictionSearches;

    for (uint32_t i = m_lruHead; i != kInvalidSlot; i = m_lruNext[i]) {
        ++steps;
        const Slot& s = m_slots[i];

        if (!ignoreWorkingSetLock && isWorkingSetLocked(s)) { ++locked; continue; }

        const bool discards = s.dirty();

        if (victim == kInvalidSlot) {
            victim         = i;
            coldest        = s.lastSeenTick;
            victimDiscards = discards;
            if (!victimDiscards) break;
            continue;
        }

        if (s.lastSeenTick != coldest) break;
        if (!discards) { victim = i; victimDiscards = false; break; }
        if (steps >= kTieBreakScanLimit) break;
    }

    m_stats.evictionScanSteps += steps;

    m_stats.dirtyEvictionsRefused += m_onlyCopyUnpinned;

    if (victim == kInvalidSlot && locked > 0) ++m_stats.workingSetRefusals;

    if (victim != kInvalidSlot && victimDiscards) ++m_stats.uneditedDiscards;
    return victim;
}

AcquireStatus DensityArena::acquire(uint32_t macroIdx, uint32_t& outSlot,
                                    uint32_t& outEvictedMacro,
                                    bool* outEvictedWasDiscarded,
                                    bool ignoreWorkingSetLock,
                                    AcquireMode mode) {
    outEvictedMacro = UINT32_MAX;
    if (outEvictedWasDiscarded) *outEvictedWasDiscarded = false;

    const uint32_t existing = slotOf(macroIdx);
    if (existing != kInvalidSlot) {
        outSlot = existing;
        return AcquireStatus::AlreadyResident;
    }

    if (const auto seen = m_recentlyEvicted.find(macroIdx); seen != m_recentlyEvicted.end()) {
        if (m_tick - seen->second <= kRefaultWindowTicks) ++m_stats.refaults;
        m_recentlyEvicted.erase(seen);
    }

    uint32_t slot;
    if (m_policy) {
        slot = m_policy->chooseSlot(macroIdx, ignoreWorkingSetLock, mode);

        if (slot < m_slots.size()) takeFreeSlot(slot);
    } else {
        slot = findFreeSlot();

        if (slot == kInvalidSlot && mode != AcquireMode::Opportunistic) {
            slot = findEvictionVictim(ignoreWorkingSetLock);
        }
    }

    if (slot == kInvalidSlot) {
        ++m_stats.acquireFailures;
        return AcquireStatus::Full;
    }

    if (m_slots[slot].state != SlotState::Free) {
        outEvictedMacro = m_slots[slot].macroIdx;

        if (outEvictedWasDiscarded) *outEvictedWasDiscarded = m_slots[slot].dirty();

        m_residency.erase(outEvictedMacro);
        ++m_stats.evictions;
        m_recentlyEvicted[outEvictedMacro] = m_tick;
        if (m_policy) m_policy->onUnbound(outEvictedMacro, slot);
    }

    {
        SlotEdit edit(*this, slot);

        lruUnlink(slot);

        Slot& s = m_slots[slot];
        s = Slot{};
        s.macroIdx = macroIdx;
        s.state = SlotState::Resident;
        s.lastWriteTick = m_tick;

        s.lastSeenTick = m_tick;
    }

    m_residency[macroIdx] = slot;
    ++m_stats.acquires;
    if (m_policy) m_policy->onBound(macroIdx, slot);

    outSlot = slot;
    return AcquireStatus::Acquired;
}

bool DensityArena::hasEvictableSlot() const {
    return !m_freeSlots.empty() || m_lruHead != kInvalidSlot;
}

bool DensityArena::hasEvictableResident() const {
    return m_lruHead != kInvalidSlot;
}

bool DensityArena::releaseSlotFor(uint32_t macroIdx, bool* outWasDirty) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    if (outWasDirty) *outWasDirty = m_slots[slot].dirty();

    m_residency.erase(macroIdx);
    ++m_stats.evictions;
    m_recentlyEvicted[macroIdx] = m_tick;

    {
        SlotEdit edit(*this, slot);
        lruUnlink(slot);
        m_slots[slot] = Slot{};
    }

    m_freeSlots.push_back(slot);
    return true;
}

bool DensityArena::pin(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    SlotEdit edit(*this, slot);
    ++m_slots[slot].pins;

    m_slots[slot].lastSeenTick = m_tick;
    return true;
}

bool DensityArena::unpin(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    if (m_slots[slot].pins == 0) {
        LOG_WARN("[DensityArena] unpin of chunk {} which holds no pin.", macroIdx);
        return false;
    }

    SlotEdit edit(*this, slot);
    Slot& s = m_slots[slot];
    --s.pins;

    if (s.pins == 0) s.lastWriteTick = m_tick;
    return true;
}

uint32_t DensityArena::pinCount(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot == kInvalidSlot ? 0 : m_slots[slot].pins;
}

void DensityArena::markWritten(uint32_t macroIdx, WriteSource source) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return;

    SlotEdit edit(*this, slot);
    Slot& s = m_slots[slot];
    ++s.generation;
    s.lastWriteTick = m_tick;
    s.lastSeenTick  = m_tick;

    if (source == WriteSource::UserEdit)  s.edited = true;
    if (source == WriteSource::Voxelized) s.voxelized = true;
}

bool DensityArena::isDirty(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot != kInvalidSlot && m_slots[slot].dirty();
}

bool DensityArena::isEdited(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot != kInvalidSlot && m_slots[slot].edited;
}

bool DensityArena::isVoxelized(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot != kInvalidSlot && m_slots[slot].voxelized;
}

bool DensityArena::isIrreproducible(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot != kInvalidSlot && m_slots[slot].irreproducible();
}

void DensityArena::collectEncodeCandidates(bool underPressure,
                                           std::vector<uint32_t>& outMacroIdx) const {
    outMacroIdx.clear();

    for (const bool wantEdited : { true, false }) {
        for (const uint32_t slot : m_encodeSlots) {
            if (outMacroIdx.size() >= m_config.maxEncodesPerTick) return;

            const Slot& s = m_slots[slot];
            if (s.edited != wantEdited) continue;

            if (s.pins > 0) continue;

            const bool debounceExpired =
                (m_tick - s.lastWriteTick) >= m_config.encodeDebounceTicks;
            if (!debounceExpired && !underPressure) continue;

            outMacroIdx.push_back(s.macroIdx);
        }
    }
}

void DensityArena::collectSectorEncodeCandidates(
        bool underPressure,
        const std::function<uint32_t(uint32_t)>& sectorKeyOf,
        uint32_t& outSectorKey,
        WriteSource& outClass,
        std::vector<uint32_t>& outMacroIdx) const {
    outSectorKey = kInvalidSector;
    outClass     = WriteSource::Voxelized;
    outMacroIdx.clear();

    if (!sectorKeyOf) return;

    const auto eligible = [&](const Slot& s) {
        if (s.pins > 0) return false;
        if (underPressure) return true;
        return (m_tick - s.lastWriteTick) >= m_config.encodeDebounceTicks;
    };

    for (const bool wantEdited : { true, false }) {
        for (const uint32_t slot : m_encodeSlots) {
            const Slot& s = m_slots[slot];
            if (s.edited != wantEdited) continue;
            if (!eligible(s)) continue;

            const uint32_t key = sectorKeyOf(s.macroIdx);
            if (key == kInvalidSector) continue;

            outSectorKey = key;
            outClass = wantEdited ? WriteSource::UserEdit : WriteSource::Voxelized;
            break;
        }
        if (outSectorKey != kInvalidSector) break;
    }

    if (outSectorKey == kInvalidSector) return;

    const bool wantEdited = (outClass == WriteSource::UserEdit);
    for (const uint32_t slot : m_encodeSlots) {
        if (outMacroIdx.size() >= kPagesPerSector) break;

        const Slot& s = m_slots[slot];
        if (s.edited != wantEdited) continue;
        if (!eligible(s)) continue;
        if (sectorKeyOf(s.macroIdx) != outSectorKey) continue;

        outMacroIdx.push_back(s.macroIdx);
    }

    std::sort(outMacroIdx.begin(), outMacroIdx.end());
}

bool DensityArena::beginEncode(uint32_t macroIdx, uint64_t& outGeneration) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    if (m_slots[slot].state != SlotState::Resident) return false;

    SlotEdit edit(*this, slot);
    Slot& s = m_slots[slot];
    s.state = SlotState::Encoding;
    outGeneration = s.generation;
    ++m_stats.encodesStarted;
    return true;
}

void DensityArena::endEncode(uint32_t macroIdx, uint64_t generation, bool ok) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) {
        LOG_WARN("[DensityArena] endEncode for chunk {} which is no longer resident.", macroIdx);
        return;
    }

    SlotEdit edit(*this, slot);
    Slot& s = m_slots[slot];
    s.state = SlotState::Resident;

    if (!ok) {
        ++m_stats.encodesFailed;
        return;
    }

    s.encodedGeneration = generation;
    ++m_stats.encodesFinished;
}

void DensityArena::noteVisible(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) { ++m_stats.visibleMisses; return; }

    SlotEdit edit(*this, slot);
    m_slots[slot].lastSeenTick    = m_tick;
    m_slots[slot].lastVisibleTick = m_tick;
    ++m_stats.visibleHits;
}

uint32_t DensityArena::lockedSlots() const {
    uint32_t locked = 0;
    for (const Slot& s : m_slots) {
        if (s.state != SlotState::Free && isWorkingSetLocked(s)) ++locked;
    }
    return locked;
}

uint64_t DensityArena::lastSeenTick(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot == kInvalidSlot ? 0 : m_slots[slot].lastSeenTick;
}

void DensityArena::tick() {
    ++m_tick;

    for (auto it = m_recentlyEvicted.begin(); it != m_recentlyEvicted.end(); ) {
        if (m_tick - it->second > kRefaultWindowTicks) it = m_recentlyEvicted.erase(it);
        else ++it;
    }
}

void DensityArena::collectResident(std::vector<uint32_t>& outMacroIdx) const {
    outMacroIdx.clear();
    outMacroIdx.reserve(m_residency.size());
    for (const Slot& s : m_slots) {
        if (s.state != SlotState::Free) outMacroIdx.push_back(s.macroIdx);
    }
    std::sort(outMacroIdx.begin(), outMacroIdx.end());
}

void DensityArena::collectSlots(std::vector<SlotView>& out) const {
    out.assign(m_slots.size(), SlotView{});
    for (size_t i = 0; i < m_slots.size(); ++i) {
        const Slot& s = m_slots[i];
        SlotView& v = out[i];
        v.state  = s.state;
        if (s.state == SlotState::Free) continue;

        v.macroIdx         = s.macroIdx;
        v.pins             = s.pins;
        v.dirty            = s.dirty();
        v.edited           = s.edited;
        v.voxelized        = s.voxelized;
        v.workingSetLocked = isWorkingSetLocked(s);
        v.lastSeenTick     = s.lastSeenTick;
    }
}

}
