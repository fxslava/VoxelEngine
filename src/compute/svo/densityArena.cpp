#include "compute/svo/densityArena.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::svo {
const char* toString(SlotState state) {
    switch (state) {
        case SlotState::Free:     return "Free";
        case SlotState::Resident: return "Resident";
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

void DensityArena::applySlotCounters(const Slot& s, int sign) {
    auto bump = [sign](uint32_t& v) { if (sign > 0) ++v; else --v; };

    if (s.state == SlotState::Free) { bump(m_stats.freeSlots); return; }

    bump(m_stats.slotsInUse);
    if (s.pins > 0) bump(m_stats.pinnedSlots);
}

DensityArena::SlotEdit::SlotEdit(DensityArena& arena, uint32_t slot)
    : a(arena), i(slot), seenTickBefore(arena.m_slots[slot].lastSeenTick) {
    a.applySlotCounters(a.m_slots[i], -1);
}

DensityArena::SlotEdit::~SlotEdit() {
    a.applySlotCounters(a.m_slots[i], +1);
}

void DensityArena::rebuildIndices() {
    const uint32_t n = static_cast<uint32_t>(m_slots.size());

    m_stats.slotsInUse = m_stats.freeSlots = 0;
    m_stats.pinnedSlots = 0;

    for (uint32_t k = 0; k < n; ++k) applySlotCounters(m_slots[k], +1);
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

    size_t bound = 0;
    for (const auto& [macroIdx, slot] : m_residency) {
        if (slot >= m_slots.size() || m_slots[slot].macroIdx != macroIdx) {
            LOG_ERROR("[DensityArena] chunk {} maps to slot {}, which does not hold it.",
                      macroIdx, slot);
            ok = false;
            continue;
        }
        if (m_slots[slot].state != SlotState::Resident) {
            LOG_ERROR("[DensityArena] chunk {} maps to slot {}, which is free.", macroIdx, slot);
            ok = false;
        }
        ++bound;
    }
    check("boundSlots", bound, m_stats.slotsInUse);

    return ok;
}

void DensityArena::initialize(const DensityArenaConfig& config) {
    m_config = config;
    if (m_config.slotCount == 0) m_config.slotCount = 1;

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

uint32_t DensityArena::macroAt(uint32_t slot) const {
    if (slot >= m_slots.size() || m_slots[slot].state != SlotState::Resident) return UINT32_MAX;
    return m_slots[slot].macroIdx;
}

AcquireStatus DensityArena::acquire(uint32_t macroIdx, uint32_t& outSlot,
                                    uint32_t& outEvictedMacro) {
    outEvictedMacro = UINT32_MAX;

    const uint32_t existing = slotOf(macroIdx);
    if (existing != kInvalidSlot) {
        outSlot = existing;
        return AcquireStatus::AlreadyResident;
    }

    if (const auto seen = m_recentlyEvicted.find(macroIdx); seen != m_recentlyEvicted.end()) {
        if (m_tick - seen->second <= kRefaultWindowTicks) ++m_stats.refaults;
        m_recentlyEvicted.erase(seen);
    }

    const uint32_t slot = m_policy ? m_policy->chooseSlot(macroIdx) : kInvalidSlot;

    if (slot != kInvalidSlot && slot >= m_slots.size()) {
        const size_t had = m_slots.size();
        m_slots.resize(static_cast<size_t>(slot) + 1u);
        m_stats.freeSlots += static_cast<uint32_t>(m_slots.size() - had);
    }

    if (slot == kInvalidSlot) {
        ++m_stats.acquireFailures;
        return AcquireStatus::Full;
    }

    if (m_slots[slot].state != SlotState::Free) {
        outEvictedMacro = m_slots[slot].macroIdx;

        m_residency.erase(outEvictedMacro);
        ++m_stats.evictions;
        m_recentlyEvicted[outEvictedMacro] = m_tick;
        if (m_policy) m_policy->onUnbound(outEvictedMacro, slot);
    }

    {
        SlotEdit edit(*this, slot);

        Slot& s = m_slots[slot];
        s = Slot{};
        s.macroIdx = macroIdx;
        s.state = SlotState::Resident;
    }

    m_residency[macroIdx] = slot;
    ++m_stats.acquires;
    if (m_policy) m_policy->onBound(macroIdx, slot);

    outSlot = slot;
    return AcquireStatus::Acquired;
}

bool DensityArena::hasEvictableResident() const {
    for (const Slot& s : m_slots) {
        if (s.evictable()) return true;
    }
    return false;
}

bool DensityArena::releaseSlotFor(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    m_residency.erase(macroIdx);
    ++m_stats.evictions;
    m_recentlyEvicted[macroIdx] = m_tick;

    {
        SlotEdit edit(*this, slot);
        m_slots[slot] = Slot{};
    }

    return true;
}

bool DensityArena::pin(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    SlotEdit edit(*this, slot);
    ++m_slots[slot].pins;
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
    --m_slots[slot].pins;
    return true;
}

uint32_t DensityArena::pinCount(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot == kInvalidSlot ? 0 : m_slots[slot].pins;
}

void DensityArena::noteVisible(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) { ++m_stats.visibleMisses; return; }

    SlotEdit edit(*this, slot);
    m_slots[slot].lastSeenTick    = m_tick;
    m_slots[slot].lastVisibleTick = m_tick;
    ++m_stats.visibleHits;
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

        v.macroIdx     = s.macroIdx;
        v.pins         = s.pins;
        v.lastSeenTick = s.lastSeenTick;
    }
}

}
