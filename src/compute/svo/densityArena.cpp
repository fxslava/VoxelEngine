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

void DensityArena::initialize(const DensityArenaConfig& config) {
    m_config = config;
    if (m_config.slotCount == 0) m_config.slotCount = 1;
    if (m_config.maxEncodesPerTick == 0) m_config.maxEncodesPerTick = 1;

    m_slots.assign(m_config.slotCount, Slot{});
    m_residency.clear();
    m_residency.reserve(m_config.slotCount);
    m_stats = DensityArenaStats{};
    m_tick = 0;
    m_evictCursor = 0;
    refreshCounters();
}

void DensityArena::reset() {
    m_slots.assign(m_config.slotCount, Slot{});
    m_residency.clear();
    m_tick = 0;
    m_evictCursor = 0;
    refreshCounters();
}

uint32_t DensityArena::slotOf(uint32_t macroIdx) const {
    const auto it = m_residency.find(macroIdx);
    return it == m_residency.end() ? kInvalidSlot : it->second;
}

uint32_t DensityArena::findFreeSlot() const {
    for (uint32_t i = 0; i < m_slots.size(); ++i) {
        if (m_slots[i].state == SlotState::Free) return i;
    }
    return kInvalidSlot;
}

uint32_t DensityArena::findEvictionVictim() {
    const uint32_t n = static_cast<uint32_t>(m_slots.size());
    uint32_t refused = 0;

    // One full sweep from the cursor, so victims are spread across the arena
    // instead of always coming from the low slots.
    //
    // TWO PASSES, and the order is the whole policy. A dirty procedural slot IS
    // takeable -- its density is rebuildable -- but taking it costs a CSG
    // re-evaluation the next time somebody wants that chunk, while taking a
    // clean slot costs a decode of a bitstream that already exists. So clean
    // slots go first and procedural density is discarded only when there is
    // nothing cheaper. A single pass would have the round-robin cursor throw
    // away rebuildable chunks while clean ones sat next to them.
    const auto sweep = [&](bool allowDiscard) -> uint32_t {
        for (uint32_t step = 0; step < n; ++step) {
            const uint32_t i = (m_evictCursor + step) % n;
            const Slot& s = m_slots[i];

            if (s.state != SlotState::Resident) continue;   // Free has nothing, Encoding is a source
            if (s.pins > 0) continue;

            // THE ONE RULE. A slot holding the only copy of user data is not a
            // worse victim, it is not a victim at all -- the bitstream that
            // would otherwise hold it does not exist yet.
            if (s.holdsOnlyCopy()) { if (!allowDiscard) ++refused; continue; }

            // Cheap first: a clean slot is already backed by a bitstream. A
            // dirty procedural one has to be evaluated again.
            if (!allowDiscard && s.dirty()) continue;

            m_evictCursor = (i + 1) % n;
            if (s.dirty()) ++m_stats.uneditedDiscards;
            return i;
        }
        return kInvalidSlot;
    };

    uint32_t victim = sweep(/*allowDiscard*/ false);
    if (victim == kInvalidSlot) victim = sweep(/*allowDiscard*/ true);

    m_stats.dirtyEvictionsRefused += refused;
    return victim;
}

AcquireStatus DensityArena::acquire(uint32_t macroIdx, uint32_t& outSlot,
                                    uint32_t& outEvictedMacro,
                                    bool* outEvictedWasDiscarded) {
    outEvictedMacro = UINT32_MAX;
    if (outEvictedWasDiscarded) *outEvictedWasDiscarded = false;

    const uint32_t existing = slotOf(macroIdx);
    if (existing != kInvalidSlot) {
        outSlot = existing;
        return AcquireStatus::AlreadyResident;
    }

    uint32_t slot = findFreeSlot();
    if (slot == kInvalidSlot) {
        slot = findEvictionVictim();
        if (slot == kInvalidSlot) {
            // Everything resident is pinned, encoding, or dirty. Forcing one out
            // would either race a transfer or destroy user data, so the honest
            // answer is to refuse and let the caller drain encodes first.
            ++m_stats.acquireFailures;
            refreshCounters();
            return AcquireStatus::Full;
        }

        outEvictedMacro = m_slots[slot].macroIdx;

        // Dirty here means "unencoded", and the victim search has already
        // guaranteed it is not edited -- so this density is being thrown away
        // rather than left behind in a bitstream. The caller has to know which:
        // one of the two leaves something to decode later and the other leaves a
        // chunk that has to be evaluated from the scene again.
        if (outEvictedWasDiscarded) *outEvictedWasDiscarded = m_slots[slot].dirty();

        m_residency.erase(outEvictedMacro);
        ++m_stats.evictions;
    }

    Slot& s = m_slots[slot];
    s = Slot{};                    // a recycled slot must not inherit generations
    s.macroIdx = macroIdx;
    s.state = SlotState::Resident;
    s.lastWriteTick = m_tick;

    m_residency[macroIdx] = slot;
    ++m_stats.acquires;
    refreshCounters();

    outSlot = slot;
    return AcquireStatus::Acquired;
}

bool DensityArena::hasEvictableSlot() const {
    for (const Slot& s : m_slots) {
        if (s.state == SlotState::Free) return true;
        if (s.evictable()) return true;
    }
    return false;
}

bool DensityArena::pin(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;
    ++m_slots[slot].pins;
    refreshCounters();
    return true;
}

bool DensityArena::unpin(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    Slot& s = m_slots[slot];
    if (s.pins == 0) {
        LOG_WARN("[DensityArena] unpin of chunk {} which holds no pin.", macroIdx);
        return false;
    }
    --s.pins;

    // Releasing the last pin starts the debounce rather than encoding now: the
    // gizmo may come straight back, and design.md 3.4b wants one encode per
    // gesture, not one per release.
    if (s.pins == 0) s.lastWriteTick = m_tick;

    refreshCounters();
    return true;
}

uint32_t DensityArena::pinCount(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot == kInvalidSlot ? 0 : m_slots[slot].pins;
}

void DensityArena::markWritten(uint32_t macroIdx, WriteSource source) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return;

    Slot& s = m_slots[slot];
    ++s.generation;              // now != encodedGeneration, so dirty
    s.lastWriteTick = m_tick;    // and the debounce restarts

    // Sticky, and only ever in one direction. A procedural write over a chunk
    // that already holds a sculpt stroke does not make the chunk rebuildable --
    // the stroke is still in there, mixed into the same voxels, and there is
    // nothing left that could tell them apart.
    if (source == WriteSource::UserEdit) s.edited = true;

    refreshCounters();
}

bool DensityArena::isDirty(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot != kInvalidSlot && m_slots[slot].dirty();
}

bool DensityArena::isEdited(uint32_t macroIdx) const {
    const uint32_t slot = slotOf(macroIdx);
    return slot != kInvalidSlot && m_slots[slot].edited;
}

void DensityArena::collectEncodeCandidates(bool underPressure,
                                           std::vector<uint32_t>& outMacroIdx) const {
    outMacroIdx.clear();

    for (const Slot& s : m_slots) {
        if (outMacroIdx.size() >= m_config.maxEncodesPerTick) break;

        if (s.state != SlotState::Resident) continue;  // already Encoding, or Free
        if (!s.dirty()) continue;

        // Procedural density is never encoded. It would cost the most expensive
        // stage in the pipeline to produce bytes that reconstruct something the
        // scene file already describes -- and then those bytes would be saved.
        if (!s.edited) continue;

        // A pin outranks pressure. A pinned chunk is one the user is holding a
        // gizmo over: encoding it mid-drag pays the most expensive stage in the
        // chain for a result that is stale before it lands.
        if (s.pins > 0) continue;

        const bool debounceExpired = (m_tick - s.lastWriteTick) >= m_config.encodeDebounceTicks;
        if (!debounceExpired && !underPressure) continue;

        outMacroIdx.push_back(s.macroIdx);
    }
}

bool DensityArena::beginEncode(uint32_t macroIdx, uint64_t& outGeneration) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    Slot& s = m_slots[slot];
    if (s.state != SlotState::Resident) return false;   // already encoding

    s.state = SlotState::Encoding;
    outGeneration = s.generation;
    ++m_stats.encodesStarted;
    refreshCounters();
    return true;
}

void DensityArena::endEncode(uint32_t macroIdx, uint64_t generation, bool ok) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) {
        // The chunk left the arena while its encode ran. That should be
        // impossible -- Encoding is not an evictable state -- so say so rather
        // than absorbing it.
        LOG_WARN("[DensityArena] endEncode for chunk {} which is no longer resident.", macroIdx);
        return;
    }

    Slot& s = m_slots[slot];
    s.state = SlotState::Resident;

    if (!ok) {
        // Nothing is cleaned. The chunk stays dirty and therefore stays
        // ineligible for eviction, which is the safe direction: a failed encode
        // costs a retry, and pretending it worked costs the data.
        ++m_stats.encodesFailed;
        refreshCounters();
        return;
    }

    // Clean AS OF the generation the encode actually read. If an edit landed
    // while it ran, s.generation has moved past this and the chunk stays dirty --
    // which is exactly the case a boolean flag would clear and lose.
    s.encodedGeneration = generation;
    ++m_stats.encodesFinished;
    refreshCounters();
}

void DensityArena::tick() {
    ++m_tick;
}

void DensityArena::collectResident(std::vector<uint32_t>& outMacroIdx) const {
    outMacroIdx.clear();
    outMacroIdx.reserve(m_residency.size());
    for (const Slot& s : m_slots) {
        if (s.state != SlotState::Free) outMacroIdx.push_back(s.macroIdx);
    }
    std::sort(outMacroIdx.begin(), outMacroIdx.end());
}

void DensityArena::refreshCounters() {
    m_stats.slotsInUse = m_stats.freeSlots = 0;
    m_stats.pinnedSlots = m_stats.dirtySlots = m_stats.encodingSlots = 0;
    m_stats.editedSlots = 0;

    for (const Slot& s : m_slots) {
        if (s.state == SlotState::Free) { ++m_stats.freeSlots; continue; }
        ++m_stats.slotsInUse;
        if (s.pins > 0) ++m_stats.pinnedSlots;
        if (s.dirty())  ++m_stats.dirtySlots;
        if (s.edited)   ++m_stats.editedSlots;
        if (s.state == SlotState::Encoding) ++m_stats.encodingSlots;
    }
}

} // namespace compute::svo
