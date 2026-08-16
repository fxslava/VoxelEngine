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
    m_tick = kFirstTick;
    m_evictCursor = 0;
    refreshCounters();
}

void DensityArena::reset() {
    m_slots.assign(m_config.slotCount, Slot{});
    m_residency.clear();
    m_tick = kFirstTick;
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

// ===========================================================================
// THE COLDEST SLOT THAT MAY LAWFULLY BE TAKEN
//
// This used to be a round-robin cursor, and its own comment gave the reason:
// the arena's occupants were "a job's working set, which turns over completely
// between jobs, so recency carries almost no signal". That was an honest reading
// of what the arena was for at the time. It is false now. Once the arena is the
// world's density residency -- the streamer asks it for chunks, the edit path
// asks it for chunks, the bake asks it for chunks -- its occupants are what the
// user is looking at, and recency is very nearly the whole signal.
//
// So the ranking is by lastSeenTick, fed from the screen-space PageID readback
// (see noteVisible() and PageIdFeedbackPass). A chunk that put a pixel on the
// screen this frame is by construction unoccluded, inside the frustum and near
// enough to matter -- three questions the CPU cannot answer separately and does
// not need to.
//
// ⚠️ THIS IS THE ONLY THING THAT EVICTS ANYTHING, AND IT RUNS ONLY WHEN FULL.
// Nothing anywhere calls for an eviction because a chunk went off screen or got
// far away. A chunk nobody has looked at for ten minutes stays resident for as
// long as no other chunk needs its slot, because throwing it out early costs a
// decode or a re-evaluation to undo and buys a free slot nobody asked for.
// Visibility is a RANKING over candidates, never a trigger.
//
// ── AND THE SHIFT-13 COST ORDER SURVIVES, AS A TIE-BREAK ────────────────────
//
// A clean slot is backed by a bitstream and costs a decode to get back; a dirty
// procedural one costs a full CSG re-evaluation. That is still true and still
// worth acting on -- but it is a statement about what re-acquiring COSTS, and
// lastSeenTick is a statement about how LIKELY re-acquiring is. Likelihood
// dominates: there is no decode cheap enough to justify evicting the chunk under
// the crosshair ahead of one behind the camera. So heat decides, and the cost
// order breaks ties -- which it does often, because every chunk that has never
// been seen carries the tick it was acquired on and a great many of those are
// equal.
//
// ── ...AND THE ROUND ROBIN SURVIVES UNDERNEATH BOTH OF THEM ────────────────
//
// ⚠️ The cursor is not vestigial and deleting it is a real regression, which is
// how this was found: with it gone, an arena in which every slot has the same
// heat picks the lowest-numbered candidate EVERY TIME, recycles that one slot
// forever and never touches the rest. That is not "LRU degrading to arbitrary",
// it is strictly worse than the round robin it replaced, and it is the state the
// arena is in whenever the visibility readback is not arriving -- a headless
// test, a frame before the first readback lands, a build with the pass disabled.
// `RegeneratedEditTest.ADiscardedChunkIsRebuiltByteForByte` failed on exactly
// that: the chunk it evicts to test the rebuild was never chosen.
//
// So the scan starts at the cursor and only a STRICT improvement displaces the
// incumbent, which makes rotation the last tiebreak and costs one uint32.
// ===========================================================================
uint32_t DensityArena::findEvictionVictim(bool ignoreWorkingSetLock) {
    const uint32_t n = static_cast<uint32_t>(m_slots.size());

    uint32_t victim = kInvalidSlot;
    uint64_t coldest = 0;
    bool     victimDiscards = false;
    uint32_t refused = 0;
    uint32_t locked  = 0;

    ++m_stats.evictionSearches;
    m_stats.evictionScanSteps += n;   // the loop below is unconditional over every slot

    for (uint32_t step = 0; step < n; ++step) {
        const uint32_t i = (m_evictCursor + step) % n;
        const Slot& s = m_slots[i];

        if (s.state != SlotState::Resident) continue;   // Free has nothing, Encoding is a source
        if (s.pins > 0) continue;

        // ==============================================================
        // THE WORKING SET LOCK. Heat RANKS candidates; this removes them.
        //
        // The two are not the same policy and the difference only shows
        // when the camera can see more chunks than the arena holds. Then
        // every resident chunk is on screen, ranking picks the coldest of
        // them, and the very next frame asks for it back -- a bake-evict
        // loop that pins the encoder and the mesher at 100% and makes no
        // progress. Refusing instead degrades: the world draws with the
        // coarse LODs and cached geometry it already has.
        //
        // See workingSetLockTicks for why the edit path is allowed past.
        // ==============================================================
        if (!ignoreWorkingSetLock && isWorkingSetLocked(s)) { ++locked; continue; }

        // THE ONE RULE. A slot holding the only copy of user data is not a worse
        // victim, it is not a victim at all -- the bitstream that would
        // otherwise hold it does not exist yet.
        if (s.holdsOnlyCopy()) { ++refused; continue; }

        // Discarding means throwing unencoded procedural density away, which is
        // lawful (a regenerator can rebuild it) but dearer to undo than a decode.
        const bool discards = s.dirty();

        if (victim == kInvalidSlot ||
            s.lastSeenTick < coldest ||
            (s.lastSeenTick == coldest && victimDiscards && !discards)) {
            victim         = i;
            coldest        = s.lastSeenTick;
            victimDiscards = discards;
        }
    }

    m_stats.dirtyEvictionsRefused += refused;

    // Counted only when the lock is what stood between the caller and a slot.
    // Locked candidates that were passed over while some OTHER slot was taken
    // are the system working, not a refusal.
    if (victim == kInvalidSlot && locked > 0) ++m_stats.workingSetRefusals;

    if (victim != kInvalidSlot) {
        m_evictCursor = (victim + 1) % n;
        if (victimDiscards) ++m_stats.uneditedDiscards;
    }
    return victim;
}

AcquireStatus DensityArena::acquire(uint32_t macroIdx, uint32_t& outSlot,
                                    uint32_t& outEvictedMacro,
                                    bool* outEvictedWasDiscarded,
                                    bool ignoreWorkingSetLock) {
    outEvictedMacro = UINT32_MAX;
    if (outEvictedWasDiscarded) *outEvictedWasDiscarded = false;

    const uint32_t existing = slotOf(macroIdx);
    if (existing != kInvalidSlot) {
        outSlot = existing;
        return AcquireStatus::AlreadyResident;
    }

    uint32_t slot = findFreeSlot();
    if (slot == kInvalidSlot) {
        slot = findEvictionVictim(ignoreWorkingSetLock);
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

    // Freshly acquired is the HOTTEST a chunk can be -- something asked for it
    // this very tick. Leaving it at 0 would make every chunk paged in for a bake
    // the coldest thing in the arena and hand its slot straight to the next
    // acquire, which is a thrash rather than a policy.
    s.lastSeenTick = m_tick;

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

    // A pin is the strongest possible statement that a chunk is in use, so it
    // refreshes the heat as well as forbidding eviction outright. Without this a
    // chunk that a bake pins and releases every frame -- never drawn, because
    // its geometry is what the bake is producing -- would look ice cold to the
    // victim search the instant the pin came off.
    m_slots[slot].lastSeenTick = m_tick;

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
    s.lastSeenTick  = m_tick;    // ...and a chunk being written is being used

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

void DensityArena::noteVisible(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) { ++m_stats.visibleMisses; return; }

    m_slots[slot].lastSeenTick    = m_tick;   // heat, for the ranking
    m_slots[slot].lastVisibleTick = m_tick;   // and the lock, which only this sets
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
