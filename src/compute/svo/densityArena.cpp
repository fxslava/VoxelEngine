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

// ===========================================================================
// THE INDICES
//
// Everything between here and findEvictionVictim() exists so that the four
// questions the arena asks of itself cost a constant number of pointer hops
// instead of a pass over every slot. See the block comment in the header for
// what they used to cost and why the parallel arrays are not inside Slot.
// ===========================================================================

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

    // Swap-erase: order is meaningless here, the caller filters and caps.
    const uint32_t moved = m_encodeSlots.back();
    m_encodeSlots[static_cast<size_t>(pos)] = moved;
    m_encodeSlotPos[moved] = pos;
    m_encodeSlots.pop_back();
    m_encodeSlotPos[slot] = -1;
}

void DensityArena::applySlotCounters(const Slot& s, int sign) {
    // Written as add-or-subtract rather than `+= sign` so the counters stay
    // unsigned; an adjustment that is missed then wraps loudly through
    // validateIndices() instead of quietly holding a negative value.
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

    // ── LRU membership, and the one case that is not membership ─────────────
    //
    // A slot whose heat was refreshed goes to the tail even if it was already
    // in the list; that is the move-to-back that keeps the list sorted for the
    // visibility readback. A slot that merely became eligible again also goes
    // to the tail -- see the header on why that is deliberate rather than an
    // approximation nobody noticed.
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

    // Reverse, so that popping the stack hands out 0, 1, 2, ... in order.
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

    // The list's own shape: every member reachable from the head, the same set
    // the oracle would have built, and the back links agreeing with the
    // forward ones. A half-unlinked node passes a count check and not this.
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
    // The policy hears about every unbind, including a wholesale one. A policy
    // that kept its ledger across a reset would believe the arena still held
    // chunks whose slots have just been handed back.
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
// ── ...AND THE ROTATION SURVIVES UNDERNEATH BOTH OF THEM ───────────────────
//
// ⚠️ An arena in which every slot has the same heat must not pick the
// lowest-numbered candidate EVERY TIME, recycling one slot forever while the
// rest sit untouched. That is not "LRU degrading to arbitrary", it is strictly
// worse than the round robin the heatmap replaced, and it is the state the
// arena is in whenever the visibility readback is not arriving -- a headless
// test, a frame before the first readback lands, a build with the pass
// disabled. `RegeneratedEditTest.ADiscardedChunkIsRebuiltByteForByte` failed on
// exactly that: the chunk it evicts to test the rebuild was never chosen.
//
// The round-robin cursor that used to answer it is gone, because the list
// answers it better: the victim comes off the HEAD and its slot re-enters at
// the TAIL, so it cannot be chosen again until every other candidate has had a
// turn. That is a guarantee rather than a heuristic.
//
// ══ AND IT IS NOW A WALK OF A FEW NODES, NOT A PASS OVER 8,192 SLOTS ═══════
//
// Shift 17 measured `victim search 8192 slots avg over 58,474 searches` -- the
// loop below used to be unconditional over every slot because the minimum it
// computed was over a set nothing indexed. m_lruHead..m_lruTail IS that set
// now: membership is exactly Slot::evictable(), so pinned slots, encoding
// slots and slots holding the only copy of user data are not visited at all.
//
// Two things the list cannot express by itself, and how each is handled:
//
//   * THE WORKING SET LOCK removes candidates the list still holds, so the
//     walk skips them. They cluster at the hot end (noteVisible() refreshes
//     lastSeenTick and moves the slot to the tail), so a walk from the cold
//     end passes almost none of them -- and when EVERY member is locked the
//     walk is a full pass, which is exactly the "arena smaller than the view"
//     case where the answer has to be a refusal and cannot be a guess.
//
//   * THE COST TIE-BREAK -- a clean slot is backed by a bitstream and costs a
//     decode, a dirty procedural one costs a full CSG re-evaluation -- is a
//     preference among slots of EQUAL heat, which the list does not order.
//     Resolved by looking a bounded distance further along the equal-heat run
//     for a clean slot, and giving up rather than scanning past it. A tie-break
//     that could cost a full pass is not a tie-break.
// ===========================================================================
uint32_t DensityArena::findEvictionVictim(bool ignoreWorkingSetLock) {
    /// How far past the first eligible candidate the cost tie-break will look
    /// for a cheaper one of the same heat. 32 covers the case it exists for --
    /// a handful of discardable slots sitting among clean ones at the cold end
    /// -- without letting a preference reintroduce the linear scan.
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

        // Discarding means throwing unencoded procedural density away, which is
        // lawful (a regenerator can rebuild it) but dearer to undo than a decode.
        const bool discards = s.dirty();

        if (victim == kInvalidSlot) {
            victim         = i;
            coldest        = s.lastSeenTick;
            victimDiscards = discards;
            if (!victimDiscards) break;      // already the cheapest thing there is
            continue;                        // ...otherwise look a little further
        }

        // Past here we are only tie-breaking, and only within the equal-heat run
        // that starts at the incumbent.
        if (s.lastSeenTick != coldest) break;
        if (!discards) { victim = i; victimDiscards = false; break; }
        if (steps >= kTieBreakScanLimit) break;
    }

    m_stats.evictionScanSteps += steps;

    // THE ONE RULE, charged per search. A slot holding the only copy of user
    // data is not a worse victim, it is not a victim at all -- so it is not in
    // the list and the walk above never sees one. The count is maintained
    // instead, which reports the same figure the full scan used to: how many
    // slots the rule stood in front of this time.
    m_stats.dirtyEvictionsRefused += m_onlyCopyUnpinned;

    // Counted only when the lock is what stood between the caller and a slot.
    // Locked candidates that were passed over while some OTHER slot was taken
    // are the system working, not a refusal.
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

    // Counted before anything is taken, so a refused acquire still records that
    // the chunk was asked for again -- a refusal after a needless eviction is
    // exactly the cycle this measures.
    if (const auto seen = m_recentlyEvicted.find(macroIdx); seen != m_recentlyEvicted.end()) {
        if (m_tick - seen->second <= kRefaultWindowTicks) ++m_stats.refaults;
        m_recentlyEvicted.erase(seen);
    }

    // ── THE CHOICE, WHICH IS THE ONLY PART A POLICY OWNS ────────────────────
    uint32_t slot;
    if (m_policy) {
        slot = m_policy->chooseSlot(macroIdx, ignoreWorkingSetLock, mode);
        // A policy may legitimately name a slot that is still on the free stack;
        // leaving it there would hand the same slot out twice.
        if (slot < m_slots.size()) takeFreeSlot(slot);
    } else {
        slot = findFreeSlot();
        // A chunk nobody asked for takes a free slot or nothing. Never a victim:
        // an unrequested sibling must not cost a chunk something wanted, and a
        // fault-in must never be handed a slot it is itself still decoding into.
        if (slot == kInvalidSlot && mode != AcquireMode::Opportunistic) {
            slot = findEvictionVictim(ignoreWorkingSetLock);
        }
    }

    if (slot == kInvalidSlot) {
        // Everything resident is pinned, encoding, or dirty. Forcing one out
        // would either race a transfer or destroy user data, so the honest
        // answer is to refuse and let the caller drain encodes first.
        ++m_stats.acquireFailures;
        return AcquireStatus::Full;
    }

    // ── AND EVERYTHING PAST HERE IS STATE, WHICHEVER CHOSE ──────────────────
    //
    // Tested on OCCUPANCY rather than on "did we evict": the built-in path knows
    // which branch it took, an injected policy does not, and the unbind a
    // recycled slot needs is the same either way.
    if (m_slots[slot].state != SlotState::Free) {
        outEvictedMacro = m_slots[slot].macroIdx;

        // Dirty here means "unencoded", and the victim search has already
        // guaranteed it is not edited -- so this density is being thrown away
        // rather than left behind in a bitstream. The caller has to know which:
        // one of the two leaves something to decode later and the other leaves a
        // chunk that has to be evaluated from the scene again.
        if (outEvictedWasDiscarded) *outEvictedWasDiscarded = m_slots[slot].dirty();

        m_residency.erase(outEvictedMacro);
        ++m_stats.evictions;
        m_recentlyEvicted[outEvictedMacro] = m_tick;
        if (m_policy) m_policy->onUnbound(outEvictedMacro, slot);
    }

    {
        SlotEdit edit(*this, slot);

        // ⚠️ UNLINKED EXPLICITLY, AND NOT AS TIDINESS. A recycled slot is a NEW
        // occupant and has to re-enter the LRU list at the tail. SlotEdit only
        // moves a slot that is already a member when its lastSeenTick CHANGED,
        // and a chunk evicted and re-acquired inside one tick does not change it
        // -- so the victim would keep its place at the head and be chosen again
        // on the very next acquire. That is the one-slot recycling
        // WithNoVisibilitySignalVictimsStillRotate exists to catch.
        lruUnlink(slot);

        Slot& s = m_slots[slot];
        s = Slot{};                    // a recycled slot must not inherit generations
        s.macroIdx = macroIdx;
        s.state = SlotState::Resident;
        s.lastWriteTick = m_tick;

        // Freshly acquired is the HOTTEST a chunk can be -- something asked for
        // it this very tick. Leaving it at 0 would make every chunk paged in for
        // a bake the coldest thing in the arena and hand its slot straight to
        // the next acquire, which is a thrash rather than a policy.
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

bool DensityArena::pin(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    SlotEdit edit(*this, slot);
    ++m_slots[slot].pins;

    // A pin is the strongest possible statement that a chunk is in use, so it
    // refreshes the heat as well as forbidding eviction outright. Without this a
    // chunk that a bake pins and releases every frame -- never drawn, because
    // its geometry is what the bake is producing -- would look ice cold to the
    // victim search the instant the pin came off.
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

    // Releasing the last pin starts the debounce rather than encoding now: the
    // gizmo may come straight back, and design.md 3.4b wants one encode per
    // gesture, not one per release.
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
    ++s.generation;              // now != encodedGeneration, so dirty
    s.lastWriteTick = m_tick;    // and the debounce restarts
    s.lastSeenTick  = m_tick;    // ...and a chunk being written is being used

    // Sticky, and only ever in one direction. A procedural write over a chunk
    // that already holds a sculpt stroke does not make the chunk rebuildable --
    // the stroke is still in there, mixed into the same voxels, and there is
    // nothing left that could tell them apart. The same argument holds for
    // voxelized density with more force: its CSG primitives have been destroyed,
    // so there is not even a stack left to re-evaluate.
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

    // m_encodeSlots is exactly owesEncode() -- {Resident, dirty, irreproducible}.
    // That is the whole filter bar the pin and the debounce, and in a world that
    // is entirely live CSG it is EMPTY, so this costs nothing per tick instead of
    // a pass over 8,192 slots to discover the same thing.
    //
    // ══ TWO PASSES, AND THE ORDER BETWEEN THEM IS A SAFETY PROPERTY ═══════════
    //
    // Order WITHIN a pass is arbitrary (the index is swap-erased) and always was;
    // order BETWEEN them is not. An edited chunk's encode is the only thing
    // standing between a brush stroke and an eviction that drops it. A voxelized
    // chunk's is equally load-bearing -- both are irreproducible -- but a voxelize
    // pass produces THOUSANDS of them at once while a brush stroke produces a
    // handful, so an unordered set would leave the stroke waiting behind an
    // arbitrary number of bulk encodes. Same argument §0.12.7 made about
    // procedural banking, and the same answer.
    for (const bool wantEdited : { true, false }) {
        for (const uint32_t slot : m_encodeSlots) {
            if (outMacroIdx.size() >= m_config.maxEncodesPerTick) return;

            const Slot& s = m_slots[slot];
            if (s.edited != wantEdited) continue;

            // A pin outranks pressure. A pinned chunk is one the user is holding
            // a gizmo over: encoding it mid-drag pays the most expensive stage in
            // the chain for a result that is stale before it lands.
            if (s.pins > 0) continue;

            const bool debounceExpired =
                (m_tick - s.lastWriteTick) >= m_config.encodeDebounceTicks;
            if (!debounceExpired && !underPressure) continue;

            outMacroIdx.push_back(s.macroIdx);
        }
    }
}

// ===========================================================================
// THE SECTOR BATCH
//
// One pass to SEED (which sector, which class), one pass to FILL. Both walk
// m_encodeSlots, which is already exactly the set that owes an encode, so the
// cost is proportional to the encode backlog and not to the arena.
//
// ⚠️ THE SEED SEARCH IS ORDERED AND THE FILL IS NOT. The seed decides what gets
// encoded this tick, so it is the decision that can starve something; the fill
// merely gathers everything that agrees with it, and within a sector there is
// nothing to prefer.
// ===========================================================================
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

    // A candidate in the ordinary sense: it owes an encode (guaranteed by
    // membership of m_encodeSlots), nothing is reading it, and either its
    // debounce has expired or the caller is under pressure.
    const auto eligible = [&](const Slot& s) {
        if (s.pins > 0) return false;
        if (underPressure) return true;
        return (m_tick - s.lastWriteTick) >= m_config.encodeDebounceTicks;
    };

    // ── Seed: edited first, then voxelized ───────────────────────────────────
    for (const bool wantEdited : { true, false }) {
        for (const uint32_t slot : m_encodeSlots) {
            const Slot& s = m_slots[slot];
            if (s.edited != wantEdited) continue;
            if (!eligible(s)) continue;

            const uint32_t key = sectorKeyOf(s.macroIdx);
            if (key == kInvalidSector) continue;   // outside any sector: not storable

            outSectorKey = key;
            outClass = wantEdited ? WriteSource::UserEdit : WriteSource::Voxelized;
            break;
        }
        if (outSectorKey != kInvalidSector) break;
    }

    if (outSectorKey == kInvalidSector) return;

    // ── Fill: everything in the same sector of the same class ────────────────
    const bool wantEdited = (outClass == WriteSource::UserEdit);
    for (const uint32_t slot : m_encodeSlots) {
        if (outMacroIdx.size() >= kPagesPerSector) break;

        const Slot& s = m_slots[slot];
        if (s.edited != wantEdited) continue;
        if (!eligible(s)) continue;
        if (sectorKeyOf(s.macroIdx) != outSectorKey) continue;

        outMacroIdx.push_back(s.macroIdx);
    }

    // ⚠️ ASCENDING, AND THAT IS A REQUIREMENT RATHER THAN A TIDINESS. The codec
    // pairs container index i with the i-th SET BIT of the occupancy word
    // (voxelCodec.h), and the encoder is handed the chunks in the order they sit
    // in its input buffer. Slot order and macro-index order agree by construction
    // (sectorSpace.h), so sorting by macro index is sorting by slot -- and an
    // unsorted batch would pair every chunk's payload with some other chunk's
    // destination page. That is real geometry in the wrong cell, decoding without
    // complaint: packetDecodePlan.h's silent failure, exactly.
    std::sort(outMacroIdx.begin(), outMacroIdx.end());
}

bool DensityArena::beginEncode(uint32_t macroIdx, uint64_t& outGeneration) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    if (m_slots[slot].state != SlotState::Resident) return false;   // already encoding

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
        // The chunk left the arena while its encode ran. That should be
        // impossible -- Encoding is not an evictable state -- so say so rather
        // than absorbing it.
        LOG_WARN("[DensityArena] endEncode for chunk {} which is no longer resident.", macroIdx);
        return;
    }

    SlotEdit edit(*this, slot);
    Slot& s = m_slots[slot];
    s.state = SlotState::Resident;

    if (!ok) {
        // Nothing is cleaned. The chunk stays dirty and therefore stays
        // ineligible for eviction, which is the safe direction: a failed encode
        // costs a retry, and pretending it worked costs the data.
        ++m_stats.encodesFailed;
        return;
    }

    // Clean AS OF the generation the encode actually read. If an edit landed
    // while it ran, s.generation has moved past this and the chunk stays dirty --
    // which is exactly the case a boolean flag would clear and lose.
    s.encodedGeneration = generation;
    ++m_stats.encodesFinished;
}

void DensityArena::noteVisible(uint32_t macroIdx) {
    const uint32_t slot = slotOf(macroIdx);
    if (slot == kInvalidSlot) { ++m_stats.visibleMisses; return; }

    SlotEdit edit(*this, slot);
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

    // Bounded by pruning rather than by a cap: a cap would silently stop
    // counting refaults during exactly the storm worth measuring.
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
    // Indexed BY SLOT and never compacted: a free slot is an entry, because
    // where the holes are is half of what the view exists to show.
    out.assign(m_slots.size(), SlotView{});
    for (size_t i = 0; i < m_slots.size(); ++i) {
        const Slot& s = m_slots[i];
        SlotView& v = out[i];
        v.state  = s.state;
        if (s.state == SlotState::Free) continue;   // leave macroIdx UINT32_MAX

        v.macroIdx         = s.macroIdx;
        v.pins             = s.pins;
        v.dirty            = s.dirty();
        v.edited           = s.edited;
        v.voxelized        = s.voxelized;
        v.workingSetLocked = isWorkingSetLocked(s);
        v.lastSeenTick     = s.lastSeenTick;
    }
}

} // namespace compute::svo
