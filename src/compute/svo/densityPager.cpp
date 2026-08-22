#include "compute/svo/densityPager.h"

#include "compute/streaming/packetContainer.h"
#include "core/logger.h"
#include "core/pageIdFeedback.h"

#include <algorithm>

namespace compute::svo {

// ── The placeholder store ───────────────────────────────────────────────────

void HostBitstreamStore::put(uint32_t macroIdx, const uint8_t* data, size_t bytes) {
    auto& slot = m_streams[macroIdx];
    m_bytes -= slot.size();
    slot.assign(data, data + bytes);
    m_bytes += slot.size();
}

const std::vector<uint8_t>* HostBitstreamStore::get(uint32_t macroIdx) const {
    const auto it = m_streams.find(macroIdx);
    return it == m_streams.end() ? nullptr : &it->second;
}

bool HostBitstreamStore::has(uint32_t macroIdx) const {
    return m_streams.find(macroIdx) != m_streams.end();
}

const char* toString(ResidencyStatus status) {
    switch (status) {
        case ResidencyStatus::AlreadyResident: return "AlreadyResident";
        case ResidencyStatus::Decoded:         return "Decoded";
        case ResidencyStatus::Cleared:         return "Cleared";
        case ResidencyStatus::Regenerated:     return "Regenerated";
        case ResidencyStatus::ArenaFull:       return "ArenaFull";
        case ResidencyStatus::Invalid:         return "Invalid";
    }
    return "?";
}

// ── Lifecycle ───────────────────────────────────────────────────────────────

bool DensityPager::initialize(CudaManager* cuda, SvoManager* svo,
                              const DensityArenaConfig& config,
                              IBitstreamStore* store) {
    if (!cuda || !cuda->isAvailable() || !svo) return false;

    m_cuda = cuda;
    m_svo  = svo;
    m_store = store ? store : &m_ownedStore;

    m_gridX = svo->getGridX();
    m_gridY = svo->getGridY();
    m_gridZ = svo->getGridZ();

    m_arena.initialize(config);

    // ── LOD0 RESIDENCY IS THE COORDINATOR'S FROM HERE ───────────────────────
    //
    // Installed after initialize() because the policy is told the slot count and
    // initialize() is what fixes it. A refused bring-up leaves the policy null,
    // which selects the arena's built-in LRU -- degraded, not broken.
    if (m_residencyPolicy.initialize(&m_arena, m_gridX, m_gridY, m_gridZ,
                                     m_arena.config().slotCount)) {
        m_arena.setResidencyPolicy(&m_residencyPolicy);
    } else {
        LOG_ERROR("[DensityPager] the coordinator could not take LOD0 residency; "
                  "falling back to the arena's own LRU");
    }

    // ONE encode at a time still (design.md R4), and 64 CHUNKS per encode. The
    // header's "it is correct, and it is temporary" note about per-chunk encoding
    // is what shift 22 closed -- see sectorCodec.h.
    if (!m_encoder.initialize(cuda)) {
        LOG_ERROR("[DensityPager] SectorEncoder init failed");
        return false;
    }
    if (!m_decoder.initialize(cuda)) {
        LOG_ERROR("[DensityPager] SectorDecoder init failed");
        return false;
    }

    // One page per slot, held for life and bound to no chunk. reservePageIndex()
    // rather than allocPage() because the latter binds the page to a chunk, and
    // an arena slot's page must outlive every chunk that passes through it.
    m_slotPages.resize(m_arena.config().slotCount, UINT32_MAX);
    for (uint32_t s = 0; s < m_slotPages.size(); ++s) {
        const uint32_t page = svo->reservePageIndex(cuda->getMainStream());
        if (page == UINT32_MAX) {
            LOG_ERROR("[DensityPager] Pool exhausted at slot {} of {}; the SVO must be "
                      "initialised with at least that many pages.", s, m_slotPages.size());
            return false;
        }
        m_slotPages[s] = page;
    }

    // One byte per slot, all debts clear: an empty arena owes nobody an
    // announcement. Sized here alongside m_slotPages because every index into
    // one is an index into the other.
    m_slotOwesAnnounce.assign(m_slotPages.size(), 0u);

    CUDA_CHECK(cuMemAlloc(&m_dMipChunk, sizeof(RockChunkParams) * kPagesPerSector));
    m_mipParams.reserve(kPagesPerSector);

    m_faultSlots.reserve(kPagesPerSector);
    m_faultPages.reserve(kPagesPerSector);
    m_faultMacros.reserve(kPagesPerSector);
    m_encoding.reserve(kPagesPerSector);

    LOG_INFO("[DensityPager] Ready: {} arena slots ({:.1f} MiB of density), "
             "debounce {} ticks, {} sector encode(s)/tick of up to {} chunks.",
             m_arena.config().slotCount,
             m_arena.arenaBytes() / (1024.0 * 1024.0),
             m_arena.config().encodeDebounceTicks,
             m_arena.config().maxEncodesPerTick,
             kPagesPerSector);
    return true;
}

void DensityPager::destroy() {
    // =======================================================================
    // THE DEVICE HAS TO BE IDLE BEFORE ANY OF THIS, AND IT IS NOT IDLE BY THE
    // TIME WE GET HERE.
    //
    // Everything freed below is memory the GPU may still be writing into: the
    // pinned staging buffers are the destination of copies issued by
    // beginEncodeAsync(), the encoder's scratch is being read by kernels queued
    // on the async stream, and m_dBitstream is the source of a decode that a
    // bake dispatched this frame. cuMemFreeHost() on a pinned buffer that a
    // running copy names is an access violation INSIDE THE DRIVER at exit --
    // no stack, nothing pointing at this function, and it only happens when
    // there was work in flight, which at a normal shutdown there always is.
    //
    // The pager runs its own tick every frame now (SimulationEngine::
    // tickDensityPaging), so "an encode is probably in flight" went from
    // unlikely to normal. This is the shutdown crash that turning the pager on
    // produced, and it is why the pager's destroy() has to drain rather than
    // assume its caller did.
    //
    // cuCtxSynchronize rather than a per-stream wait: the work is spread over
    // the main stream (forced flushes), the async stream (the tick) and
    // whatever stream a bake used, and enumerating them here would be a list to
    // get wrong. This is a teardown; the whole-context wait costs nothing that
    // matters.
    // =======================================================================
    if (m_cuda && m_cuda->isAvailable()) {
        // The in-flight encode first, so the arena is left consistent and any
        // completed bytes actually reach the store rather than being abandoned
        // with the buffers freed underneath them.
        while (encodeInFlight()) {
            const SectorEncoder::Poll state = m_encoder.drain();
            if (state == SectorEncoder::Poll::Completed) {
                storeEncoded(m_encoder.container(), m_encoder.containerBytes());
                m_encoder.finish();
                finishEncode(true);
            } else {
                m_encoder.finish();
                finishEncode(false);
            }
        }
        CUDA_CHECK(cuCtxSynchronize());
    }

    m_encoding.clear();

    if (m_dMipChunk)  { cuMemFree(m_dMipChunk);  m_dMipChunk  = 0; }

    m_encoder.destroy();
    m_decoder.destroy();
    m_arena.reset();
    m_slotPages.clear();
    m_slotOwesAnnounce.clear();
    m_ownedStore.clear();

    // Dropped rather than kept: it is a std::function that almost certainly
    // captures the systems this pager was serving, and holding it past teardown
    // keeps them alive -- or, worse, keeps a pointer to one that is not.
    m_regenerate = nullptr;

    m_cuda = nullptr;
    m_svo  = nullptr;
    m_store = nullptr;
}

void DensityPager::macroToCoord(uint32_t macroIdx, int32_t& cx, int32_t& cy, int32_t& cz) const {
    const uint32_t perLayer = m_gridX * m_gridZ;
    cy = static_cast<int32_t>(macroIdx / perLayer);
    const uint32_t rem = macroIdx % perLayer;
    cz = static_cast<int32_t>(rem / m_gridX);
    cx = static_cast<int32_t>(rem % m_gridX);
}

// ── Residency ───────────────────────────────────────────────────────────────

ResidencyStatus DensityPager::makeResident(int32_t cx, int32_t cy, int32_t cz,
                                           uint32_t& outPageIndex, CUstream stream,
                                           ResidencyMode mode, ResidencyPurpose purpose) {
    outPageIndex = UINT32_MAX;
    if (!m_cuda || !inGrid(cx, cy, cz)) return ResidencyStatus::Invalid;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    uint32_t slot = 0, evictedMacro = UINT32_MAX;
    bool evictedWasDiscarded = false;

    // ======================================================================
    // ONLY THE EDIT PATH MAY TAKE A CHUNK THAT IS ON SCREEN.
    //
    // The working set lock (densityArena.h) exists so that a camera seeing more
    // chunks than the arena holds degrades instead of thrashing: the bake and
    // the streamer are told Full, defer, and the world draws with the geometry
    // it already has. Both of them have a next tick to try again on.
    //
    // An edit does not. Refusing it means a chunk of a brush stroke is simply
    // not applied, and per §0.1 the density IS the record -- so here the
    // thrashing is the lesser harm, and it is bounded anyway: the chunk it
    // takes is faulted straight back in on the next frame's readback.
    // ======================================================================
    const bool ignoreLock = (mode == ResidencyMode::Forced);

    AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro,
                                             &evictedWasDiscarded, ignoreLock);

    // ======================================================================
    // FORCED RESIDENCY: ENCODE, THEN EVICT. NEVER EVICT INSTEAD OF ENCODING.
    //
    // A synchronous edit cannot take "come back later" for an answer -- a brush
    // whose footprint is larger than the arena would otherwise be applied to
    // some of its chunks and not others, which is a half-applied edit and worse
    // than a stall.
    //
    // But "force" here means forcing the ENCODE, not forcing the eviction. The
    // reason a dirty slot is ineligible is that it holds the only copy of
    // somebody's density (§0.1: the bitstream IS the save format). Evicting it
    // anyway would make this function the thing that destroys user work, which
    // is precisely the hazard the arena's eligibility rule exists to prevent.
    // So this drives the encodes to completion and asks again -- the stall the
    // caller accepted, and no data lost.
    //
    // PINNED SLOTS ARE STILL REFUSED, and that is not a policy that could be
    // relaxed: a pin means something is reading that page right now. If the
    // retry still fails, every slot is pinned, which means the caller is holding
    // more pins than the arena has slots -- a caller bug, reported rather than
    // papered over.
    // ======================================================================
    if (acquired == AcquireStatus::Full && mode == ResidencyMode::Forced) {
        flushDirtyForSpace(stream);
        acquired = m_arena.acquire(macroIdx, slot, evictedMacro, &evictedWasDiscarded, ignoreLock);
        if (acquired != AcquireStatus::Full) ++m_stats.forcedEvictions;
    }

    if (acquired == AcquireStatus::Full) {
        // Everything is pinned, encoding, or dirty. The caller drains encodes and
        // retries; forcing it would either race a transfer or destroy the only
        // copy of somebody's density.
        ++m_stats.arenaFull;
        return ResidencyStatus::ArenaFull;
    }

    outPageIndex = m_slotPages[slot];

    if (acquired == AcquireStatus::AlreadyResident) {
        // ══ PAYING THE DEFERRED ANNOUNCEMENT ═════════════════════════════════
        //
        // The chunk is here because some neighbour's mesh needed to read across
        // it, and nothing has ever asked to SEE it. Now something has. This is
        // the only point at which that can be noticed: an already-resident chunk
        // writes no page-table entry, so the announcement that
        // setPageIndexForChunk() would have made is not going to happen by
        // itself, and without this the chunk holds density for the rest of the
        // session and never grows a mesh.
        if (purpose == ResidencyPurpose::Requested && m_slotOwesAnnounce[slot]) {
            m_slotOwesAnnounce[slot] = 0;
            m_svo->announceChunkMeshable(cx, cy, cz);
            ++m_stats.deferredAnnouncements;
        }
        return ResidencyStatus::AlreadyResident;
    }

    // A victim was displaced, and it left in one of exactly two conditions:
    //
    //   * CLEAN -- its bitstream is in the store and a later acquire decodes it.
    //   * DIRTY BUT PURELY PROCEDURAL -- its density has just been thrown away,
    //     and a later acquire rebuilds it through the regenerator. The arena
    //     only offers this victim when a regenerator exists (see the tagging in
    //     markWritten), so there is always something that can put it back.
    //
    // Either way the table entry becomes COMPRESSED and not EMPTY. The state
    // means "real density exists but is not resident", and both cases satisfy
    // it -- the density is in a bitstream, or it is in the scene the chunk can
    // be evaluated from. EMPTY would tell every later pass there was never
    // anything there, so nothing would ever ask for it back.
    if (evictedMacro != UINT32_MAX) {
        int32_t ex = 0, ey = 0, ez = 0;
        macroToCoord(evictedMacro, ex, ey, ez);
        m_svo->markPageCompressed(ex, ey, ez);
        ++m_stats.evictions;
        if (evictedWasDiscarded) ++m_stats.discards;
    }

    // The decoder writes only what it reconstructs -- air is absence, not a
    // write -- so the page must be zero first or it keeps the previous
    // occupant's density wherever this chunk is empty. The regenerator relies on
    // the same guarantee and its contract says so.
    CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)outPageIndex * SVO_PAGE_VOXELS;
    CUDA_CHECK(cuMemsetD8Async(page0, 0, SVO_PAGE_VOXELS, stream));

    // ══ THE ASYMMETRIC FAULT-IN, IN THE ORDER ITS THREE ANSWERS MUST BE ASKED ══
    //
    //   1. the chunk-keyed store   -- a SCULPTED chunk, one container, one chunk.
    //   2. the sector-keyed store  -- a VOXELIZED chunk, one container, 64 chunks.
    //   3. the regenerator         -- a LIVE CSG chunk, one kernel, one chunk.
    //
    // ⚠️ 1 BEFORE 2, AND THE REASON IS STALENESS, NOT PREFERENCE. A voxelized
    // chunk that is then sculpted has its new density stored by the durable tier
    // while the sector still holds the version from before the stroke -- a
    // perfectly valid container with the wrong answer in it, which is the worst
    // kind. Same argument §0.12.9 makes about the warm tier, and the same order.
    // (SectorBitstreamStore::erasePage() is the belt to this braces: the stale
    // slot is dropped as well as outranked.)
    //
    // ⚠️ 3 LAST, AND ONLY FOR CHUNKS NEITHER STORE HOLDS. That is the hybrid rule
    // arriving at the one place it is visible per frame: a live procedural chunk
    // costs one csg_eval_chunk_kernel over 32^3 and nothing else, because §0.12.10
    // measured that beating the codec, while a voxelized chunk has no CSG left to
    // evaluate and MUST come out of L2 or not at all.
    bool decoded = decodeInto(macroIdx, outPageIndex, stream);

    if (!decoded && m_sectorStore && m_sectorStore->hasPage(0, macroIdx)) {
        decoded = faultInSector(macroIdx, slot, outPageIndex, stream);
    }

    // NO BITSTREAM IS THE NORMAL CASE NOW, not the exceptional one. Before
    // source tagging, a chunk with nothing stored had either never been authored
    // or never been encoded; now it is also every procedural chunk that has been
    // through an eviction. Rebuilding it here is what makes discarding safe --
    // and it is done BEFORE the table is published, on the same stream, so
    // nothing can observe the page between the memset and the fill.
    bool regenerated = false;
    if (!decoded && m_regenerate) {
        regenerated = m_regenerate(cx, cy, cz, outPageIndex, stream);
        if (regenerated) regenerateMips(macroIdx, outPageIndex, stream);

        // ══ A REGENERATED PAGE IS A WRITE, AND SAYING SO IS WHAT BREAKS THE
        //    RE-EVALUATION TREADMILL ═════════════════════════════════════════
        //
        // The arena reads `clean` as "this slot's density is in the store" -- the
        // eviction path's own comment says so. For a page the REGENERATOR just
        // filled that is false: the density was rebuilt from the scene and there
        // are no bytes anywhere. Benign while procedural chunks were only ever
        // discarded, because the answer on the way back in was the same either
        // way. Not benign once there is an L2 to bank into: a chunk that arrives
        // this way is never dirty, so it is never a candidate, so it is never
        // banked -- and it is precisely the population the cache exists for. The
        // first eviction discards it, and every fault-in after that re-runs the
        // CSG forever while the cache sits empty.
        //
        // Marked through the arena rather than this class's own markWritten():
        // that one exists to downgrade an unbacked Procedural tag to UserEdit, and
        // here the regenerator is demonstrably installed -- we are inside the
        // branch that just called it.
        //
        // ⚠️ GATED ON THE CACHE, and not because it would be wrong otherwise. It
        // would be strictly more truthful with the cache off too, and it would
        // sharpen findEvictionVictim()'s cost tie-break, which currently reads a
        // regenerated slot as bitstream-backed and prefers evicting it on the
        // strength of a decode that is not available. That is a real improvement
        // and it is not this shift's: it moves `dirtySlots`, `uneditedDiscards`
        // and the victim choice in a build where nothing else changed, and those
        // are the numbers every measurement in §0.9 and §0.11 was taken against.
        //
        // ⚠️ SHIFT 22 DROPPED IT AGAIN, AND THE REASON IS THE HYBRID RULE ITSELF.
        // The mark existed to make a regenerated chunk a BANKING candidate; under
        // the hybrid rule procedural density is never banked, so the mark would
        // now buy nothing at all and would cost what §0.12.3 deliberately declined
        // to spend: it moves `dirtySlots`, `uneditedDiscards` and the victim
        // choice, which are the numbers §0.9 and §0.11 were measured against. A
        // regenerated chunk is CLEAN and discardable, which is exactly what it is.
    }

    // ══ RESIDENCY IS NOT BAKEABILITY ═════════════════════════════════════════
    //
    // Read the OLD state before the table is overwritten. A chunk arriving over
    // COMPRESSED is coming home -- §0.9.4 -- and a chunk arriving over anything
    // else has genuinely gained density.
    //
    // The flag is re-decided here and nowhere else, which is correct because
    // this branch is exactly "the slot's occupant changed": AcquireStatus::
    // Acquired is the one status that means a new chunk moved in.
    const uint32_t* table = m_svo->getHostPageTable();
    const bool gainedDensity = !table || table[macroIdx] != SVO_PAGE_COMPRESSED;

    // ══ ...AND A DECODE IS BAKEABILITY TOO, WHICH COMING-HOME ALONE MISSED ═══
    //
    // §0.9.4's rule was "coming home owes nobody an announcement", and its
    // justification is a claim about the GEOMETRY CACHE rather than about the
    // density: a chunk returning to a slot has the density it left with, so its
    // cached mesh is still correct and re-announcing it would throw away a bake
    // that is already published.
    //
    // The claim holds only while the mesh is still cached, and two things drop
    // one -- MeshResolution::enforceBudget() evicting a record under VRAM
    // pressure, and a pool rebuild. After either, the chunk is COMPRESSED, comes
    // back by a decode, and is never announced by anybody: density resident,
    // geometry gone, and nothing in the engine with a reason to ask again. In a
    // voxelized world that is the whole layer, because a voxelized chunk's ONLY
    // route back is the decode.
    //
    // So a decode announces as well. It is not a weakening of §0.10.1 -- that is
    // about which PURPOSE may announce, and this is still Requested-only -- and
    // it costs nothing when the mesh is intact, because
    // VoxelRenderManager::primeCacheFromNewDensity() drops an announcement for a
    // chunk whose record is Resident or Baking before it reaches invalidateChunk()
    // and its halo. The announcement is a question; the render manager owns the
    // answer, and it is the only thing that can see the geometry.
    //
    // A REGENERATED chunk deliberately does not qualify. It is the live CSG
    // population, it comes home over COMPRESSED constantly as the far field
    // churns, and re-announcing it is exactly the treadmill §0.9.4 measured.
    const bool wantsMesh   = gainedDensity || decoded;
    const bool announceNow = wantsMesh && purpose == ResidencyPurpose::Requested;

    m_slotOwesAnnounce[slot] = (wantsMesh && !announceNow) ? 1u : 0u;
    if (m_slotOwesAnnounce[slot]) ++m_stats.boundarySampleFaults;

    // Publish the page AFTER the fill is queued, on the same stream, so anything
    // ordered behind this sees a table and a page that agree.
    m_svo->setPageIndexForChunk(cx, cy, cz, outPageIndex, announceNow);

    // ⚠️ AND THE DECODE'S ANNOUNCEMENT HAS TO BE MADE SEPARATELY, because
    // setPageIndexForChunk() drops it: it ANDs announceNewDensity with its own
    // "previous != COMPRESSED" test, and the coming-home case is exactly
    // previous == COMPRESSED. That test is right where it is -- it is what stops
    // the far field's regeneration churn announcing itself -- so this asks
    // through the door built for the question instead of widening it.
    if (announceNow && !gainedDensity) {
        m_svo->announceChunkMeshable(cx, cy, cz);
        ++m_stats.deferredAnnouncements;
    }

    m_svo->flushTableToGPU(stream);

    if (decoded)     { ++m_stats.decodes;       return ResidencyStatus::Decoded; }
    if (regenerated) { ++m_stats.regenerations; return ResidencyStatus::Regenerated; }
    ++m_stats.clears;
    return ResidencyStatus::Cleared;
}

// ===========================================================================
// THE REGENERATOR, AND WHY INSTALLING IT IS ALSO A POLICY CHANGE
//
// Discarding procedural density is only correct if something can rebuild it.
// Those are not two features that happen to go together -- the second is the
// entire justification for the first, and a build where one shipped without the
// other would lose terrain rather than lose bytes. So they are one call, and
// allowsDiscard() is defined as "a regenerator is installed" rather than as a
// separate flag that could disagree with it.
//
// What happens without one is not a failure but a reversion: markWritten()
// upgrades every Procedural tag to UserEdit, so nothing is ever discardable and
// the arena behaves exactly as it did before source tagging existed.
// ===========================================================================
void DensityPager::setRegenerator(Regenerator regenerator) {
    const bool was = allowsDiscard();
    m_regenerate = std::move(regenerator);

    if (was != allowsDiscard()) {
        LOG_INFO("[DensityPager] Procedural density may now be {} on eviction.",
                 allowsDiscard() ? "DISCARDED and rebuilt from the scene"
                                 : "kept (no regenerator; every write counts as user data)");
    }
}

bool DensityPager::decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream) {
    const std::vector<uint8_t>* blob = m_store ? m_store->get(macroIdx) : nullptr;
    if (!blob || blob->empty()) return false;   // never authored, or never encoded

    // One chunk of the container into exactly one page. This is what the page
    // indirection added in e52ab5e exists for.
    if (!m_decoder.decode(blob->data(), blob->size(), m_svo->getVoxelPool(0),
                          &pageIndex, 1, stream)) {
        return false;
    }

    // The decoder reconstructs 32^3 and nothing else, so LOD1 and LOD2 for this
    // page still hold whatever the LAST chunk to occupy the slot left there.
    // Without this the chunk is correct up close and wrong at distance -- and
    // wrong in a way that reads as a mesher or LOD-selection bug, because the
    // near view it is compared against is right.
    regenerateMips(macroIdx, pageIndex, stream);
    return true;
}

// ===========================================================================
// THE ASYMMETRIC FAULT-IN
//
// One PageID request for a voxelized chunk pays for its whole 4x4x4
// neighbourhood, because the bytes are already in one container and the decoder
// scatters a batch in one launch. Decoding one chunk out of it would cost a
// host-side extractChunk() and the SAME launch -- so the 63 siblings are very
// nearly free, and having them is what makes a camera rotating in place cost
// nothing instead of 63 more fault-ins.
//
// ⚠️ THE SIBLINGS ARE NOT ANNOUNCED AS MESHABLE, AND THAT IS THE §0.10.1 LESSON
// APPLIED RATHER THAN RELEARNED. Announcing 64 chunks per fault-in would queue
// 64 mesh jobs for density nobody asked to see, each of which faults in its own
// positive-neighbour halo -- the spreading wavefront that took a shift to find
// and another to fix. They are taken exactly as ResidencyPurpose::BoundarySample
// takes a neighbour: density present, nothing announced, and the announcement
// DEBT left on the slot so that a chunk somebody later asks for properly is
// announced late rather than never.
//
// ⚠️ AND IT IS BEST EFFORT. The arena is asked for the siblings with the working
// set lock ON -- they are a prefetch, and a prefetch that evicts what is on
// screen is worse than no prefetch -- and the walk stops at the first refusal.
// The chunk that was actually REQUESTED is never dropped: its slot was taken by
// the caller before this ran.
// ===========================================================================
bool DensityPager::faultInSector(uint32_t macroIdx, uint32_t slot, uint32_t pageIndex,
                                 CUstream stream) {
    const SectorSpace* space = m_sectorSpace ? m_sectorSpace->cascade(0) : nullptr;
    if (!space) return false;

    const uint32_t sectorIndex = space->sectorOf(macroIdx);
    if (sectorIndex == kInvalidSector) return false;

    // Scoped immunity for the whole fault-in. SECOND LINE OF DEFENCE, and stated
    // honestly: what actually stops a sibling from evicting this operation's own
    // pages is that a grant STAMPS THE PAGE VISIBLE for the frame, and siblings
    // search invisible pages only. Removing this scope fails no test today.
    //
    // It stays because that invariant is one edit away from not holding, and the
    // failure it would let back in is silent -- a fault-in scattering over
    // density it decoded moments earlier, measured at 2,469 mismatched voxels
    // before ReplaceInvisible and the grant stamp between them closed it.
    AllocationTransaction faultScope(m_residencyPolicy.budget());

    const uint64_t occupancy = m_sectorStore->occupancyOf(0, sectorIndex);
    if (occupancy == 0) return false;

    const uint32_t wantedSlot = space->slotOf(macroIdx);

    m_faultSlots.clear();
    m_faultPages.clear();
    m_faultMacros.clear();

    // ── Which of the sector's stored slots can we actually fill? ─────────────
    //
    // ASCENDING SLOT ORDER, which is the container's own chunk order
    // (packetContainer.h) -- so the page list built here indexes the container
    // directly and no sort or permutation is needed anywhere downstream.
    uint64_t taken = 0;
    const uint32_t budget = m_arena.config().sectorPrefetchPages;
    bool refused = false;

    for (uint32_t s = 0; s < kPagesPerSector; ++s) {
        if ((occupancy & (1ull << s)) == 0) continue;

        const uint32_t sibMacro = space->pageAt(sectorIndex, s);
        if (sibMacro == UINT32_MAX) continue;   // outside the grid; not storable either

        if (s == wantedSlot) {
            m_faultSlots.push_back(slot);
            m_faultPages.push_back(pageIndex);
            m_faultMacros.push_back(sibMacro);
            taken |= (1ull << s);
            continue;
        }

        if (m_faultSlots.size() >= budget) { refused = true; continue; }

        // ⚠️ ALREADY RESIDENT IS A SKIP AND NOT A FILL. The sibling may be holding
        // density somebody has since SCULPTED, and decoding the stored sector over
        // it would replace a brush stroke with the version from before it. It may
        // equally be mid-encode. Either way the arena's copy is the newer one.
        if (m_arena.isResident(sibMacro)) continue;

        // ⚠️ THE SIBLING RULE: a free slot, or a slot nobody is looking through.
        //
        // Nobody asked for this chunk -- the I/O brought it back alongside one
        // that was. But a packet is a 4x4x4 SPATIAL CUBE, so these 63 neighbours
        // are exactly the player's movement horizon, and a cache that is
        // 2048/2048 in steady state would otherwise drop every one of them and
        // re-fault them individually. Displacing cold pages for them is the
        // whole prefetch win.
        //
        // What it must never do is displace a page ON SCREEN: that would let a
        // chunk nobody asked for cost one somebody did. The chunk this fault-in
        // was FOR is safe by the same rule -- it was granted this frame, and a
        // grant stamps the page visible.
        uint32_t sibSlot = 0, evicted = UINT32_MAX;
        bool evictedDiscarded = false;
        const AcquireStatus got = m_arena.acquire(sibMacro, sibSlot, evicted,
                                                  &evictedDiscarded,
                                                  /*ignoreWorkingSetLock*/ false,
                                                  AcquireMode::ReplaceInvisible);
        if (got == AcquireStatus::Full) { refused = true; continue; }
        if (got == AcquireStatus::AlreadyResident) continue;   // raced; see above

        if (evicted != UINT32_MAX) {
            int32_t ex = 0, ey = 0, ez = 0;
            macroToCoord(evicted, ex, ey, ez);
            m_svo->markPageCompressed(ex, ey, ez);
            ++m_stats.evictions;
            if (evictedDiscarded) ++m_stats.discards;
        }

        const uint32_t sibPage = m_slotPages[sibSlot];
        CUDA_CHECK(cuMemsetD8Async(m_svo->getVoxelPool(0) + (size_t)sibPage * SVO_PAGE_VOXELS,
                                   0, SVO_PAGE_VOXELS, stream));

        m_faultSlots.push_back(sibSlot);
        m_faultPages.push_back(sibPage);
        m_faultMacros.push_back(sibMacro);
        taken |= (1ull << s);
    }

    if (m_faultSlots.empty() || (taken & (1ull << wantedSlot)) == 0) return false;

    // ── The container, whole or trimmed to what we could take ────────────────
    const std::vector<uint8_t>* held = m_sectorStore->getSector(0, sectorIndex);
    if (!held) return false;

    const uint8_t* container = held->data();
    size_t containerBytes = held->size();

    if (taken != occupancy) {
        // A sub-container, because the decoder decodes EVERY chunk the container
        // holds into pageIndices[i] -- there is no "skip this one". Rebuilding it
        // on the host is a memcpy of the blocks we want; the alternative would be
        // pointing the unwanted chunks at a scratch page, which is a decode we pay
        // for and throw away plus a page that is not ours to write.
        //
        // ⚠️ removeChunk() IN A LOOP, NOT buildContainer(), because the views
        // readContainer() hands out point INTO `held` -- which is the arena's one
        // scratch vector, and the next get() invalidates it. Going through the
        // container-editing primitives keeps every intermediate self-contained.
        m_faultContainer.assign(container, container + containerBytes);
        for (uint32_t s = 0; s < kPagesPerSector; ++s) {
            if ((occupancy & (1ull << s)) == 0) continue;
            if ((taken & (1ull << s)) != 0) continue;

            std::vector<uint8_t> trimmed;
            if (compute::streaming::removeChunk(m_faultContainer.data(), m_faultContainer.size(),
                                                s, trimmed)
                != compute::streaming::ContainerStatus::Ok) {
                return false;
            }
            m_faultContainer.swap(trimmed);
        }
        container = m_faultContainer.data();
        containerBytes = m_faultContainer.size();
        ++m_stats.sectorPartials;
    }

    const uint32_t count = static_cast<uint32_t>(m_faultPages.size());
    if (!m_decoder.decode(container, containerBytes, m_svo->getVoxelPool(0),
                          m_faultPages.data(), count, stream)) {
        return false;
    }

    regenerateMipsBatch(m_faultPages.data(), count, stream);

    // ── Publish the siblings, silently ───────────────────────────────────────
    //
    // Entry 0 is not necessarily the requested chunk (it is whichever slot is
    // lowest), so the requested one is recognised by its macro index rather than
    // by position. Its page table entry is the CALLER's to write -- makeResident()
    // does it after this returns, together with the announcement decision that
    // belongs to the purpose it was asked for.
    // ⚠️ THE DEBT IS UNCONDITIONAL HERE, WHERE IT USED TO BE `gained ? 1 : 0`.
    // Every sibling in this loop arrived BY A DECODE -- that is what the launch
    // above did -- so the coming-home exemption cannot apply to any of them:
    // that exemption is a claim about cached geometry surviving, and a chunk
    // whose only route back is L2 is precisely the one whose geometry may have
    // been dropped while it was away. Leaving the debt costs a byte and one hash
    // lookup if somebody later asks; not leaving it is a sibling that holds
    // density for the rest of the session and never grows a mesh.
    //
    // Still nothing is ANNOUNCED here, which is §0.13.4 unchanged: 64
    // announcements per fault-in is the spreading wavefront, and the debt is how
    // the one chunk somebody genuinely asks for is announced late rather than
    // never.
    for (uint32_t i = 0; i < count; ++i) {
        if (m_faultMacros[i] == macroIdx) continue;

        int32_t sx = 0, sy = 0, sz = 0;
        macroToCoord(m_faultMacros[i], sx, sy, sz);

        m_svo->setPageIndexForChunk(sx, sy, sz, m_faultPages[i], /*announce*/ false);
        m_slotOwesAnnounce[m_faultSlots[i]] = 1u;
        ++m_stats.boundarySampleFaults;
    }

    ++m_stats.sectorFaultIns;
    m_stats.sectorPrefetched += count;
    m_stats.decodes += (count - 1);   // the requested chunk is counted by the caller
    (void)refused;
    return true;
}

// ===========================================================================
// MIPS, AFTER A DECODE
//
// This used to be the CALLER's job, and the header said so: the kernel lives in
// RockModifierSystem and the pager had no business reaching into it. That was
// true of the kernel and false of the work -- every caller that decodes has to
// do this, immediately, on the same stream, and a contract that every caller
// must remember is one some caller eventually will not.
//
// Nothing of RockModifierSystem is actually needed. The launch wants a device
// list of RockChunkParams, the two pools and a stream, and the pager already
// holds the manager the pools come from. So it does it itself and the contract
// disappears rather than moving.
//
// On the CALLER'S stream, ordered after the decode that precedes it on the same
// stream. A second stream here would need a fence, and would buy nothing: the
// mips cannot start before the decode finishes anyway.
// ===========================================================================
void DensityPager::regenerateMips(uint32_t macroIdx, uint32_t pageIndex, CUstream stream) {
    (void)macroIdx;   // the kernel reads only pageIndex out of the params
    regenerateMipsBatch(&pageIndex, 1, stream);
}

// ===========================================================================
// ...AND THE SAME PASS FOR A WHOLE SECTOR, IN TWO LAUNCHES RATHER THAN 128.
//
// generate_brick_mip_kernel indexes its chunk by blockIdx.x and reads exactly
// one field of the params -- pageIndex -- so a batch is a longer list and a wider
// grid, which is how RockModifierSystem has always driven it. The single-chunk
// form above is now this with a count of one; it was never anything else.
// ===========================================================================
void DensityPager::regenerateMipsBatch(const uint32_t* pageIndices, uint32_t count,
                                       CUstream stream) {
    if (!pageIndices || count == 0 || count > kPagesPerSector) return;

    m_mipParams.clear();
    m_mipParams.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        // cx/cy/cz are unread by the kernel and are left zero rather than
        // reconstructed: filling them would imply they mean something here, and
        // the next person to add a field that DOES read them would find three
        // plausible values already in place.
        m_mipParams.push_back(RockChunkParams{ 0u, 0u, 0u, 0u, pageIndices[i], 0u });
    }

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dMipChunk, m_mipParams.data(),
                                 sizeof(RockChunkParams) * count, stream));

    // LOD0 (32) -> LOD1 (16), then LOD1 -> LOD2 (8). Block sizes are the ones
    // RockModifierSystem::regenerateMips uses: the kernel indexes a 3D thread
    // grid and loops internally, so they are chosen to stay inside the
    // 1024-thread limit rather than to match the target dimension.
    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        count, 1, 1,  16, 8, 8,  stream,
        m_dMipChunk, count, m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u);

    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        count, 1, 1,  8, 8, 8,  stream,
        m_dMipChunk, count, m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u);
}

// ── Pins and writes ─────────────────────────────────────────────────────────

bool DensityPager::pin(int32_t cx, int32_t cy, int32_t cz) {
    return inGrid(cx, cy, cz) && m_arena.pin(macroIndex(cx, cy, cz));
}

bool DensityPager::unpin(int32_t cx, int32_t cy, int32_t cz) {
    return inGrid(cx, cy, cz) && m_arena.unpin(macroIndex(cx, cy, cz));
}

void DensityPager::resetResidency() {
    // The in-flight encode is abandoned rather than driven to completion: its
    // source slots are about to be declared free and the chunks they name are
    // about to stop existing, so finishing it would file bytes under indices
    // nothing will ever ask for again. finishEncode(false) leaves the arena
    // consistent, and reset() below discards the arena anyway.
    if (encodeInFlight()) { m_encoder.finish(); finishEncode(false); }

    m_arena.reset();
    // m_slotPages is deliberately untouched -- see the header. The announcement
    // debts ARE cleared, because they are about occupancies and every occupancy
    // has just ended; a debt surviving a world wipe would announce a chunk of a
    // world that no longer exists.
    std::fill(m_slotOwesAnnounce.begin(), m_slotOwesAnnounce.end(), (uint8_t)0);
}

void DensityPager::notePageVisibility(const uint32_t* packedIds, uint32_t count) {
    for (uint32_t& n : m_visibleByLod) n = 0;

    // ⚠️ CLEARED UNCONDITIONALLY, INCLUDING ON A NULL READBACK. The pending set
    // is "what THIS frame wants and does not have", so carrying the previous
    // frame's answer past a frame that reported nothing would have the pager
    // faulting in a view the camera has already left. See the header.
    m_visibleWanted.clear();

    // The frame's requests kept verbatim, for the diagnostic dump. Cleared with
    // the rest above, so "nothing was reported" and "the last report is stale"
    // cannot be confused.
    m_lastVisiblePacked.assign(packedIds, packedIds + (packedIds ? count : 0u));

    if (!packedIds) return;

    const uint32_t gridCells = m_gridX * m_gridY * m_gridZ;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t packed = packedIds[i];

        // The shader's "no chunk here" -- sky, or geometry outside the voxel
        // grid. Asked through core::pageIdIsValid() rather than as a compare
        // against the sentinel: the cascade nibble is what carries the answer
        // now, and an open-coded compare is correct only for the sentinels that
        // exist when it is written. Same discipline as svoPageIsResident().
        if (!core::pageIdIsValid(packed)) continue;

        const uint32_t macroIdx = core::pageIdChunk(packed);
        const uint32_t lod = core::pageIdLod(packed);
        if (lod < SVO_MAX_LODS) ++m_visibleByLod[lod];

        // ══ THE CASCADE IS NOW ACTED ON, AND IT HAD TO BE ═══════════════════
        //
        // This used to feed every entry to the arena, with a note saying the
        // cascade was recorded and not yet used -- true while one 32^3 page
        // served all three cascades, because "chunk 4,102 wants LOD1" then named
        // the same slot as "chunk 4,102 wants LOD0".
        //
        // Under the uniform-page migration it is false, and believing it is
        // actively wrong rather than merely wasteful: a coarse entry now carries
        // a GROUP index (see pageid_feedback.hlsl), which this arena cannot tell
        // from a macro index. Group 5 of LOD2 would refresh CHUNK 5 -- a chunk
        // somewhere else entirely, held resident and protected by the working
        // set lock because something far away was on screen.
        //
        // Restricting to the fine cascade loses no signal. A pixel drawn at LOD1
        // or LOD2 comes from a coarse page and needs no fine density resident at
        // all, so the chunks such an entry named were never ones this arena had
        // to keep.
        //
        // ⚠️ THE TEST IS ON THE PAGER'S KEYING, NOT ON THE ENTRY. With the
        // coarse cascades dormant the shader emits a macro index at every
        // cascade and the historical behaviour is restored exactly -- which is
        // what m_coarseKeyed being false means and is its default.
        if (lod != 0 && m_coarseKeyed) continue;

        // The bound test also covers a readback that arrived from a frame
        // recorded against a DIFFERENT world, which is what a scene load looks
        // like from here: the ring still holds two frames of the old grid's
        // indices, and the biggest of them can name a cell this world does not
        // have.
        if (macroIdx >= gridCells) continue;

        m_arena.noteVisible(macroIdx);

        // The same report to the ledger. The coordinator ranks by visibility, so
        // a ledger that never hears this sees an entirely invisible world and
        // falls back to evicting by rotation alone -- which is not wrong, but is
        // the near field and the horizon treated as equals.
        m_residencyPolicy.noteVisible(macroIdx);

        // ...AND THE ASKING HALF. noteVisible() above ranks a chunk the arena is
        // already holding; this is what gets one that it is not. Under shift 23
        // nothing else fills L1 by distance, so a chunk on screen with no slot
        // stays invisible until this asks for it.
        //
        // The resident test is here rather than in the service tick so the
        // pending count reads as "how much of the screen is missing" rather than
        // as "how many ids the readback carried".
        if (m_visibility.enabled && !m_arena.isResident(macroIdx)) {
            m_visibleWanted.push_back(macroIdx);
        }
    }
}

// ===========================================================================
// HANDING THE SCREEN'S REQUESTS TO THE STREAMER
//
// Read the contract on takeVisibilityRequests() before changing this. In one
// line: this class knows WHICH chunks the frame wanted and must not be the
// thing that faults them in, because a fourth stream driving the CSG
// evaluator's single scratch buffers is an illegal address waiting for a scene
// big enough to reach it.
//
// No order is imposed. There is nothing here to order BY -- the pager has no
// camera, and the readback has already thrown away everything except which
// chunks put a pixel somewhere. Ordering by distance would mean handing this
// class a viewer position, which is the coupling the feedback design exists to
// avoid.
// ===========================================================================
uint32_t DensityPager::takeVisibilityRequests(std::vector<uint32_t>& outMacroIdx, uint32_t max) {
    outMacroIdx.clear();
    if (!m_visibility.enabled || m_visibleWanted.empty() || max == 0) return 0;

    const uint32_t take = std::min<uint32_t>(
        std::min<uint32_t>(max, m_visibility.maxRequestsPerTick),
        static_cast<uint32_t>(m_visibleWanted.size()));

    outMacroIdx.assign(m_visibleWanted.begin(), m_visibleWanted.begin() + take);
    m_visibleWanted.erase(m_visibleWanted.begin(), m_visibleWanted.begin() + take);

    m_stats.visibilityRequests += take;
    return take;
}

void DensityPager::markWritten(int32_t cx, int32_t cy, int32_t cz, WriteSource source) {
    if (!inGrid(cx, cy, cz)) return;

    // A Procedural tag is a PROMISE that the write can be rebuilt, and the only
    // thing that can keep it is the regenerator. With none installed the promise
    // is unbacked, so it is not believed -- the write is treated as user data and
    // the chunk is encoded before it is ever evicted. Silently downgrading the
    // safety in that situation is how a caller wires the tags first, the
    // regenerator later, and loses a world in between.
    if (source == WriteSource::Procedural && !allowsDiscard()) {
        source = WriteSource::UserEdit;
    }

    m_arena.markWritten(macroIndex(cx, cy, cz), source);
}


// ── Encoding ────────────────────────────────────────────────────────────────

// ===========================================================================
// ONE ENCODE, UP TO 64 CHUNKS
//
// The batch arrives already grouped by sector and by class, and already sorted
// -- DensityArena::collectSectorEncodeCandidates() does all three, and the sort
// is a correctness requirement rather than a tidiness (see its comment). What is
// left here is: claim each chunk in the arena, build the occupancy word, hand the
// pages to the encoder, and remember one GENERATION PER CHUNK so that an edit
// landing mid-flight leaves that chunk dirty and its siblings clean.
// ===========================================================================
bool DensityPager::beginEncodeAsync(const std::vector<uint32_t>& batch, uint32_t sectorKey,
                                    WriteSource cls, CUstream stream) {
    if (encodeInFlight() || batch.empty()) return false;   // one at a time (R4)
    if (sectorKey == kInvalidSector) return false;

    SectorEncodeRequest request;
    request.poolBase    = m_svo->getVoxelPool(0);
    request.lod         = sectorKeyLod(sectorKey);
    request.sectorIndex = sectorKeyIndex(sectorKey);
    request.cls = (cls == WriteSource::UserEdit) ? BitstreamClass::Durable
                                                 : BitstreamClass::Voxelized;

    m_encoding.clear();

    for (const uint32_t macroIdx : batch) {
        const uint32_t slot = m_arena.slotOf(macroIdx);
        if (slot == kInvalidSlot) continue;

        const uint32_t bit = slotOfChunk(macroIdx);
        if (bit >= kPagesPerSector) continue;

        uint64_t generation = 0;
        if (!m_arena.beginEncode(macroIdx, generation)) continue;

        request.pageIndices.push_back(m_slotPages[slot]);
        request.occupancy |= (1ull << bit);
        m_encoding.push_back(EncodedChunk{ macroIdx, generation });
    }

    if (m_encoding.empty()) return false;

    m_encodingSectorKey = sectorKey;
    m_encodingClass = request.cls;

    if (!m_encoder.begin(request, stream)) {
        // Everything claimed above has to be released, or those slots stay in
        // SlotState::Encoding forever -- which is not an evictable state, so the
        // arena would quietly shrink by the size of the batch.
        finishEncode(false);
        return false;
    }

    ++m_stats.sectorEncodes;
    m_stats.sectorChunks += m_encoding.size();
    return true;
}

void DensityPager::pollEncode() {
    if (!encodeInFlight()) return;

    const SectorEncoder::Poll state = m_encoder.poll();
    if (state == SectorEncoder::Poll::Running) return;   // cost so far: one query

    if (state == SectorEncoder::Poll::Completed) {
        storeEncoded(m_encoder.container(), m_encoder.containerBytes());
        m_encoder.finish();
        finishEncode(true);
        return;
    }

    m_encoder.finish();
    finishEncode(false);
}

// ═══ THE BYTES HAVE LANDED, AND THE CLASS DECIDES WHICH TIER ══════════════════
//
//   Durable    irreproducible AND the save. The waterfall writes it through to
//              disk and pins the packet, per chunk, which is right for a stroke.
//   Voxelized  irreproducible AND bulk. The L2 sector tier holds the whole 4x4x4
//              container under one key, at whichever cascade it came from.
//
// The class was decided when the batch was seeded and is carried on the request,
// not re-asked of the arena here. It was re-asked in shift 21 -- safe then,
// because `edited` is sticky and Encoding is not an evictable state -- and it
// stops being answerable for a BATCH, where the honest question is "what class
// was this batch collected under" and the arena no longer knows.
void DensityPager::storeEncoded(const uint8_t* bytes, uint32_t byteCount) {
    if (!bytes || byteCount == 0) return;

    if (m_encodingClass == BitstreamClass::Voxelized) {
        if (!m_sectorStore) {
            LOG_ERROR("[DensityPager] A voxelized sector was encoded with no sector store "
                      "attached; {} bytes of density nothing can rebuild are being dropped.",
                      byteCount);
            return;
        }
        m_sectorStore->putSector(sectorKeyLod(m_encodingSectorKey),
                                 sectorKeyIndex(m_encodingSectorKey),
                                 bytes, byteCount, BitstreamClass::Voxelized);
        return;
    }

    // ── The sculpt path: still one chunk, one container, one key ─────────────
    //
    // ⚠️ AND IT IS SPLIT BACK APART RATHER THAN STORED AS A SECTOR. The durable
    // tier is `WaterfallBitstreamStore`, which is keyed by MACRO INDEX and splices
    // into disk-backed packets of its own -- handing it a 64-chunk container under
    // a sector key would file the whole batch under one chunk's index and lose 63.
    // extractChunk() is the same host-side operation the waterfall store already
    // performs in the other direction, so this costs a memcpy per chunk and no
    // decode at all.
    for (const EncodedChunk& chunk : m_encoding) {
        const uint32_t slot = slotOfChunk(chunk.macroIdx);
        std::vector<uint8_t> single;
        if (compute::streaming::extractChunk(bytes, byteCount, slot, single)
            != compute::streaming::ContainerStatus::Ok) {
            LOG_ERROR("[DensityPager] Could not lift chunk {} (slot {}) out of its sector "
                      "container; that chunk's edit is not being stored.", chunk.macroIdx, slot);
            continue;
        }

        // Retagged to slot 0 so the container is a self-consistent one-chunk
        // stream, which is what the chunk-keyed tiers and decodeInto() expect.
        std::vector<uint8_t> retagged;
        if (compute::streaming::retagSingleChunk(single.data(), single.size(), 0, retagged)
            == compute::streaming::ContainerStatus::Ok) {
            single.swap(retagged);
        }

        m_store->put(chunk.macroIdx, single.data(), single.size(), BitstreamClass::Durable);

        // The stored sector, if any, now holds a version of this chunk from
        // BEFORE the stroke. Dropped rather than merely outranked by the read
        // order -- see makeResident()'s fill order and §0.12.9.
        if (m_sectorStore) m_sectorStore->erasePage(0, chunk.macroIdx);
    }
}

void DensityPager::finishEncode(bool ok) {
    if (m_encoding.empty()) return;

    // The arena compares the generation the encode CAPTURED against each chunk's
    // current one, so an edit that landed while this was in flight leaves THAT
    // chunk dirty while its siblings go clean -- which is the case a per-batch
    // flag would get wrong, and the case that loses a brush stroke.
    for (const EncodedChunk& chunk : m_encoding) {
        m_arena.endEncode(chunk.macroIdx, chunk.generation, ok);
    }

    if (ok) m_stats.encodes += m_encoding.size();
    else    m_stats.encodeFailures += m_encoding.size();

    // The sector tier's bytes are NOT added here. It stores into the same
    // BitstreamArena the tiered store's warm side points at, so they are already
    // in this figure -- adding them again would double-count the exact population
    // the number exists to report.
    m_stats.storedBytes = m_store->totalBytes();

    m_encoding.clear();
    m_encodingSectorKey = kInvalidSector;
}

void DensityPager::update(CUstream stream, bool underPressure) {
    if (!m_cuda) return;

    // Poll first: finishing the encode in flight is what frees a slot for the
    // work this tick is about to ask for.
    pollEncode();

    m_arena.tick();

    // PHASE 1 opens on the ledger too: every page becomes a garbage candidate
    // again, which is pillar 2 and is O(1).
    m_residencyPolicy.beginFrame();

    if (encodeInFlight()) return;   // one encode at a time (R4)

    // ── The sector batch ─────────────────────────────────────────────────────
    //
    // The arena is key-agnostic and has no grid, so it is handed the mapping
    // rather than deriving it. LOD0 only: the coarse cascades have no background
    // banking because they have no edit path -- see encodeSectorNow().
    uint32_t sectorKey = kInvalidSector;
    WriteSource cls = WriteSource::Voxelized;
    m_arena.collectSectorEncodeCandidates(
        underPressure,
        [this](uint32_t macroIdx) { return sectorKeyOfChunk(macroIdx); },
        sectorKey, cls, m_encodeCandidates);

    if (!m_encodeCandidates.empty()) {
        beginEncodeAsync(m_encodeCandidates, sectorKey, cls, stream);
    }
}

// ===========================================================================
// ONE SECTOR, ANY CASCADE, DRIVEN TO COMPLETION
//
// The coarse cascades' only producer. See the header on why this is public and
// why it blocks: a coarse page is written once, by the voxelize pass, and giving
// CoarsePager a second three-state encode machine to serve a producer that runs
// once would be more machinery than the thing it drives.
// ===========================================================================
bool DensityPager::encodeSectorNow(const SectorEncodeRequest& request, CUstream stream,
                                   SectorBitstreamStore* destination) {
    SectorBitstreamStore* store = destination ? destination : m_sectorStore;
    if (!m_cuda || !store) return false;

    // Whatever the background path has in flight finishes first. The encoder is
    // single-flight (design.md R4) and this call is not allowed to abandon
    // somebody else's batch -- those chunks are claimed in the arena and would be
    // left in SlotState::Encoding, which is not evictable.
    while (encodeInFlight()) {
        const SectorEncoder::Poll state = m_encoder.drain();
        if (state == SectorEncoder::Poll::Completed) {
            storeEncoded(m_encoder.container(), m_encoder.containerBytes());
            m_encoder.finish();
            finishEncode(true);
        } else {
            m_encoder.finish();
            finishEncode(false);
        }
    }

    if (!m_encoder.begin(request, stream)) return false;

    const SectorEncoder::Poll state = m_encoder.drain();
    if (state != SectorEncoder::Poll::Completed) {
        m_encoder.finish();
        ++m_stats.encodeFailures;
        return false;
    }

    const bool stored = store->putSector(request.lod, request.sectorIndex,
                                                 m_encoder.container(),
                                                 m_encoder.containerBytes(),
                                                 request.cls);
    m_encoder.finish();

    if (stored) {
        ++m_stats.sectorEncodes;
        m_stats.sectorChunks += request.pageIndices.size();
        m_stats.encodes += request.pageIndices.size();
    } else {
        ++m_stats.encodeFailures;
    }
    return stored;
}

// ===========================================================================
// ENCODE UNTIL SOMETHING IS EVICTABLE
//
// The blocking half of forced residency. Distinct from flushAllDirty() in what
// it is for and therefore in when it stops: that one is a save and must encode
// EVERYTHING; this one only needs the arena to be able to serve one more
// acquire, so it stops at the first slot it frees.
//
// Stopping early matters. A brush over a large footprint calls this once per
// chunk it cannot fit, and encoding the whole resident set on the first call
// would turn one stall into the longest one available.
//
// It blocks, and the caller knows it: this runs on the edit path, where the
// developer chose a micro-stutter over a half-applied edit.
// ===========================================================================
void DensityPager::flushDirtyForSpace(CUstream stream) {
    if (!m_cuda) return;

    // Whatever is mid-flight finishes first -- it may be the very encode that
    // makes its slots clean, in which case nothing else has to be started.
    drainEncode(stream);
    if (m_arena.hasEvictableSlot()) return;

    // ══ AND IT NOW FREES UP TO 64 SLOTS PER STALL, NOT ONE ═══════════════════
    //
    // This is the path the VOXELIZE PASS spends nearly all its time on: L1 is
    // full of dirty voxelized chunks, none of which may be discarded, so every
    // acquire lands here. At one chunk per encode that is one synchronous encode
    // per chunk written -- the pass would run at the encoder's latency, forever.
    // Batched, one stall banks a whole sector, and because the pass writes in
    // sector order the sector it banks is the one that has just been completed.
    //
    // Still stops at the FIRST batch, deliberately: the caller wants a slot, not
    // a clean arena. flushAllDirty() is the one that must encode everything.
    for (uint32_t attempt = 0; attempt < kPagesPerSector; ++attempt) {
        uint32_t sectorKey = kInvalidSector;
        WriteSource cls = WriteSource::Voxelized;
        m_arena.collectSectorEncodeCandidates(
            /*underPressure*/ true,
            [this](uint32_t macroIdx) { return sectorKeyOfChunk(macroIdx); },
            sectorKey, cls, m_encodeCandidates);

        if (m_encodeCandidates.empty()) return;   // everything left is pinned
        if (!beginEncodeAsync(m_encodeCandidates, sectorKey, cls, stream)) return;

        drainEncode(stream);

        if (m_arena.hasEvictableSlot()) return;
    }
}

// Drives whatever is in flight to completion, blocking. The one place the two
// synchronous paths below share, because getting the finish/store/finishEncode
// order wrong in one of them leaves slots stuck in SlotState::Encoding.
void DensityPager::drainEncode(CUstream stream) {
    (void)stream;
    while (encodeInFlight()) {
        const SectorEncoder::Poll state = m_encoder.drain();
        if (state == SectorEncoder::Poll::Completed) {
            storeEncoded(m_encoder.container(), m_encoder.containerBytes());
            m_encoder.finish();
            finishEncode(true);
        } else {
            m_encoder.finish();
            finishEncode(false);
        }
    }
}

void DensityPager::flushAllDirty(CUstream stream) {
    if (!m_cuda) return;

    // THE ONE PLACE THAT IS ALLOWED TO BLOCK, and it is not on a tick: this is a
    // save or a teardown. Quitting with density still only in the arena loses it
    // outright, so here correctness beats latency and the encodes are driven to
    // completion with a stream synchronise between the hops.
    //
    // ONE PASS over the resident set, deliberately. "Loop until nothing is
    // dirty" is wrong twice: a chunk that cannot be encoded stays dirty forever
    // and spins, and there is no concurrent writer that could dirty a chunk
    // behind this pass -- the whole layer is driven from one tick.
    //
    // Also ignores maxEncodesPerTick, which exists to bound FRAME time.

    // Whatever was mid-flight finishes first; its slots and the encoder are
    // needed below.
    drainEncode(stream);

    uint32_t failed = 0, skippedPinned = 0;

    // ══ SECTOR BY SECTOR, AND BOUNDED BY THE ARENA RATHER THAN BY A LOOP ══════
    //
    // collectSectorEncodeCandidates() returns a batch and the batch goes clean, so
    // each pass strictly shrinks the encode index -- which is what makes "until
    // there is nothing left" terminate here where the old comment said it could
    // not. The bound is still explicit: a chunk whose encode FAILS stays dirty and
    // would otherwise be re-collected forever, so the loop can run at most once
    // per slot and then gives up and says so.
    for (uint32_t pass = 0; pass <= m_arena.config().slotCount; ++pass) {
        uint32_t sectorKey = kInvalidSector;
        WriteSource cls = WriteSource::Voxelized;
        m_arena.collectSectorEncodeCandidates(
            /*underPressure*/ true,
            [this](uint32_t macroIdx) { return sectorKeyOfChunk(macroIdx); },
            sectorKey, cls, m_encodeCandidates);

        if (m_encodeCandidates.empty()) break;

        if (!beginEncodeAsync(m_encodeCandidates, sectorKey, cls, stream)) {
            failed += static_cast<uint32_t>(m_encodeCandidates.size());
            break;
        }

        // Drive this one to completion before starting the next: the encoder is
        // not reentrant, so they cannot overlap anyway.
        drainEncode(stream);

        for (const uint32_t macroIdx : m_encodeCandidates) {
            if (m_arena.isDirty(macroIdx)) { ++failed; }
        }
        if (failed) break;   // it will only be re-collected; do not spin on it
    }

    // Pinned chunks are never forced -- something is reading that page right now
    // -- so they are counted rather than encoded, exactly as before.
    std::vector<uint32_t> resident;
    m_arena.collectResident(resident);
    for (const uint32_t macroIdx : resident) {
        if (m_arena.isDirty(macroIdx) && m_arena.isIrreproducible(macroIdx)
            && m_arena.pinCount(macroIdx) > 0) {
            ++skippedPinned;
        }
    }

    if (failed || skippedPinned) {
        LOG_ERROR("[DensityPager] flushAllDirty left density unsaved: {} chunk(s) failed to "
                  "encode, {} still pinned. With the bitstream as the save format that is "
                  "lost work, not a stale cache.", failed, skippedPinned);
    }
}

} // namespace compute::svo
