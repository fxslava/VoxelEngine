#include "compute/svo/densityPager.h"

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

    // One encode at a time, one chunk per encode: see the header on why this is
    // correct-but-temporary. The encoder is sized accordingly.
    if (!m_encoder.initialize(cuda, 1)) {
        LOG_ERROR("[DensityPager] VoxelEncoder init failed");
        return false;
    }
    if (!m_decoder.initialize(cuda)) {
        LOG_ERROR("[DensityPager] VoxelDecoder init failed");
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

    CUDA_CHECK(cuMemAlloc(&m_dPageIndex, sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dMipChunk, sizeof(RockChunkParams)));

    // Pinned, because a device-to-host copy into pageable memory is staged
    // through a driver bounce buffer and is not really asynchronous -- which
    // would put back exactly the stall the two-hop readback removes.
    //
    // The payload buffer is sized for the codec's worst case: a chunk that does
    // not compress at all still fits in one container, and a bitstream larger
    // than this is a bug rather than a big chunk. Sizing it to the OBSERVED size
    // instead would mean reallocating pinned memory mid-tick, which is a
    // synchronising driver call in disguise.
    m_pinnedPayloadCapacity = sizeof(VoxelBitstreamHeader) + sizeof(VoxelChunkTOCEntry)
                            + (size_t)SVO_PAGE_VOXELS * sizeof(uint16_t);
    CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedHeader), sizeof(VoxelBitstreamHeader)));
    CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedCounters), 3 * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedPayload), m_pinnedPayloadCapacity));
    CUDA_CHECK(cuEventCreate(&m_encode.event, CU_EVENT_DISABLE_TIMING));

    LOG_INFO("[DensityPager] Ready: {} arena slots ({:.1f} MiB of density), "
             "debounce {} ticks, {} encode(s)/tick.",
             m_arena.config().slotCount,
             m_arena.arenaBytes() / (1024.0 * 1024.0),
             m_arena.config().encodeDebounceTicks,
             m_arena.config().maxEncodesPerTick);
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
        while (m_encode.stage != EncodeStage::Idle) {
            cuStreamSynchronize(m_encode.stream ? m_encode.stream : m_cuda->getMainStream());
            pollEncode();
        }
        CUDA_CHECK(cuCtxSynchronize());
    }

    if (m_encode.event) { cuEventDestroy(m_encode.event); m_encode.event = nullptr; }
    m_encode = EncodeInFlight{};

    if (m_pinnedHeader)   { cuMemFreeHost(m_pinnedHeader);   m_pinnedHeader = nullptr; }
    if (m_pinnedCounters) { cuMemFreeHost(m_pinnedCounters); m_pinnedCounters = nullptr; }
    if (m_pinnedPayload)  { cuMemFreeHost(m_pinnedPayload);  m_pinnedPayload = nullptr; }
    m_pinnedPayloadCapacity = 0;

    if (m_dPageIndex) { cuMemFree(m_dPageIndex); m_dPageIndex = 0; }
    if (m_dMipChunk)  { cuMemFree(m_dMipChunk);  m_dMipChunk  = 0; }
    if (m_dBitstream) { cuMemFree(m_dBitstream); m_dBitstream = 0; }
    m_bitstreamCapacity = 0;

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

    const bool decoded = decodeInto(macroIdx, outPageIndex, stream);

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
        if (regenerated && m_arena.config().bankProceduralBitstreams) {
            m_arena.markWritten(macroIdx, WriteSource::Procedural);
        }
    }

    // ══ RESIDENCY IS NOT BAKEABILITY ═════════════════════════════════════════
    //
    // Read the OLD state before the table is overwritten. A chunk arriving over
    // COMPRESSED is coming home -- §0.9.4 -- and owes nothing to anybody
    // whatever the purpose was; only a chunk that genuinely gained density can
    // owe an announcement, so only that one is worth remembering.
    //
    // The flag is re-decided here and nowhere else, which is correct because
    // this branch is exactly "the slot's occupant changed": AcquireStatus::
    // Acquired is the one status that means a new chunk moved in.
    const uint32_t* table = m_svo->getHostPageTable();
    const bool gainedDensity = !table || table[macroIdx] != SVO_PAGE_COMPRESSED;
    const bool announceNow   = gainedDensity && purpose == ResidencyPurpose::Requested;

    m_slotOwesAnnounce[slot] = (gainedDensity && !announceNow) ? 1u : 0u;
    if (m_slotOwesAnnounce[slot]) ++m_stats.boundarySampleFaults;

    // Publish the page AFTER the fill is queued, on the same stream, so anything
    // ordered behind this sees a table and a page that agree.
    m_svo->setPageIndexForChunk(cx, cy, cz, outPageIndex, announceNow);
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

    if (m_bitstreamCapacity < blob->size()) {
        if (m_dBitstream) cuMemFree(m_dBitstream);
        CUDA_CHECK(cuMemAlloc(&m_dBitstream, blob->size()));
        m_bitstreamCapacity = blob->size();
    }
    CUDA_CHECK(cuMemcpyHtoDAsync(m_dBitstream, blob->data(), blob->size(), stream));
    CUDA_CHECK(cuMemcpyHtoDAsync(m_dPageIndex, &pageIndex, sizeof(uint32_t), stream));

    // The whole pool as the base, and one page index: the decoder scatters chunk
    // 0 of the container into exactly that page. This is what the page
    // indirection added in e52ab5e exists for.
    m_decoder.decodeBatchAsync(m_dBitstream, m_svo->getVoxelPool(0), 1, m_dPageIndex, stream);

    // The decoder reconstructs 32^3 and nothing else, so LOD1 and LOD2 for this
    // page still hold whatever the LAST chunk to occupy the slot left there.
    // Without this the chunk is correct up close and wrong at distance -- and
    // wrong in a way that reads as a mesher or LOD-selection bug, because the
    // near view it is compared against is right.
    regenerateMips(macroIdx, pageIndex, stream);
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
    const uint32_t gridX = m_svo->getGridX(), gridZ = m_svo->getGridZ();
    const uint32_t cy = macroIdx / (gridX * gridZ);
    const uint32_t rem = macroIdx % (gridX * gridZ);

    const RockChunkParams params{
        static_cast<uint16_t>(rem % gridX),
        static_cast<uint16_t>(cy),
        static_cast<uint16_t>(rem / gridX),
        0u, pageIndex, 0u
    };
    CUDA_CHECK(cuMemcpyHtoDAsync(m_dMipChunk, &params, sizeof(RockChunkParams), stream));

    // LOD0 (32) -> LOD1 (16), then LOD1 -> LOD2 (8). Block sizes are the ones
    // RockModifierSystem::regenerateMips uses: the kernel indexes a 3D thread
    // grid and loops internally, so they are chosen to stay inside the
    // 1024-thread limit rather than to match the target dimension.
    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        1, 1, 1,  16, 8, 8,  stream,
        m_dMipChunk, 1u, m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u);

    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        1, 1, 1,  8, 8, 8,  stream,
        m_dMipChunk, 1u, m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u);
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
    // source slot is about to be declared free and the chunk it names is about
    // to stop existing, so finishing it would file bytes under an index nothing
    // will ever ask for again. finishEncode(false) leaves the arena consistent,
    // and reset() below discards the arena anyway.
    if (m_encode.stage != EncodeStage::Idle) finishEncode(false);

    m_arena.reset();
    // m_slotPages is deliberately untouched -- see the header. The announcement
    // debts ARE cleared, because they are about occupancies and every occupancy
    // has just ended; a debt surviving a world wipe would announce a chunk of a
    // world that no longer exists.
    std::fill(m_slotOwesAnnounce.begin(), m_slotOwesAnnounce.end(), (uint8_t)0);
}

void DensityPager::notePageVisibility(const uint32_t* packedIds, uint32_t count) {
    for (uint32_t& n : m_visibleByLod) n = 0;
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
    }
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

bool DensityPager::beginEncodeAsync(uint32_t macroIdx, CUstream stream) {
    if (m_encode.stage != EncodeStage::Idle) return false;   // one at a time (R4)

    const uint32_t slot = m_arena.slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    uint64_t generation = 0;
    if (!m_arena.beginEncode(macroIdx, generation)) return false;

    const uint32_t pageIndex = m_slotPages[slot];
    const CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)pageIndex * SVO_PAGE_VOXELS;

    if (!m_encoder.encodeVolumetric(page0, 1, stream)) {
        m_arena.endEncode(macroIdx, generation, false);
        ++m_stats.encodeFailures;
        return false;
    }

    // Hop one, queued behind the encode on the same stream: the header sizes the
    // payload, and the counters say whether the payload is worth having.
    m_encoder.issueHeaderReadbackAsync(m_pinnedHeader, stream);
    m_encoder.issueOverflowReadbackAsync(&m_pinnedCounters[0], &m_pinnedCounters[1],
                                         &m_pinnedCounters[2], 1, stream);
    CUDA_CHECK(cuEventRecord(m_encode.event, stream));

    m_encode.stage      = EncodeStage::ReadingHeader;
    m_encode.macroIdx   = macroIdx;
    m_encode.generation = generation;
    m_encode.stream     = stream;
    return true;
}

void DensityPager::pollEncode() {
    if (m_encode.stage == EncodeStage::Idle) return;

    const CUresult ready = cuEventQuery(m_encode.event);
    if (ready == CUDA_ERROR_NOT_READY) return;     // still running; cost so far: one query
    if (ready != CUDA_SUCCESS) {
        LOG_ERROR("[DensityPager] Encode event query failed for chunk {}; abandoning the encode.",
                  m_encode.macroIdx);
        finishEncode(false);
        return;
    }

    if (m_encode.stage == EncodeStage::ReadingHeader) {
        // Overflow means the encode was LOSSY, and a lossy save is worse than no
        // save: it would be stored, look successful, and quietly differ from
        // what the user made.
        if (m_pinnedCounters[0] || m_pinnedCounters[1] || m_pinnedCounters[2]) {
            LOG_ERROR("[DensityPager] Chunk {} overflowed the encoder's scratch "
                      "(seed {}, payload {}, volume {}); refusing to store a lossy bitstream.",
                      m_encode.macroIdx, m_pinnedCounters[0], m_pinnedCounters[1],
                      m_pinnedCounters[2]);
            finishEncode(false);
            return;
        }

        const uint32_t bytes = m_pinnedHeader->totalSizeBytes;
        if (bytes == 0 || bytes > m_pinnedPayloadCapacity) {
            LOG_ERROR("[DensityPager] Chunk {} reported {} bytes, which is 0 or past the "
                      "{}-byte staging buffer.", m_encode.macroIdx, bytes, m_pinnedPayloadCapacity);
            finishEncode(false);
            return;
        }

        // Hop two.
        m_encode.payloadBytes = bytes;
        m_encoder.issueBitstreamReadbackAsync(m_pinnedPayload, bytes, m_encode.stream);
        CUDA_CHECK(cuEventRecord(m_encode.event, m_encode.stream));
        m_encode.stage = EncodeStage::ReadingPayload;
        return;
    }

    // ══ ReadingPayload: THE BYTES HAVE LANDED, AND THE CLASS DECIDES WHERE ═════
    //
    // Asked of the arena rather than remembered from beginEncodeAsync(), because
    // `edited` is STICKY for a slot's occupancy and the chunk cannot have left the
    // arena meanwhile -- Encoding is not an evictable state. So this is the same
    // answer it would have given two hops ago, read at the point it is used.
    //
    // Which way this goes is the difference between a save file and a cache:
    //
    //   Durable  irreproducible. The waterfall store writes it through to disk and
    //            pins the packet; a store that can forget it destroys user work.
    //   Warm     the evaluated CSG stack, which the scene already describes
    //            exactly. Held while there is room, dropped when there is not, and
    //            re-derived by the regenerator either way.
    //
    // A store that does not implement the four-argument put() gets the three-
    // argument one and keeps everything, which is safe and costs bytes -- see
    // bitstreamStore.h on why that is the right default for the seam.
    const bool edited = m_arena.isEdited(m_encode.macroIdx);
    const BitstreamClass cls = edited ? BitstreamClass::Durable : BitstreamClass::Warm;

    m_store->put(m_encode.macroIdx, m_pinnedPayload, m_encode.payloadBytes, cls);
    if (!edited) ++m_stats.warmBanked;

    finishEncode(true);
}

void DensityPager::finishEncode(bool ok) {
    if (m_encode.stage == EncodeStage::Idle) return;

    // The arena compares the generation the encode CAPTURED against the chunk's
    // current one, so an edit that landed while this was in flight leaves the
    // chunk dirty -- which is the case that would otherwise lose a brush stroke.
    m_arena.endEncode(m_encode.macroIdx, m_encode.generation, ok);

    if (ok) ++m_stats.encodes;
    else    ++m_stats.encodeFailures;
    m_stats.storedBytes = m_store->totalBytes();

    m_encode.stage        = EncodeStage::Idle;
    m_encode.macroIdx     = UINT32_MAX;
    m_encode.payloadBytes = 0;
    m_encode.stream       = nullptr;
}

void DensityPager::update(CUstream stream, bool underPressure) {
    if (!m_cuda) return;

    // Poll first: finishing the encode in flight is what frees a slot for the
    // work this tick is about to ask for.
    pollEncode();

    m_arena.tick();

    if (m_encode.stage != EncodeStage::Idle) return;   // one encode at a time (R4)

    m_arena.collectEncodeCandidates(underPressure, m_encodeCandidates);
    if (!m_encodeCandidates.empty()) {
        beginEncodeAsync(m_encodeCandidates.front(), stream);
    }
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
    // makes its slot clean, in which case nothing else has to be started.
    while (m_encode.stage != EncodeStage::Idle) {
        cuStreamSynchronize(m_encode.stream ? m_encode.stream : stream);
        pollEncode();
    }
    if (m_arena.hasEvictableSlot()) return;

    std::vector<uint32_t> resident;
    m_arena.collectResident(resident);

    for (const uint32_t macroIdx : resident) {
        if (!m_arena.isDirty(macroIdx)) continue;
        // Procedural density needs no encode to become evictable -- it is
        // already discardable, and hasEvictableSlot() above would have said so.
        // Reaching it here means every candidate is pinned, so encoding this
        // would buy nothing and cost the pipeline's most expensive stage.
        if (!m_arena.isEdited(macroIdx)) continue;
        if (m_arena.pinCount(macroIdx) > 0) continue;   // in use; never forced

        if (!beginEncodeAsync(macroIdx, stream)) continue;

        while (m_encode.stage != EncodeStage::Idle) {
            cuStreamSynchronize(stream);
            pollEncode();
        }

        // One is enough. The caller wants a slot, not a clean arena.
        if (m_arena.hasEvictableSlot()) return;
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

    // Whatever was mid-flight finishes first; its slot and the encoder are
    // needed below.
    while (m_encode.stage != EncodeStage::Idle) {
        cuStreamSynchronize(m_encode.stream ? m_encode.stream : stream);
        pollEncode();
    }

    std::vector<uint32_t> resident;
    m_arena.collectResident(resident);

    uint32_t failed = 0, skippedPinned = 0;
    for (const uint32_t macroIdx : resident) {
        if (!m_arena.isDirty(macroIdx)) continue;

        // THIS IS WHAT DECIDES THE SIZE OF THE SAVE FILE. flushAllDirty is the
        // save, and it now writes only what the user actually made: a chunk
        // holding nothing but the evaluated CSG stack is skipped, because the
        // scene file already describes it exactly and re-deriving it on load is
        // cheaper than storing 2.7 KiB per chunk of the world they flew over.
        if (!m_arena.isEdited(macroIdx)) continue;

        if (m_arena.pinCount(macroIdx) > 0) { ++skippedPinned; continue; }

        if (!beginEncodeAsync(macroIdx, stream)) { ++failed; continue; }

        // Drive this one to completion before starting the next: the encoder is
        // not reentrant, so they cannot overlap anyway.
        while (m_encode.stage != EncodeStage::Idle) {
            cuStreamSynchronize(stream);
            pollEncode();
        }
        if (m_arena.isDirty(macroIdx)) ++failed;
    }

    if (failed || skippedPinned) {
        LOG_ERROR("[DensityPager] flushAllDirty left density unsaved: {} chunk(s) failed to "
                  "encode, {} still pinned. With the bitstream as the save format that is "
                  "lost work, not a stale cache.", failed, skippedPinned);
    }
}

} // namespace compute::svo
