#include "compute/svo/densityPager.h"

#include "core/logger.h"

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

    CUDA_CHECK(cuMemAlloc(&m_dPageIndex, sizeof(uint32_t)));

    LOG_INFO("[DensityPager] Ready: {} arena slots ({:.1f} MiB of density), "
             "debounce {} ticks, {} encode(s)/tick.",
             m_arena.config().slotCount,
             m_arena.arenaBytes() / (1024.0 * 1024.0),
             m_arena.config().encodeDebounceTicks,
             m_arena.config().maxEncodesPerTick);
    return true;
}

void DensityPager::destroy() {
    if (m_dPageIndex) { cuMemFree(m_dPageIndex); m_dPageIndex = 0; }
    if (m_dBitstream) { cuMemFree(m_dBitstream); m_dBitstream = 0; }
    m_bitstreamCapacity = 0;

    m_encoder.destroy();
    m_decoder.destroy();
    m_arena.reset();
    m_slotPages.clear();
    m_ownedStore.clear();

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
                                           uint32_t& outPageIndex, CUstream stream) {
    outPageIndex = UINT32_MAX;
    if (!m_cuda || !inGrid(cx, cy, cz)) return ResidencyStatus::Invalid;

    const uint32_t macroIdx = macroIndex(cx, cy, cz);

    uint32_t slot = 0, evictedMacro = UINT32_MAX;
    const AcquireStatus acquired = m_arena.acquire(macroIdx, slot, evictedMacro);

    if (acquired == AcquireStatus::Full) {
        // Everything is pinned, encoding, or dirty. The caller drains encodes and
        // retries; forcing it would either race a transfer or destroy the only
        // copy of somebody's density.
        ++m_stats.arenaFull;
        return ResidencyStatus::ArenaFull;
    }

    outPageIndex = m_slotPages[slot];

    if (acquired == AcquireStatus::AlreadyResident) {
        return ResidencyStatus::AlreadyResident;
    }

    // A victim was displaced. It was clean -- the arena refuses to evict anything
    // else -- so its bitstream is already in the store and the page it was using
    // now belongs to the newcomer. Point the table at COMPRESSED rather than
    // EMPTY: the chunk still HAS density, it is merely elsewhere, and EMPTY would
    // tell every later pass there was never anything there.
    if (evictedMacro != UINT32_MAX) {
        int32_t ex = 0, ey = 0, ez = 0;
        macroToCoord(evictedMacro, ex, ey, ez);
        m_svo->markPageCompressed(ex, ey, ez);
        ++m_stats.evictions;
    }

    // The decoder writes only what it reconstructs -- air is absence, not a
    // write -- so the page must be zero first or it keeps the previous
    // occupant's density wherever this chunk is empty.
    CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)outPageIndex * SVO_PAGE_VOXELS;
    CUDA_CHECK(cuMemsetD8Async(page0, 0, SVO_PAGE_VOXELS, stream));

    const bool decoded = decodeInto(macroIdx, outPageIndex, stream);

    // Publish the page AFTER the fill is queued, on the same stream, so anything
    // ordered behind this sees a table and a page that agree.
    m_svo->setPageIndexForChunk(cx, cy, cz, outPageIndex);
    m_svo->flushTableToGPU(stream);

    if (decoded) { ++m_stats.decodes; return ResidencyStatus::Decoded; }
    ++m_stats.clears;
    return ResidencyStatus::Cleared;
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
    return true;
}

// ── Pins and writes ─────────────────────────────────────────────────────────

bool DensityPager::pin(int32_t cx, int32_t cy, int32_t cz) {
    return inGrid(cx, cy, cz) && m_arena.pin(macroIndex(cx, cy, cz));
}

bool DensityPager::unpin(int32_t cx, int32_t cy, int32_t cz) {
    return inGrid(cx, cy, cz) && m_arena.unpin(macroIndex(cx, cy, cz));
}

void DensityPager::markWritten(int32_t cx, int32_t cy, int32_t cz) {
    if (inGrid(cx, cy, cz)) m_arena.markWritten(macroIndex(cx, cy, cz));
}

// ── Encoding ────────────────────────────────────────────────────────────────

bool DensityPager::encodeChunk(uint32_t macroIdx, CUstream stream) {
    const uint32_t slot = m_arena.slotOf(macroIdx);
    if (slot == kInvalidSlot) return false;

    uint64_t generation = 0;
    if (!m_arena.beginEncode(macroIdx, generation)) return false;

    const uint32_t pageIndex = m_slotPages[slot];
    const CUdeviceptr page0 = m_svo->getVoxelPool(0) + (size_t)pageIndex * SVO_PAGE_VOXELS;

    bool ok = m_encoder.encodeVolumetric(page0, 1, stream);
    if (ok) {
        // Overflow means the encode was LOSSY, and a lossy save is worse than no
        // save: it would be stored, look successful, and quietly differ from what
        // the user made. Refuse it and leave the chunk dirty.
        if (m_encoder.getSeedOverflowCount(1) != 0 ||
            m_encoder.getPayloadOverflowCount(1) != 0 ||
            m_encoder.getVolumeOverflowCount(1) != 0) {
            LOG_ERROR("[DensityPager] Chunk {} overflowed the encoder's scratch; refusing to "
                      "store a lossy bitstream.", macroIdx);
            ok = false;
        }
    }

    if (ok) {
        const uint32_t bytes = m_encoder.getCompressedSizeBytes();
        if (bytes == 0) {
            ok = false;
        } else {
            m_encodeScratch.resize(bytes);
            m_encoder.copyBitstreamToHost(m_encodeScratch.data(), bytes);
            m_store->put(macroIdx, m_encodeScratch.data(), bytes);
        }
    }

    // Reported whatever happened. On failure the arena leaves the chunk dirty,
    // which keeps it un-evictable -- a failed encode costs a retry, and
    // pretending it worked costs the data.
    m_arena.endEncode(macroIdx, generation, ok);

    if (ok) { ++m_stats.encodes; }
    else    { ++m_stats.encodeFailures; }
    m_stats.storedBytes = m_store->totalBytes();
    return ok;
}

void DensityPager::update(CUstream stream, bool underPressure) {
    if (!m_cuda) return;

    m_arena.tick();
    m_arena.collectEncodeCandidates(underPressure, m_encodeCandidates);
    for (const uint32_t macroIdx : m_encodeCandidates) {
        encodeChunk(macroIdx, stream);
    }
}

void DensityPager::flushAllDirty(CUstream stream) {
    if (!m_cuda) return;

    // ONE pass, deliberately. The tempting shape here is "loop until nothing is
    // dirty", and it is wrong twice over: a chunk that cannot be encoded stays
    // dirty forever and spins the loop, and there is no concurrent writer that
    // could dirty a chunk behind this pass -- the whole layer is driven from one
    // tick. So a single sweep encodes everything that can be encoded, and
    // anything left dirty is reported rather than retried into a hang.
    //
    // ignores maxEncodesPerTick: this is a save or a teardown, not a frame, and
    // the budget exists to bound frame time.
    std::vector<uint32_t> resident;
    m_arena.collectResident(resident);

    uint32_t failed = 0, skippedPinned = 0;
    for (const uint32_t macroIdx : resident) {
        if (!m_arena.isDirty(macroIdx)) continue;
        if (m_arena.pinCount(macroIdx) > 0) { ++skippedPinned; continue; }
        if (!encodeChunk(macroIdx, stream)) ++failed;   // encodeChunk already reported it
    }

    if (failed || skippedPinned) {
        LOG_ERROR("[DensityPager] flushAllDirty left density unsaved: {} chunk(s) failed to "
                  "encode, {} still pinned. With the bitstream as the save format that is "
                  "lost work, not a stale cache.", failed, skippedPinned);
    }
}

} // namespace compute::svo
