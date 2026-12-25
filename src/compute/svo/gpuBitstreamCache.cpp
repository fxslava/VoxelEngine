#include "compute/svo/gpuBitstreamCache.h"

#include "compute/svo/sectorSpace.h"   // sectorKeyIndex, for the debug snapshot only
#include "core/logger.h"
#include "core/profiler.h"

#include <algorithm>

namespace compute::svo {
    using compute::streaming::kInvalidToroidalSlot;
    using compute::streaming::ToroidalTable;
    using compute::streaming::toroidalCellKey;

    bool GpuBitstreamCache::initialize(CudaManager* cuda, const GpuBitstreamCacheConfig& config) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_config   = config;
        m_capacity = align(config.bytes);
        if (m_capacity == 0) return false;

        if (cuMemAlloc(&m_base, m_capacity) != CUDA_SUCCESS) {
            LOG_ERROR("[GpuBitstreamCache] Could not reserve {:.1f} MiB of VRAM for compressed "
                      "containers; the decoder will keep staging through its own transfer "
                      "buffer.", m_capacity / (1024.0 * 1024.0));
            m_base = 0;
            m_capacity = 0;
            return false;
        }

        CUDA_CHECK(cuEventCreate(&m_fence, CU_EVENT_DISABLE_TIMING));
        CUDA_CHECK(cuEventCreate(&m_compaction.done, CU_EVENT_DISABLE_TIMING));

        m_cuda    = cuda;
        m_written = 0;
        m_stats   = GpuBitstreamCacheStats{};

        // The spatial half is optional in the sense that a zero-dimension cube simply
        // leaves findSector() answering "not resident" forever -- the key path is
        // untouched, which is what a test fixture that only exercises the ring gets.
        m_cascades        = std::min<uint32_t>(m_config.cascades, SVO_MAX_LODS);
        const uint32_t d  = m_config.sectorCubeDim;
        m_slotsPerCascade = d * d * d;

        if (m_cascades > 0 && m_slotsPerCascade > 0) {
            m_cube.resize(m_cascades);
            for (uint32_t lod = 0; lod < m_cascades; ++lod) m_cube[lod].initialize(d, d, d);

            const size_t entries = (size_t)m_cascades * m_slotsPerCascade;
            m_indirect[0].assign(entries, SectorEntry{});
            m_indirect[1].assign(entries, SectorEntry{});
            m_front = 0;
        } else {
            m_cascades = 0;
            m_slotsPerCascade = 0;
        }

        LOG_INFO("[GpuBitstreamCache] Ready: {:.1f} MiB ring for compressed sector containers, "
                 "indexed spatially by {} toroidal {}^3 sector cube(s) and by key.",
                 m_capacity / (1024.0 * 1024.0), m_cascades, d);
        return true;
    }

    void GpuBitstreamCache::destroy() {
        if (m_cuda && m_cuda->isAvailable()) CUDA_CHECK(cuCtxSynchronize());

        if (m_compaction.done) { cuEventDestroy(m_compaction.done); m_compaction.done = nullptr; }
        m_compaction = CompactionPass{};

        if (m_fence) { cuEventDestroy(m_fence); m_fence = nullptr; }
        if (m_base)  { cuMemFree(m_base); m_base = 0; }

        m_capacity = 0;
        m_written  = 0;
        m_order.clear();
        m_index.clear();
        m_cube.clear();
        m_indirect[0].clear();
        m_indirect[1].clear();
        m_cascades = 0;
        m_slotsPerCascade = 0;
        m_front = 0;
        m_cuda = nullptr;
    }

    CUdeviceptr GpuBitstreamCache::find(uint64_t key, size_t& outBytes,
                                        uint32_t& outChunks) const {
        outBytes = 0;
        outChunks = 0;
        if (!isReady() || key == 0) return 0;

        const auto it = m_index.find(key);
        if (it == m_index.end()) return 0;

        outBytes  = it->second->bytes;
        outChunks = it->second->chunks;
        return m_base + it->second->offset;
    }

    void GpuBitstreamCache::noteRead(uint64_t key, CUstream stream) {
        const auto it = m_index.find(key);
        if (it == m_index.end()) return;
        it->second->lastRead = stream;
    }

    void GpuBitstreamCache::retirePassed(CUstream writer) {
        while (!m_order.empty()) {
            Record& front = m_order.front();

            // POSITION DECIDES THIS, NOT REACHABILITY. A tombstone owns its ring bytes
            // exactly as long as a live record does, and it is the only thing still holding
            // the reader stream those bytes have to be fenced against. Dropping one the
            // moment it leaves the map would hand a later upload a region it believes
            // nobody is reading.
            if ((m_written - front.writtenAt) <= m_capacity) break;

            // A decode that read this region was queued on some stream. If that is the
            // stream doing the writing, the copy is already ordered behind the kernel and
            // nothing is needed; if it is not, the two are unordered and the copy could
            // land underneath a decode that is still running.
            if (front.lastRead && front.lastRead != writer) {
                CUDA_CHECK(cuEventSynchronize(m_fence));
                CUDA_CHECK(cuEventRecord(m_fence, front.lastRead));
                CUDA_CHECK(cuStreamWaitEvent(writer, m_fence, 0));
                ++m_stats.crossStreamFences;
            }

            const auto it = m_index.find(front.key);
            if (it != m_index.end() && it->second == &front) {
                m_index.erase(it);
                ++m_stats.evictions;
            }

            // AND THE SPATIAL BINDING, when this record is the one it names. The writtenAt
            // compare is what makes a relocation safe: after a compaction flip the entry
            // names the NEW record, so retiring the old one leaves the window alone. Before
            // the flip the entry still names this record -- which is exactly why a pass may
            // only evacuate regions the cursor cannot reach before it lands.
            if (front.lod < m_cascades && front.cell != 0ull) {
                int32_t sx = 0, sy = 0, sz = 0;
                ToroidalTable::unpack(front.cell, sx, sy, sz);

                const uint32_t slot = m_cube[front.lod].find(sx, sy, sz);
                if (slot != kInvalidToroidalSlot) {
                    SectorEntry* entry = frontEntry(front.lod, slot);
                    if (entry->valid && entry->writtenAt == front.writtenAt) {
                        m_cube[front.lod].unbind(sx, sy, sz);
                        m_indirect[0][entryIndexOf(front.lod, slot)] = SectorEntry{};
                        m_indirect[1][entryIndexOf(front.lod, slot)] = SectorEntry{};
                    }
                }
            }

            m_order.pop_front();
        }
    }

    size_t GpuBitstreamCache::allocate(size_t need, uint64_t& outWrittenAt) {
        if (need > m_capacity) return SIZE_MAX;

        size_t offset = static_cast<size_t>(m_written % m_capacity);
        if (offset + need > m_capacity) {
            // Pad to the end rather than splitting the container -- a decode reads it as one
            // contiguous block. The padding is counted so liveness stays exact.
            m_written += (m_capacity - offset);
            offset = 0;
            ++m_stats.wraps;
        }

        outWrittenAt = m_written;
        m_written += need;
        return offset;
    }

    CUdeviceptr GpuBitstreamCache::upload(uint64_t key, const void* src, size_t bytes,
                                          uint32_t chunks, CUstream stream) {
        if (!isReady() || !src || bytes == 0 || key == 0) return 0;

        const size_t need = align(bytes);
        if (need > m_capacity) {
            // Nothing can be done with a container larger than the whole ring, and pretending
            // otherwise would scribble past the end of it.
            ++m_stats.refusals;
            LOG_ERROR("[GpuBitstreamCache] A {:.2f} MiB container does not fit a {:.1f} MiB "
                      "ring; refusing rather than truncating it.",
                      bytes / (1024.0 * 1024.0), m_capacity / (1024.0 * 1024.0));
            return 0;
        }

        // A key re-uploaded gets a new region. The old record stays in the order deque as
        // a tombstone -- it still owns its bytes and still knows its reader.
        m_index.erase(key);

        uint64_t writtenAt = 0;
        const size_t offset = allocate(need, writtenAt);
        if (offset == SIZE_MAX) { ++m_stats.refusals; return 0; }

        retirePassed(stream);

        Record record;
        record.key       = key;
        record.writtenAt = writtenAt;
        record.offset    = offset;
        record.bytes     = bytes;
        record.chunks    = chunks;
        record.lastRead  = nullptr;

        m_order.push_back(record);
        m_index[key] = &m_order.back();

        const CUdeviceptr dst = m_base + offset;
        CUDA_CHECK(cuMemcpyHtoDAsync(dst, src, bytes, stream));

        ++m_stats.uploads;
        m_stats.uploadedBytes += bytes;

        // ORDINARY UPLOADS EAT A PASS'S SAFETY MARGIN. A pass only evacuates regions that
        // stand at least `budget` bytes clear of the cursor; every byte allocated while it
        // is in flight closes that gap, so once the gap is gone the pass is abandoned
        // rather than allowed to have its sources lapped underneath it.
        if (m_compaction.inFlight
            && (m_written - m_compaction.startedAtWritten) > m_compaction.budget) {
            abortCompaction();
        }
        return dst;
    }

    void GpuBitstreamCache::invalidate(uint64_t key) {
        // The record stays in the deque as a tombstone; retirement will drop it when the
        // cursor reaches its bytes. Cutting it out of the middle would cost a scan and buy
        // nothing -- the region is not reusable before then either way -- and would throw
        // away the reader the overwrite still has to fence against.
        const auto it = m_index.find(key);
        if (it == m_index.end()) return;

        // The spatial entry has to go with it. This is the re-bake / edit path: the bytes
        // under this key changed, and a window that kept pointing at the old ones would
        // decode last week's terrain out of VRAM with nothing logged.
        Record* record = it->second;
        if (record->lod < m_cascades && record->cell != 0ull) {
            int32_t sx = 0, sy = 0, sz = 0;
            ToroidalTable::unpack(record->cell, sx, sy, sz);

            const uint32_t slot = m_cube[record->lod].find(sx, sy, sz);
            if (slot != kInvalidToroidalSlot
                && frontEntry(record->lod, slot)->writtenAt == record->writtenAt) {
                m_cube[record->lod].unbind(sx, sy, sz);
                m_indirect[0][entryIndexOf(record->lod, slot)] = SectorEntry{};
                m_indirect[1][entryIndexOf(record->lod, slot)] = SectorEntry{};
            }
        }

        m_index.erase(it);
    }

    void GpuBitstreamCache::clear() {
        // Every consumer of these addresses has to be done with them, which only the
        // caller can know; this is why destroy() synchronises and clear() does not.
        abortCompaction();

        m_order.clear();
        m_index.clear();

        for (ToroidalTable& cube : m_cube) cube.clear();
        std::fill(m_indirect[0].begin(), m_indirect[0].end(), SectorEntry{});
        std::fill(m_indirect[1].begin(), m_indirect[1].end(), SectorEntry{});
    }

    GpuBitstreamCacheStats GpuBitstreamCache::snapshot() const {
        GpuBitstreamCacheStats out = m_stats;
        out.liveEntries = static_cast<uint32_t>(m_index.size());

        size_t live = 0;
        for (const auto& entry : m_index) live += entry.second->bytes;
        out.liveBytes = live;

        return out;
    }

    void GpuBitstreamCache::snapshotWindows(
            std::vector<BitstreamWindowSnapshot>& outWindows,
            std::vector<BitstreamSectorSnapshot>& outSectors) const {
        outWindows.clear();
        outSectors.clear();
        if (!spatialReady()) return;

        outWindows.reserve(m_cascades);

        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const ToroidalTable& cube = m_cube[lod];

            BitstreamWindowSnapshot window;
            window.lod        = lod;
            window.originSx   = cube.originX();
            window.originSy   = cube.originY();
            window.originSz   = cube.originZ();
            window.dimSectors = cube.dimX();

            // WALKED BY OCCUPANT, not by cell. A slot's occupant is the authority on which
            // cell is in it; walking the window and asking find() would agree today and
            // would quietly hide exactly the disagreement -- a slot holding a cell the
            // window no longer covers -- that this view exists to make visible.
            cube.forEachOccupied([&](uint32_t slot, uint64_t, int32_t sx, int32_t sy,
                                     int32_t sz) {
                const SectorEntry* entry = frontEntry(lod, slot);
                if (!entry || !entry->valid) return;

                BitstreamSectorSnapshot cell;
                cell.lod  = lod;
                cell.sx   = sx; cell.sy = sy; cell.sz = sz;
                cell.key  = entry->key;
                cell.sectorIndex = sectorKeyIndex(static_cast<uint32_t>(entry->key & 0xFFFFFFFFull));
                cell.bytes  = entry->bytes;
                cell.chunks = entry->chunks;

                outSectors.push_back(cell);

                ++window.populated;
                window.bytes += entry->bytes;
            });

            outWindows.push_back(window);
        }
    }

    // ---- the spatial half -----------------------------------------------------------

    uint32_t GpuBitstreamCache::setSectorOrigin(uint32_t lod, int32_t ox, int32_t oy,
                                                int32_t oz) {
        if (lod >= m_cascades) return 0;

        const uint32_t dropped = m_cube[lod].setOrigin(
            ox, oy, oz,
            [&](uint32_t slot, uint64_t, int32_t, int32_t, int32_t) {
                // The ring bytes are NOT reclaimed here. A bump allocator reclaims by
                // position and nothing else, so cutting a region out early would only cost
                // a scan; what has to go is the indirection, and it goes from both tables
                // so a compaction flip cannot bring the dropped sector back.
                m_indirect[0][entryIndexOf(lod, slot)] = SectorEntry{};
                m_indirect[1][entryIndexOf(lod, slot)] = SectorEntry{};
            });

        m_stats.windowDrops += dropped;
        return dropped;
    }

    CUdeviceptr GpuBitstreamCache::findSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                                              size_t& outBytes, uint32_t& outChunks) const {
        outBytes  = 0;
        outChunks = 0;
        if (!isReady() || lod >= m_cascades) return 0;

        const uint32_t slot = m_cube[lod].find(sx, sy, sz);
        if (slot == kInvalidToroidalSlot) { ++m_stats.spatialMisses; return 0; }

        const SectorEntry* entry = frontEntry(lod, slot);
        if (!entry->valid) { ++m_stats.spatialMisses; return 0; }

        outBytes  = entry->bytes;
        outChunks = entry->chunks;
        ++m_stats.spatialHits;
        return m_base + entry->offset;
    }

    bool GpuBitstreamCache::holdsSector(uint32_t lod, int32_t sx, int32_t sy,
                                        int32_t sz) const {
        if (lod >= m_cascades) return false;
        const uint32_t slot = m_cube[lod].find(sx, sy, sz);
        return slot != kInvalidToroidalSlot && frontEntry(lod, slot)->valid;
    }

    void GpuBitstreamCache::writeBothTables(uint32_t lod, uint32_t slot,
                                            const SectorEntry& entry) {
        const uint32_t at = entryIndexOf(lod, slot);
        m_indirect[0][at] = entry;
        m_indirect[1][at] = entry;
    }

    CUdeviceptr GpuBitstreamCache::bindSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                                              uint64_t key, const void* src, size_t bytes,
                                              uint32_t chunks, CUstream stream) {
        if (lod >= m_cascades) return 0;
        if (!m_cube[lod].covers(sx, sy, sz)) return 0;

        const CUdeviceptr dst = upload(key, src, bytes, chunks, stream);
        if (dst == 0) return 0;

        Record& record = m_order.back();
        record.lod  = lod;
        record.cell = toroidalCellKey(sx, sy, sz);

        const uint32_t slot = m_cube[lod].bind(sx, sy, sz);
        if (slot == kInvalidToroidalSlot) return dst;

        SectorEntry entry;
        entry.writtenAt = record.writtenAt;
        entry.offset    = record.offset;
        entry.bytes     = record.bytes;
        entry.chunks    = record.chunks;
        entry.valid     = true;
        entry.key       = key;

        // BOTH TABLES. A fresh allocation has the same offset in either address space --
        // only a RELOCATED entry differs between them -- so writing both keeps an
        // in-flight compaction from losing an upload that landed during its pass.
        writeBothTables(lod, slot, entry);
        return dst;
    }

    // ---- background compaction ------------------------------------------------------

    void GpuBitstreamCache::abortCompaction() {
        if (!m_compaction.inFlight) return;

        // The front table was never touched, so abandoning is free: the relocated copies
        // become ordinary dead ring bytes that the cursor reclaims like any other.
        m_indirect[1 - m_front] = m_indirect[m_front];

        m_compaction.inFlight = false;
        m_compaction.entries  = 0;
        m_compaction.bytes    = 0;
        ++m_stats.compactionsAborted;
    }

    bool GpuBitstreamCache::beginCompaction(CUstream stream) {
        if (!isReady() || m_cascades == 0 || m_compaction.inFlight) return false;

        const size_t budget = m_config.compactionBudgetBytes;
        if (budget == 0 || budget * 2 >= m_capacity) return false;

        // THE BAND. An entry is worth evacuating once the cursor is within two budgets of
        // lapping it, and it is SAFE to evacuate while the cursor is more than one budget
        // away -- because a pass allocates at most one budget. Everything outside that band
        // is either too young to bother with or too old to rescue.
        const uint64_t rescueAge = m_capacity - 2 * budget;
        const uint64_t safeAge   = m_capacity - budget;

        struct Candidate {
            uint32_t lod = 0;
            uint32_t slot = 0;
            uint64_t age = 0;
        };
        std::vector<Candidate> candidates;

        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            for (uint32_t slot = 0; slot < m_slotsPerCascade; ++slot) {
                const SectorEntry& entry = m_indirect[m_front][entryIndexOf(lod, slot)];
                if (!entry.valid) continue;

                const uint64_t age = m_written - entry.writtenAt;
                if (age <= rescueAge || age > safeAge) continue;

                candidates.push_back({ lod, slot, age });
            }
        }

        if (candidates.empty()) return false;

        // Oldest first: those are the ones the cursor reaches next.
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.age > b.age; });

        // The back table starts as a copy of what readers are on, and diverges only at the
        // entries this pass moves.
        m_indirect[1 - m_front] = m_indirect[m_front];

        m_compaction.startedAtWritten = m_written;
        m_compaction.budget  = budget;
        m_compaction.entries = 0;
        m_compaction.bytes   = 0;

        for (const Candidate& c : candidates) {
            const SectorEntry& from = m_indirect[m_front][entryIndexOf(c.lod, c.slot)];

            const size_t need = align(from.bytes);
            if (m_compaction.bytes + need > budget) break;

            uint64_t writtenAt = 0;
            const size_t offset = allocate(need, writtenAt);
            if (offset == SIZE_MAX) break;

            // Charged before the retirement below, not after: the wrap padding an
            // allocation may add is spent whether or not the entry survives to be copied.
            m_compaction.bytes += need;

            retirePassed(stream);

            // The entry may have just been retired out from under us by the wrap padding
            // above -- if so it is gone from the window and there is nothing to rescue.
            if (!m_indirect[m_front][entryIndexOf(c.lod, c.slot)].valid) continue;

            const uint64_t cell = m_cube[c.lod].occupantOf(c.slot);

            Record record;
            record.key       = 0;      // reachable spatially only; the key still names the original
            record.writtenAt = writtenAt;
            record.offset    = offset;
            record.bytes     = from.bytes;
            record.chunks    = from.chunks;
            // The relocation itself is a WRITE on this stream, and lastRead is what a later
            // overwrite from another stream fences against -- so naming it here is what
            // keeps a cross-stream upload from landing underneath a copy still running.
            record.lastRead  = stream;
            record.lod       = c.lod;
            record.cell      = cell;
            m_order.push_back(record);

            CUDA_CHECK(cuMemcpyDtoDAsync(m_base + offset, m_base + from.offset, from.bytes,
                                         stream));

            SectorEntry moved = from;
            moved.writtenAt = writtenAt;
            moved.offset    = offset;

            // BACK ONLY. This is the whole point of the second table: every reader stays on
            // the front until the copies have actually landed.
            m_indirect[1 - m_front][entryIndexOf(c.lod, c.slot)] = moved;

            ++m_compaction.entries;
        }

        if (m_compaction.entries == 0) {
            m_indirect[1 - m_front] = m_indirect[m_front];
            return false;
        }

        CUDA_CHECK(cuEventRecord(m_compaction.done, stream));
        m_compaction.inFlight = true;
        return true;
    }

    bool GpuBitstreamCache::pollCompaction() {
        if (!m_compaction.inFlight) return false;

        // NEVER A SYNCHRONIZE. The tick that calls this is the geometry tick; a pass that
        // has not landed simply stays in flight for another tick.
        if (cuEventQuery(m_compaction.done) != CUDA_SUCCESS) return false;

        m_front = 1 - m_front;
        m_indirect[1 - m_front] = m_indirect[m_front];

        ++m_stats.tableFlips;
        ++m_stats.compactions;
        m_stats.relocatedEntries += m_compaction.entries;
        m_stats.relocatedBytes   += m_compaction.bytes;

        m_compaction.inFlight = false;
        m_compaction.entries  = 0;
        m_compaction.bytes    = 0;
        return true;
    }

}
