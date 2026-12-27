#pragma once

#include "compute/cudaManager.h"
#include "compute/streaming/toroidalTable.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    struct GpuBitstreamCacheConfig {
        // Byte capacity of the variable-length sector ring.
        size_t bytes = 128ull * 1024 * 1024;

        // Spatial window width per cascade in sectors. Each sector spans 4^3 units.
        uint32_t sectorCubeDim = 4;

        uint32_t cascades = SVO_MAX_LODS;

        // Per-pass relocation budget and cursor safety margin.
        size_t compactionBudgetBytes = 4ull * 1024 * 1024;
    };

    // The sector key already carries its LOD. Add a distinct high tag per source
    // store to prevent collisions between layers. Sector key zero bypasses caching.
    inline constexpr uint32_t kEngineSectorStoreTag = 0;

    inline constexpr uint64_t makeBitstreamCacheKey(uint32_t storeTag, uint32_t sectorKey) {
        return sectorKey == 0
             ? 0ull
             : ((static_cast<uint64_t>(storeTag) << 32) | static_cast<uint64_t>(sectorKey));
    }

    struct GpuBitstreamCacheStats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t uploads = 0;
        uint64_t evictions = 0;
        uint64_t wraps = 0;
        uint64_t crossStreamFences = 0;
        uint64_t refusals = 0;

        uint64_t uploadedBytes = 0;

        uint32_t liveEntries = 0;
        size_t   liveBytes = 0;

        // Spatial lookup counters and removals caused by window shifts.
        uint64_t spatialHits   = 0;
        uint64_t spatialMisses = 0;
        uint64_t windowDrops   = 0;

        // An aborted relocation discards the pending table without publishing it.
        uint64_t compactions        = 0;
        uint64_t compactionsAborted = 0;
        uint64_t relocatedEntries   = 0;
        uint64_t relocatedBytes     = 0;
        uint64_t tableFlips         = 0;
    };

    // Debug snapshots copy spatial bindings so a later table flip cannot
    // invalidate the reader's view.
    struct BitstreamSectorSnapshot {
        uint32_t lod = 0;

        // Multiply sector coordinates by kSectorEdge and 2^lod for base chunks.
        int32_t sx = 0, sy = 0, sz = 0;

        uint64_t key = 0;
        uint32_t sectorIndex = 0;

        size_t   bytes = 0;
        uint32_t chunks = 0;
    };

    struct BitstreamWindowSnapshot {
        uint32_t lod = 0;

        // The window's low corner and extent, in SECTORS at this cascade.
        int32_t  originSx = 0, originSy = 0, originSz = 0;
        uint32_t dimSectors = 0;

        uint32_t populated = 0;
        size_t   bytes = 0;
    };

    // Compressed containers occupy contiguous regions in a byte ring. The
    // monotonic cursor includes wrap padding. Once it passes a region by more
    // than the capacity, retirePassed removes any bindings still naming it.
    // Key lookups and optional per-cascade spatial tables share the allocation.
    // Compaction stages relocated spatial offsets in a back table until the
    // device copy event completes. The front table remains readable during the pass.
    class GpuBitstreamCache {
    public:
        bool initialize(CudaManager* cuda, const GpuBitstreamCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_base != 0; }

        // Return the device address for this key or zero.
        CUdeviceptr find(uint64_t key, size_t& outBytes, uint32_t& outChunks) const;

        // Supply page-locked source storage for the asynchronous upload.
        // Returns the device address or zero on refusal.
        CUdeviceptr upload(uint64_t key, const void* src, size_t bytes, uint32_t chunks,
                           CUstream stream);

        // Call before and after a queued decode that borrows ring bytes.
        void waitForAccess(CUstream stream);
        void noteRead(uint64_t key, CUstream stream);

        void invalidate(uint64_t key);
        void clear();

        size_t capacityBytes() const { return m_capacity; }

        // Compute live byte and entry counts from the ring on demand.
        GpuBitstreamCacheStats snapshot() const;

        // ---- the spatial half -------------------------------------------------------

        bool spatialReady() const { return isReady() && m_cascades > 0; }

        uint32_t cascades() const { return m_cascades; }
        uint32_t sectorCubeDim() const { return m_config.sectorCubeDim; }

        const compute::streaming::ToroidalTable* cube(uint32_t lod) const {
            return lod < m_cascades ? &m_cube[lod] : nullptr;
        }

        // Unbind sectors leaving the window. Their ring bytes retire at the cursor.
        uint32_t setSectorOrigin(uint32_t lod, int32_t ox, int32_t oy, int32_t oz);

        CUdeviceptr findSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                               size_t& outBytes, uint32_t& outChunks) const;

        bool holdsSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const;

        // Copy spatial bindings on the owning tick thread between updates.
        // The snapshot traverses O(cascades * dim^3) cells.
        void snapshotWindows(std::vector<BitstreamWindowSnapshot>& outWindows,
                             std::vector<BitstreamSectorSnapshot>& outSectors) const;

        // Upload a container and file it BOTH ways: under `key` for the decoder, and at
        // (lod, sector cell) for the window. Returns the device address, or 0.
        CUdeviceptr bindSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                               uint64_t key, const void* src, size_t bytes, uint32_t chunks,
                               CUstream stream);

        // Every cell the window covers with nothing behind it: the streaming work list.
        // `fn` is called as fn(int32_t sx, int32_t sy, int32_t sz).
        template <class OnHole>
        uint32_t forEachSectorHole(uint32_t lod, OnHole&& fn) const {
            if (lod >= m_cascades) return 0;
            return m_cube[lod].forEachHole(
                [&](uint32_t, int32_t sx, int32_t sy, int32_t sz) { fn(sx, sy, sz); });
        }

        // ---- background compaction --------------------------------------------------

        // Queue one pass on `stream`. Relocates the live entries the cursor is about to
        // lap, into fresh regions ahead of it, writing the new offsets to the BACK table.
        // Returns false when there is nothing to do or a pass is already in flight.
        bool beginCompaction(CUstream stream);

        // Has the queued pass landed? Flips the indirection when it has. Never blocks --
        // this is a cuEventQuery, not a synchronize.
        bool pollCompaction();

        bool compactionInFlight() const { return m_compaction.inFlight; }

    private:
        struct Record {
            uint64_t key = 0;
            uint64_t writtenAt = 0;   // the monotonic counter, not an offset
            size_t   offset = 0;
            size_t   bytes = 0;
            uint32_t chunks = 0;

            // Set when this region is also filed spatially, so retirement can take the
            // toroidal binding down with the bytes it describes. kInvalidCascade means
            // key-only -- an edit's durable chunk, say, which has no place in the window.
            uint32_t lod = UINT32_MAX;
            uint64_t cell = 0;        // toroidalCellKey, or 0
        };

        // One entry of the spatial indirection. The offset is what compaction rewrites;
        // `writtenAt` is what lets retirement tell a relocated entry from the stale record
        // it was copied out of.
        struct SectorEntry {
            uint64_t writtenAt = 0;
            size_t   offset = 0;
            size_t   bytes = 0;
            uint32_t chunks = 0;
            bool     valid = false;

            // Sector key retained for debug snapshots.
            uint64_t key = 0;
        };

        void retirePassed();

        // Bump the cursor by `need` aligned bytes, padding rather than splitting at the
        // wrap. Returns the offset, or SIZE_MAX when the request cannot fit at all.
        size_t allocate(size_t need, uint64_t& outWrittenAt);

        uint32_t entryIndexOf(uint32_t lod, uint32_t slot) const {
            return lod * m_slotsPerCascade + slot;
        }

        SectorEntry* frontEntry(uint32_t lod, uint32_t slot) {
            return &m_indirect[m_front][entryIndexOf(lod, slot)];
        }
        const SectorEntry* frontEntry(uint32_t lod, uint32_t slot) const {
            return &m_indirect[m_front][entryIndexOf(lod, slot)];
        }

        void writeBothTables(uint32_t lod, uint32_t slot, const SectorEntry& entry);

        void abortCompaction();

        static size_t align(size_t bytes) { return (bytes + 255ull) & ~255ull; }

        CudaManager* m_cuda = nullptr;

        CUdeviceptr m_base = 0;
        size_t      m_capacity = 0;

        // Counts every byte ever handed out, wrap padding included, so that
        // `m_written - record.writtenAt > m_capacity` is an exact liveness test.
        uint64_t m_written = 0;

        // Tombstones retain their bytes until the cursor passes them. The
        // cache's release event covers all users including retired entries.
        // A deque because references into it survive push_back and pop_front; the map
        // below points into it.
        std::deque<Record> m_order;
        std::unordered_map<uint64_t, Record*> m_index;

        GpuBitstreamCacheConfig m_config;

        uint32_t m_cascades = 0;
        uint32_t m_slotsPerCascade = 0;

        std::vector<compute::streaming::ToroidalTable> m_cube;

        // [0] and [1]; m_front says which one readers are on. Both hold the same entries
        // except while a compaction pass is in flight, when the back holds the relocated
        // offsets and the front still holds the ones every reader is using.
        std::vector<SectorEntry> m_indirect[2];
        uint32_t m_front = 0;

        struct CompactionPass {
            bool     inFlight = false;
            CUevent  done = nullptr;
            uint64_t startedAtWritten = 0;
            size_t   budget = 0;
            uint32_t entries = 0;
            size_t   bytes = 0;
        };
        CompactionPass m_compaction;

        // Recorded while the stream is still live. The handle is used for
        // identity only. A retired queue is never asked to record a new event.
        CUstream m_lastStream = nullptr;
        CUevent m_fence = nullptr;

        // Mutable so findSector() can stay const for the pagers: a lookup counter is not
        // part of the cache's observable state to them.
        mutable GpuBitstreamCacheStats m_stats;
    };

}
