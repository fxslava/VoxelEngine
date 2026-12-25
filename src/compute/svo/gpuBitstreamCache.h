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
        // A sector container of 64 encoded chunks measures ~700 KiB, so this holds on the
        // order of 180 of them. Sized against the toroidal window it indexes rather than
        // against the whole world: a container is only worth keeping while the window still
        // covers the sector it decodes into, and that horizon is the window's.
        size_t bytes = 128ull * 1024 * 1024;

        // THE TOROIDAL WINDOW, IN SECTORS, PER CASCADE. A cell here is one 4x4x4 sector, so
        // 4 means each cascade keeps a 4^3 = 64-sector cube around the camera -- 16^3
        // chunks at that cascade's scale. Every cascade uses the same dimensions and covers
        // twice the world extent of the one below it, which is the whole of the clipmap.
        uint32_t sectorCubeDim = 4;

        uint32_t cascades = SVO_MAX_LODS;

        // What one compaction pass may relocate. Also the safety margin: an entry is only
        // evacuated while at least this many bytes of ring still stand between it and the
        // write cursor, so a pass can never lap the very regions it is copying out of.
        size_t compactionBudgetBytes = 4ull * 1024 * 1024;
    };

    // ONE RING, MANY STORES. A SectorBitstreamStore names its containers with
    // makeSectorKey(lod, sector), which already carries the cascade -- so that number is
    // unique within one store and says nothing at all about which store it came from. The
    // engine's sector store and every layer's hold the same numbers, so the high half of a
    // cache key is what keeps one from answering the other's lookup. It has to be
    // INJECTIVE rather than a hash: two stores folded onto one tag would serve each other's
    // density, which reads as terrain teleporting rather than as a decode that failed.
    //
    // 0 is reserved and means "do not cache" -- SectorDecoder reads it that way -- so an
    // invalid sector key must not be allowed to become a valid cache key.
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

        // The spatial half. `spatialHits` and `spatialMisses` count findSector(), which is
        // the O(1) lookup the pagers take; `windowDrops` counts sectors the camera shifted
        // out of the window, which is the only eviction this half has.
        uint64_t spatialHits   = 0;
        uint64_t spatialMisses = 0;
        uint64_t windowDrops   = 0;

        // Compaction. `compactionsAborted` is the number that had to give up because
        // ordinary uploads ate the pass's safety margin -- a few is normal under a fast
        // camera, a run of them means the budget is too small for the upload rate.
        uint64_t compactions        = 0;
        uint64_t compactionsAborted = 0;
        uint64_t relocatedEntries   = 0;
        uint64_t relocatedBytes     = 0;
        uint64_t tableFlips         = 0;
    };

    // ---- what the debug view reads -------------------------------------------------
    //
    // COPIES, and copies of the SPATIAL half only. The ring's own records are keyed and
    // ordered by allocation, which answers "what is in VRAM"; these answer "what does the
    // window hold, and where", which is the only question a clipmap alignment bug shows up
    // in. Handing out pointers into m_indirect instead would hand out a table that
    // compaction flips underneath the reader.
    struct BitstreamSectorSnapshot {
        uint32_t lod = 0;

        // SECTOR coordinates at this cascade -- multiply by kSectorEdge for chunks, and
        // again by (1 << lod) for LOD0 chunks. Getting that second scale wrong is what
        // makes eleven nested windows draw on top of each other.
        int32_t sx = 0, sy = 0, sz = 0;

        // The cache key this cell was bound under, and the sector index inside it. TWO
        // cells holding one sector index is the duplicate a hash-coloured view is for.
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

    // COMPRESSED SECTOR CONTAINERS, RESIDENT IN VRAM.
    //
    // The landing pad for DirectStorage. Today the CPU stages a container through pinned
    // memory and uploads it here; the point of the seam is that a DMA straight from NVMe
    // can replace that upload without any consumer noticing, because the decoder already
    // reads its input from a CUdeviceptr owned by this class rather than from a transfer
    // buffer it filled itself.
    //
    // A RING, not a slot pool. Containers are variable-length -- a sparse sector encodes to
    // a few KiB and a full one to ~700 KiB -- so fixed slots would waste most of the heap on
    // the common case. Allocation bumps a monotonic byte counter; an entry is dead exactly
    // when the counter has advanced a full capacity past it, which is the whole of the
    // storage reclaim policy and needs no LRU bookkeeping.
    //
    // TWO WAYS IN, ONE POOL. The ring is addressed two ways at once:
    //
    //   * by KEY -- find/upload/invalidate, what SectorDecoder uses. A flat hash, no
    //     geography, and the path an edit or a re-bake takes.
    //   * SPATIALLY -- findSector/bindSector, 11 nested toroidal sector cubes, one per
    //     cascade. Three modulos and a compare, no hash at all, and the path the streaming
    //     window takes. Moving the camera moves an ORIGIN; nothing is copied and nothing
    //     is rehashed.
    //
    // WHY THE SPATIAL INDIRECTION IS DOUBLE-BUFFERED. Containers are variable-length, so
    // the ring fragments: the write cursor laps regions that are still inside the window
    // and would otherwise drop live sectors to reclaim dead bytes between them. Compaction
    // evacuates those regions ahead of the cursor on the streaming stream. It cannot edit
    // the table the SectorDecoder and the pagers are reading, so it builds the new offsets
    // into the BACK table and flips a single index when its copies have landed. A reader
    // therefore sees one consistent set of offsets or the other, never a half-moved one,
    // and never waits.
    class GpuBitstreamCache {
    public:
        bool initialize(CudaManager* cuda, const GpuBitstreamCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_base != 0; }

        // Already resident? Returns its device address, or 0. A hit costs one hash lookup
        // and no stream work at all -- this is the call that deletes the upload.
        CUdeviceptr find(uint64_t key, size_t& outBytes, uint32_t& outChunks) const;

        // Copy `bytes` from `src` -- which MUST be page-locked, or the driver stages it
        // through a bounce buffer and the host blocks, which is the stall this class exists
        // to remove -- into a fresh region, and name it `key`. Returns the device address,
        // or 0 if the container cannot fit at all.
        CUdeviceptr upload(uint64_t key, const void* src, size_t bytes, uint32_t chunks,
                           CUstream stream);

        // The reader tells the cache which stream it launched on, so a later upload that
        // recycles this region can fence against that stream instead of racing it. Same
        // stream is the common case and costs nothing.
        void noteRead(uint64_t key, CUstream stream);

        void invalidate(uint64_t key);
        void clear();

        size_t capacityBytes() const { return m_capacity; }

        // Live bytes and entry count are filled in here rather than counted incrementally,
        // so they cannot drift from the ring itself.
        GpuBitstreamCacheStats snapshot() const;

        // ---- the spatial half -------------------------------------------------------

        bool spatialReady() const { return isReady() && m_cascades > 0; }

        uint32_t cascades() const { return m_cascades; }
        uint32_t sectorCubeDim() const { return m_config.sectorCubeDim; }

        const compute::streaming::ToroidalTable* cube(uint32_t lod) const {
            return lod < m_cascades ? &m_cube[lod] : nullptr;
        }

        // MOVE THE WINDOW. Every sector that falls out is unbound from the indirection --
        // its ring bytes are left to the cursor, because reclaiming them early would buy
        // nothing a bump allocator does not already do. Returns how many were dropped.
        uint32_t setSectorOrigin(uint32_t lod, int32_t ox, int32_t oy, int32_t oz);

        // THE O(1) SPATIAL LOOKUP. No hash, no lock, no stream work.
        CUdeviceptr findSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                               size_t& outBytes, uint32_t& outChunks) const;

        bool holdsSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const;

        // EVERY WINDOW AND EVERY POPULATED CELL IN IT, copied out for a debug view.
        //
        // O(cascades * dim^3), which at the shipping dimensions is a few hundred cells --
        // cheap enough to take every frame the panel is open and far too expensive to take
        // when it is not, so the caller decides.
        //
        // THREADING: the toroidal tables belong to the tick thread, and so does the UI that
        // reads this -- EditorApp runs voxelWorld.update() and renderer.render() back to
        // back on one thread. The safety here is that the result is a COPY taken between
        // those two, not a lock; a mutex would suggest a second writer that does not exist
        // (the I/O pool never touches these tables -- see StreamingManager's threading
        // note) and would cost the tick a contended acquire per cell.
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
            CUstream lastRead = nullptr;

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

            // Carried for the debug snapshot ONLY -- nothing in the hot path reads it.
            // Kept because a slot cannot otherwise say WHICH sector is in it, and "two
            // cells claiming one sector" is precisely the class of bug a spatial index
            // fails with: every address involved stays valid and the density is simply
            // wrong somewhere else.
            uint64_t key = 0;
        };

        // Retires every region the write cursor has now passed, fencing first against any
        // stream that read one from somewhere other than `writer`.
        void retirePassed(CUstream writer);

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

        // Allocation order, and the authoritative record. A key that is re-uploaded or
        // invalidated leaves its old record here as a TOMBSTONE -- unreachable through the
        // map, but still owning ring bytes and still remembering which stream last read
        // them, which is exactly what the overwrite has to fence against. Forgetting a
        // tombstone's reader is how a still-running decode gets its input overwritten.
        //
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

        // One scratch event is enough: it only ever fences a cross-stream eviction, and it
        // is waited on before being recorded again.
        CUevent m_fence = nullptr;

        // Mutable so findSector() can stay const for the pagers: a lookup counter is not
        // part of the cache's observable state to them.
        mutable GpuBitstreamCacheStats m_stats;
    };

}
