#pragma once

#include "compute/cudaManager.h"

#include <cstdint>
#include <deque>
#include <unordered_map>

namespace compute::svo {
    struct GpuBitstreamCacheConfig {
        // A sector container of 64 encoded chunks measures ~700 KiB, so this holds on the
        // order of 180 of them. Sized against the layer unpack cache it feeds rather than
        // against the whole layer: a container is only worth keeping while the pages it
        // decodes into are still wanted, and that horizon is the unpack cache's.
        size_t bytes = 128ull * 1024 * 1024;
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
    // eviction policy and needs no LRU bookkeeping.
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

    private:
        struct Record {
            uint64_t key = 0;
            uint64_t writtenAt = 0;   // the monotonic counter, not an offset
            size_t   offset = 0;
            size_t   bytes = 0;
            uint32_t chunks = 0;
            CUstream lastRead = nullptr;
        };

        // Retires every region the write cursor has now passed, fencing first against any
        // stream that read one from somewhere other than `writer`.
        void retirePassed(CUstream writer);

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

        // One scratch event is enough: it only ever fences a cross-stream eviction, and it
        // is waited on before being recorded again.
        CUevent m_fence = nullptr;

        GpuBitstreamCacheStats m_stats;
    };

}
