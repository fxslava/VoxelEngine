#pragma once

#include "compute/cudaManager.h"
#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/toroidalTable.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelLayerCache.h"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    class VoxelLayer;
    class VoxelLayerRegistry;
}

namespace compute::streaming {
    struct StreamingManagerConfig {
        uint32_t cascades = compute::svo::SVO_MAX_LODS;

        // In CHUNKS per axis at each cascade, rounded down to a multiple of kSectorEdge.
        // See ToroidalPageCacheConfig for what this costs.
        uint32_t pageCubeDim = 8;

        size_t bitstreamBytes = 128ull * 1024 * 1024;

        size_t compactionBudgetBytes = 4ull * 1024 * 1024;

        // Pinned bytes for containers on their way from the I/O thread to VRAM. Sized in
        // BYTES rather than slots because containers are not the same size: a sparse sector
        // is a few KiB and a full one ~745 KiB, and fixed slots make the small one pay the
        // large one's depth.
        size_t stagingBytes = 32ull * 1024 * 1024;

        uint32_t ioThreads = 2;

        // Reads the pool may have outstanding. A ceiling on latency, not on throughput:
        // the sweep refills it every tick.
        uint32_t maxReadsInFlight = 96;

        // Decodes queued onto the streaming stream per tick. The GPU cost of a sector
        // decode is real, and this is what keeps a cold window from queueing a thousand of
        // them into one stream and pushing every later launch behind them.
        uint32_t maxDecodesPerTick = 24;

        // Read submissions per tick. Bounds the CPU cost of the dirty sweep, which is the
        // only per-tick work here that is not O(1).
        uint32_t maxSubmitsPerTick = 64;
    };

    struct StreamingManagerStats {
        uint64_t readsSubmitted = 0;
        uint64_t readsCompleted = 0;
        uint64_t readsFailed    = 0;

        // Sectors the bake never wrote. Answered once and never asked about again -- a
        // number that climbs forever means the sector cube is being cleared under the
        // sweep, not that the disk is failing.
        uint64_t sectorsAbsent = 0;

        uint64_t decodesFromDisk = 0;

        // Sectors re-decoded straight out of the VRAM bitstream ring, with no disk read at
        // all. The camera turning back on itself is what produces these.
        uint64_t decodesFromVram = 0;

        uint64_t decodesRefused = 0;

        // Completions that arrived after the window had already moved past them. Waste, but
        // bounded waste: it is exactly the read latency times the camera speed.
        uint64_t completionsStale = 0;

        // Completions held over because the pinned staging ring was full. Never dropped.
        uint64_t stagingDeferrals = 0;

        uint64_t originShifts = 0;

        uint32_t dirtySectors = 0;
        uint32_t readsInFlight = 0;
        uint32_t pendingDecodes = 0;

        int32_t cameraChunk[3] = { 0, 0, 0 };
    };

    // THE ONE OWNER OF DISK I/O, BITSTREAM UPLOAD AND DECODE.
    //
    // Everything below the pagers now happens here, on this object's own CUDA stream and
    // on the I/O pool's own threads. The pagers became readers: makeResident() looks a
    // chunk up in the toroidal cube and either copies 32 KiB VRAM-to-VRAM or reports a
    // hole. Nothing they do can block on a file, on the CSG evaluator, or on this stream.
    //
    // THE MODEL IS A CLIPMAP, NOT A CACHE. Each of the eleven cascades keeps a cube of
    // chunks centred on the camera. Moving the camera moves an ORIGIN; the slots stay
    // where they are, and the ones that fall outside the new window become the dirty zone.
    // Filling the dirty zone is the whole of streaming, and it is the only work this class
    // schedules. There is no LRU, no age, no reference count and no eviction policy --
    // a page leaves because the camera left, and for no other reason.
    //
    // THREADING. update() and every read of the tables run on the tick thread. The I/O pool
    // owns its own completion queue and never touches a table. The streaming stream is
    // created non-blocking, so a decode queued here cannot serialise against the geometry
    // frame's own stream; a consumer that must observe a decode calls fenceInto(), which
    // records an event here and makes the consumer's stream wait -- the consumer never
    // synchronises, and neither does this class outside destroy().
    class StreamingManager {
    public:
        bool initialize(CudaManager* cuda, compute::svo::VoxelLayerRegistry* layers,
                        const StreamingManagerConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pages.isReady(); }

        CUstream stream() const { return m_stream; }

        // Order `consumer` behind everything this manager has queued so far. One event
        // record and one wait; no host synchronisation on either side.
        void fenceInto(CUstream consumer);

        // Where the window wants to be, in LOD0 CHUNK coordinates. Cascade `lod` derives
        // its own centre by shifting right, which is what makes the eleven cubes nested
        // rather than independent.
        void setCameraChunk(int32_t cx, int32_t cy, int32_t cz);

        // One tick of the streamer. Drains completions, queues decodes, sweeps the dirty
        // zone, and advances background compaction. Never blocks on I/O, on an event, or
        // on the stream.
        void update();

        // THE O(1) READ THE PAGERS TAKE. `lod` 0 is a chunk coordinate; above that it is a
        // GROUP coordinate at that cascade. 0 means not resident, which is a hole.
        CUdeviceptr lookupPage(uint32_t lod, int32_t ux, int32_t uy, int32_t uz) const {
            return m_pages.find(lod, ux, uy, uz);
        }

        compute::svo::ToroidalPageCache& pages() { return m_pages; }
        const compute::svo::ToroidalPageCache& pages() const { return m_pages; }

        const compute::svo::GpuBitstreamCache& bitstreams() const { return m_bitstreams; }

        // Drop every binding and start the window again. For a re-bake or a layer added or
        // removed: the cubes hold decoded output, and output whose source changed is wrong
        // rather than merely old.
        void invalidate();

        StreamingManagerStats stats() const;

        size_t vramBytes() const {
            return m_pages.vramBytes() + m_bitstreams.capacityBytes();
        }

    private:
        // A sector cell, at a cascade, in a layer. The unit of everything below the window.
        struct SectorRef {
            uint64_t layerUuid = 0;
            uint32_t lod = 0;
            uint32_t sectorIndex = compute::svo::kInvalidSector;
            int32_t  sx = 0, sy = 0, sz = 0;
        };

        // AN IPacketStore OVER THE LAYER SIDECARS, so PacketIoThreadPool can drive them.
        //
        // The pool addresses blobs by a dense uint32 and dedups in-flight reads by it, so a
        // stable id per (layer, cascade, sector) is what makes sixty-four groups wanting
        // one sector into one read rather than sixty-four.
        //
        // It does NOT call VoxelLayerFile::readSector(): that seeks one shared FILE handle
        // and would serialise every worker. It asks the file where the bytes are -- which
        // is pure and safe to ask concurrently -- and reads them through a handle of its
        // own, one per worker thread.
        class LayerSectorStore final : public IPacketStore {
        public:
            void attach(compute::svo::VoxelLayerRegistry* layers) { m_layers = layers; }
            void reset();

            // Stable, assigned on first sight, never recycled within a session. A recycled
            // id would let a completion for one sector be filed as another.
            uint32_t idFor(const SectorRef& ref);
            bool resolve(uint32_t packetIndex, SectorRef& out) const;

            bool read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) override;
            bool write(uint32_t, const uint8_t*, size_t) override { return false; }
            bool exists(uint32_t packetIndex) override;
            bool erase(uint32_t) override { return false; }

            uint64_t bytesRead() const override    { return m_bytesRead; }
            uint64_t bytesWritten() const override { return 0; }
            uint64_t readCount() const override    { return m_readCount; }
            uint64_t writeCount() const override   { return 0; }

        private:
            std::FILE* checkout(const std::string& path);
            void checkin(const std::string& path, std::FILE* handle);

            compute::svo::VoxelLayerRegistry* m_layers = nullptr;

            mutable std::mutex m_mutex;
            std::unordered_map<uint64_t, uint32_t> m_ids;   // packed ref -> id
            std::vector<SectorRef> m_refs;                  // id -> ref

            std::unordered_map<std::string, std::vector<std::FILE*>> m_handles;

            uint64_t m_bytesRead = 0;
            uint64_t m_readCount = 0;
        };

        // Pinned bytes on the way to VRAM, as a byte ring with an event per live region.
        // A claim that will not fit WITHOUT WAITING is refused, and the completion that
        // wanted it is held over to the next tick -- this is the one place the streamer
        // could have grown a host stall, so it is the one place that refuses instead.
        struct StagingRing {
            uint8_t* base = nullptr;
            size_t   capacity = 0;
            uint64_t written = 0;

            struct Region {
                uint64_t writtenAt = 0;
                CUevent  done = nullptr;
            };
            std::deque<Region> live;
            std::vector<CUevent> pool;
        };

        struct PendingDecode {
            SectorRef ref;
            std::vector<uint8_t> payload;
        };

        bool claimStaging(size_t bytes, uint8_t*& outHost, uint64_t& outWrittenAt);
        void retireStaging(bool force);

        void shiftWindows();
        void drainCompletions();
        void serviceDecodes();
        void sweepDirtyZones();
        void advanceCompaction();

        // Which layer holds this sector cell, and where in its file. Returns false when
        // nothing was ever baked there, which is an ANSWER -- the cell is marked so the
        // sweep stops proposing it.
        bool resolveSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                           SectorRef& out, uint32_t& outBytes, uint64_t& outOccupancy) const;

        bool decodeSector(const SectorRef& ref, const uint8_t* container, size_t bytes);
        bool decodeFromVram(const SectorRef& ref);

        // A layer's sector keys are the same numbers as every other layer's, so sharing
        // one ring needs a discriminator in the high half of the cache key. Dense, assigned
        // on first sight and never recycled within a session -- a HASH of the uuid could
        // fold two layers onto one tag, and they would then serve each other's density.
        uint32_t layerStoreTag(uint64_t uuid);

        std::unordered_map<uint64_t, uint32_t> m_layerTags;

        void rememberOccupancy(const SectorRef& ref, uint64_t occupancy);
        uint64_t recallOccupancy(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const;

        CudaManager* m_cuda = nullptr;
        compute::svo::VoxelLayerRegistry* m_layers = nullptr;

        StreamingManagerConfig m_config;
        StreamingManagerStats  m_stats;

        CUstream m_stream = nullptr;
        CUevent  m_fence = nullptr;

        compute::svo::ToroidalPageCache  m_pages;
        compute::svo::GpuBitstreamCache  m_bitstreams;
        compute::svo::SectorDecoder      m_decoder;

        LayerSectorStore  m_store;
        PacketIoThreadPool m_io;

        StagingRing m_staging;

        std::deque<PendingDecode> m_pending;
        std::vector<IoCompletion> m_completions;

        // Occupancy is carried in the container HEADER, which after the upload lives only
        // in VRAM. Keeping it here is what lets a sector be re-decoded out of the bitstream
        // ring with no disk read: the cube says the bytes are there, and this says which
        // 64 destinations they are for.
        std::vector<ToroidalTable> m_occupancyCube;
        std::vector<uint64_t>      m_occupancy;
        uint32_t m_occupancySlots = 0;

        std::vector<uint32_t> m_claimScratch;

        // Dirty cells collected by the sweep, ordered nearest-first before submission.
        struct DirtyCell {
            uint32_t lod = 0;
            int32_t  sx = 0, sy = 0, sz = 0;
            int32_t  distance = 0;
        };
        std::vector<DirtyCell> m_dirty;

        int32_t m_cameraChunk[3] = { 0, 0, 0 };
        bool    m_windowDirty = true;

        uint32_t m_cascades = 0;
        uint32_t m_inFlight = 0;

        // The heartbeat. Streaming has no other visible surface -- the pagers only report
        // hits and holes, and a hole says nothing about whether the read was never issued,
        // never completed, or completed into a cell the window had already left.
        uint64_t m_ticks = 0;
    };

}
