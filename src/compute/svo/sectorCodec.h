#pragma once

#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/sectorSpace.h"

#include <cstdint>
#include <deque>
#include <vector>

namespace compute::svo {
    void setSectorCodecBypass(bool enabled);

    bool sectorCodecBypassed();

    struct SectorEncodeRequest {
        CUdeviceptr poolBase = 0;

        uint32_t lod = 0;
        uint32_t sectorIndex = 0;

        std::vector<uint32_t> pageIndices;

        uint64_t occupancy = 0;

        BitstreamClass cls = BitstreamClass::Voxelized;

        VoxelStorageMode storage = VoxelStorageMode::Compressed;

        // Offline sidecars require byte-identical containers across worker schedules.
        bool canonicalRecords = false;
    };

    class SectorEncoder {
    public:
        enum class Poll : uint8_t {
            Idle = 0,
            Running,
            Completed,
            Failed,
        };

        bool initialize(CudaManager* cuda);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }
        bool inFlight() const { return m_stage != Stage::Idle; }

        bool begin(const SectorEncodeRequest& request, CUstream stream);

        Poll poll();

        Poll drain();

        const uint8_t* container() const {
            return m_raw ? m_rawContainer.data() : m_pinnedPayload;
        }
        uint32_t containerBytes() const { return m_payloadBytes; }

        const SectorEncodeRequest& request() const { return m_request; }

        void finish();

        uint64_t encodes() const { return m_encodes; }
        uint64_t chunksEncoded() const { return m_chunksEncoded; }
        uint64_t failures() const { return m_failures; }

    private:
        enum class Stage : uint8_t { Idle = 0, ReadingHeader, ReadingPayload, ReadingRaw };

        bool buildRawContainer();

        CudaManager* m_cuda = nullptr;
        VoxelEncoder m_encoder;

        CUdeviceptr m_dGather = 0;

        Stage m_stage = Stage::Idle;
        SectorEncodeRequest m_request;
        CUevent  m_event = nullptr;
        CUstream m_stream = nullptr;
        uint32_t m_payloadBytes = 0;

        VoxelBitstreamHeader* m_pinnedHeader = nullptr;
        uint32_t* m_pinnedCounters = nullptr;
        uint8_t*  m_pinnedPayload  = nullptr;
        size_t    m_pinnedPayloadCapacity = 0;

        bool m_raw = false;

        std::vector<uint8_t> m_rawContainer;

        uint64_t m_encodes = 0;
        uint64_t m_chunksEncoded = 0;
        uint64_t m_failures = 0;
    };

    // What one decode needs. A struct because the argument list crossed the point where
    // positional parameters stop being readable, and because the two sources of bytes --
    // host memory and VRAM -- differ by a single field rather than by a whole second
    // entry point.
    struct SectorDecodeRequest {
        // Exactly one of these. `deviceContainer` is the DirectStorage shape: the bytes are
        // already in VRAM and no host pointer to them exists.
        const uint8_t* hostContainer = nullptr;
        CUdeviceptr    deviceContainer = 0;
        size_t         bytes = 0;

        // Names this container in the GpuBitstreamCache, so the second decode of a sector
        // uploads nothing at all. 0 means "do not cache" -- the bytes go through the
        // decoder's own transfer buffer instead.
        uint64_t cacheKey = 0;

        // WHICH OF THE CONTAINER'S CHUNKS TO DECODE, indexed the way the TOC is: bit t is
        // the container's t-th chunk, which is the t-th SET bit of its occupancy -- NOT
        // the sector slot. A cleared bit is skipped on the GPU: not decompressed, and not
        // written, so it cannot pollute a page nobody asked for.
        uint64_t chunkMask = ~0ull;

        CUdeviceptr poolBase = 0;

        // Dense over the SET bits of chunkMask: entry i is the destination page of the
        // i-th chunk the mask kept. The kernel ranks its own bit to find its entry.
        const uint32_t* pageIndices = nullptr;
        uint32_t count = 0;

        // The container's own chunk count, which is the launch width. 0 asks the decoder to
        // read it out of the header -- which only the host path can do.
        uint32_t containerChunks = 0;
    };

    class SectorDecoder {
    public:
        enum class Pressure { Wait, Defer };
        bool initialize(CudaManager* cuda, Pressure pressure = Pressure::Wait);
        bool deferred() const { return m_deferred; }
        uint64_t stagingDeferrals() const { return m_stagingDeferrals; }
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        // Reserve once before accepting authoring jobs. The compressed scratch and
        // staging ring remain fixed throughout that session.
        bool reserveTransfer(size_t bytes);
        size_t transferBytes() const { return m_containerCapacity + kStagingEvents * kPageIndexBytes; }
        size_t pinnedBytes() const { return m_stagingCapacity; }

        // Where compressed containers live in VRAM. Optional: without one the decoder keeps
        // its own transfer buffer and re-uploads every time.
        void setBitstreamCache(GpuBitstreamCache* cache) { m_cache = cache; }
        GpuBitstreamCache* bitstreamCache() const { return m_cache; }

        bool decode(const SectorDecodeRequest& request, CUstream stream);

        // Every chunk in a host container, uncached: the shape every caller had before the
        // mask existed.
        bool decode(const uint8_t* container, size_t bytes,
                    CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                    CUstream stream);

        uint64_t rawDecodes() const { return m_rawDecodes; }

        uint64_t decodes() const { return m_decodes; }
        uint64_t chunksDecoded() const { return m_chunksDecoded; }
        uint64_t pagesCleared() const { return m_pagesCleared; }

        // The three numbers the container-trimming change is judged on: chunks the GPU was
        // told to skip, uploads that a cache hit made unnecessary, and bytes still crossing
        // the bus.
        uint64_t chunksSkipped() const { return m_chunksSkipped; }
        uint64_t cacheHits() const { return m_cacheHits; }
        uint64_t uploads() const { return m_uploads; }
        uint64_t uploadedBytes() const { return m_uploadedBytes; }
        uint64_t stagingWaits() const { return m_stagingWaits; }

    private:
        // ⚠️ SIZED IN BYTES, NOT IN SLOTS, AND FOUR SLOTS COST 6.8 ms A FRAME.
        //
        // The first version of this was four fixed slots of one whole sector each. A slot
        // cannot be refilled until the copy out of it has drained, so the depth of this
        // ring is really "how far ahead of the GPU may the host run" -- and four was far
        // less than the stream's own queue. Measured on voxelized_rebake.scene: 2615 of
        // 2893 decodes blocked here, 0.29 ms each, which ate two thirds of what pinning
        // had just won.
        //
        // Sized in bytes instead, because the decodes are not the same size: a single-chunk
        // decode stages ~11 KiB and a whole sector ~745 KiB, and against fixed slots the
        // small one paid a whole sector of ring depth for nothing.
        static constexpr size_t kStagingRingBytes = 16ull * 1024 * 1024;

        // One event per outstanding region, recycled. This bounds the ring by COUNT as the
        // bytes bound it by size, whichever binds first -- and it is also what indexes the
        // device-side page-index scratch, so a live region owns both or neither.
        //
        // COUNT is what binds here, not bytes: a single-chunk decode stages ~11 KiB, so the
        // 16 MiB above would hold ~1400 of them while 64 events held 64. At 24 decodes a
        // frame that was 2.5 frames of depth and still cost 286 waits a run; 256 is ten
        // frames, which is further ahead than the host ever gets.
        static constexpr uint32_t kStagingEvents = 256;

        static constexpr size_t kPageIndexBytes =
            static_cast<size_t>(kPagesPerSector) * sizeof(uint32_t);

        // A region of the pinned ring, live until the copies out of it have drained.
        struct StagingRegion {
            uint64_t writtenAt = 0;
            uint32_t event = 0;      // index into m_stagingEvents
        };

        // What one decode is handed: somewhere to put the container, somewhere to put the
        // page indices, and the event it must record once its copies are queued.
        struct StagingClaim {
            uint8_t*    host = nullptr;
            CUdeviceptr dPageIndices = 0;
            CUevent     done = nullptr;
            bool        valid = false;
        };

        bool clearDestinations(CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                               CUstream stream);

        bool decodeRaw(const uint8_t* container, size_t bytes, uint64_t chunkMask,
                       CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                       CUstream stream);

        // Claims `bytes` of the pinned ring plus room for the page indices, retiring drained
        // regions first. Render clients retry on a subsequent frame when full.
        StagingClaim claimStaging(size_t bytes);

        // Retires regions whose copies have finished. `blocking` waits for the oldest
        // rather than giving up on it, which is what an allocation does when it must.
        // Returns false when there was nothing left to retire.
        bool retireStaging(bool blocking);

        CudaManager* m_cuda = nullptr;
        VoxelDecoder m_decoder;

        GpuBitstreamCache* m_cache = nullptr;

        // The fallback when there is no cache, and the target of an uncached decode.
        CUdeviceptr m_dContainer = 0;
        size_t      m_containerCapacity = 0;
        CUevent     m_containerDone = nullptr;
        CUstream    m_containerStream = nullptr;

        uint8_t*    m_stagingBase = nullptr;
        size_t      m_stagingCapacity = 0;

        // kStagingEvents page-index blocks, indexed by the owning region's event.
        CUdeviceptr m_dPageIndices = 0;

        // Counts every byte ever handed out, wrap padding included, so that
        // `m_stagingWritten - region.writtenAt > capacity` is an exact liveness test --
        // the same accounting GpuBitstreamCache uses for the VRAM ring.
        uint64_t m_stagingWritten = 0;

        std::deque<StagingRegion> m_stagingLive;
        std::deque<uint32_t>      m_stagingFree;     // event indices
        CUevent                   m_stagingEvents[kStagingEvents] = {};

        uint64_t m_decodes = 0;
        uint64_t m_chunksDecoded = 0;
        uint64_t m_rawDecodes = 0;
        uint64_t m_pagesCleared = 0;

        uint64_t m_chunksSkipped = 0;
        uint64_t m_cacheHits = 0;
        uint64_t m_uploads = 0;
        uint64_t m_uploadedBytes = 0;
        uint64_t m_stagingWaits = 0;
        uint64_t m_stagingDeferrals = 0;
        Pressure m_pressure = Pressure::Wait;
        bool m_deferred = false;
    };

}
