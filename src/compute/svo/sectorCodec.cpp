#include "compute/svo/sectorCodec.h"
#include "compute/svo/cudaTransferTrace.h"
#include "compute/streaming/stagingRing.h"
#include "core/profiler.h"

#include "compute/streaming/packetContainer.h"
#include "compute/streaming/voxelPacket.h"
#include "core/logger.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace compute::svo {
    namespace {
        constexpr size_t kSectorPayloadCapacity =
            sizeof(VoxelBitstreamHeader)
            + static_cast<size_t>(kPagesPerSector) * sizeof(VoxelChunkTOCEntry)
            + static_cast<size_t>(kPagesPerSector) * SVO_PAGE_VOXELS * sizeof(uint16_t);

        constexpr uint16_t kRawPayloadCount = static_cast<uint16_t>(SVO_PAGE_VOXELS / 2);

        static_assert(SVO_PAGE_VOXELS % 2 == 0,
                      "a raw block is counted in uint16 words, as every block is");
        static_assert(static_cast<size_t>(kRawPayloadCount) * 2u == SVO_PAGE_VOXELS,
                      "a page must not be longer than one TOC entry's payload count can say");
        static_assert(static_cast<size_t>(kPagesPerSector) * SVO_PAGE_VOXELS
                          <= kSectorPayloadCapacity,
                      "the bypass lands a full sector of raw pages in the pinned staging buffer");

        // CUDA classifies seeds and volumes with atomic appends. Their order
        // depends on warp scheduling. The decoder ORs the seeds into a mask
        // and groups volumes by density, so both lists can be sorted without
        // moving any of the wavefront-ordered masks or density bytes.
        template<typename Record, size_t Capacity>
        bool sortRecords(uint8_t* bytes, size_t count) {
            if (count > Capacity) return false;
            if (count < 2) return true;
            // A volume record may only be two-byte aligned.
            Record scratch[Capacity];
            std::memcpy(scratch, bytes, count * sizeof(Record));
            std::sort(scratch, scratch + count);
            std::memcpy(bytes, scratch, count * sizeof(Record));
            return true;
        }

        bool canonicalizeSector(uint8_t* data, size_t bytes, uint32_t count) {
            std::vector<streaming::ContainerChunkView> chunks;
            if (streaming::readContainer(data, bytes, chunks) != streaming::ContainerStatus::Ok ||
                chunks.size() != count || streaming::containerFormat(data, bytes) != VOXEL_FORMAT_CA)
                return false;

            for (const auto& chunk : chunks) {
                auto* base = data + (chunk.data - data);
                if (!sortRecords<uint16_t, VoxelEncoder::MAX_SEEDS_PER_CHUNK>(base, chunk.seedCount))
                    return false;
                if (chunk.volumeCount) {
                    const size_t offset = (size_t(chunk.seedCount) + chunk.payloadCount) * 2u;
                    if (chunk.volumeOffset != offset ||
                        !sortRecords<uint32_t, VoxelEncoder::MAX_VOLUMES_PER_CHUNK>(
                            base + offset, chunk.volumeCount))
                        return false;
                }
            }
            return true;
        }

        std::atomic<bool>& bypassFlag() {
            static std::atomic<bool> flag{ std::getenv("DX12_RAW_CODEC") != nullptr };
            return flag;
        }
    }

    void setSectorCodecBypass(bool enabled) {
        if (bypassFlag().exchange(enabled) == enabled) return;

        LOG_WARN("[SectorCodec] Compression bypass {}. Sector containers written from now on "
                 "carry RAW pages ({} B each against ~11 KiB encoded); containers already "
                 "stored keep the format they were written in.",
                 enabled ? "ON -- THIS IS A DIAGNOSTIC MODE" : "off", SVO_PAGE_VOXELS);
    }

    bool sectorCodecBypassed() { return bypassFlag().load(std::memory_order_relaxed); }

    bool SectorEncoder::initialize(CudaManager* cuda) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_cuda = cuda;

        if (!m_encoder.initialize(cuda, kPagesPerSector)) {
            LOG_ERROR("[SectorEncoder] VoxelEncoder init failed for a batch of {}.",
                      kPagesPerSector);
            return false;
        }

        CUDA_CHECK(cuMemAlloc(&m_dGather,
                              static_cast<size_t>(kPagesPerSector) * SVO_PAGE_VOXELS));

        m_pinnedPayloadCapacity = kSectorPayloadCapacity;
        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedHeader),
                                  sizeof(VoxelBitstreamHeader)));
        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedCounters),
                                  3ull * kPagesPerSector * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_pinnedPayload),
                                  m_pinnedPayloadCapacity));
        CUDA_CHECK(cuEventCreate(&m_event, CU_EVENT_DISABLE_TIMING));

        LOG_INFO("[SectorEncoder] Ready: {} pages per batch, {:.1f} MiB gather scratch, "
                 "{:.1f} MiB pinned staging.",
                 kPagesPerSector,
                 (kPagesPerSector * (double)SVO_PAGE_VOXELS) / (1024.0 * 1024.0),
                 m_pinnedPayloadCapacity / (1024.0 * 1024.0));
        return true;
    }

    void SectorEncoder::destroy() {
        if (m_cuda && m_cuda->isAvailable()) {
            if (m_stage != Stage::Idle) drain();
            if (m_event) CUDA_CHECK(traffic::eventSync(traffic::Staging, 1001, m_event));
        }

        if (m_event) { cuEventDestroy(m_event); m_event = nullptr; }
        if (m_dGather) { cuMemFree(m_dGather); m_dGather = 0; }

        if (m_pinnedHeader)   { cuMemFreeHost(m_pinnedHeader);   m_pinnedHeader = nullptr; }
        if (m_pinnedCounters) { cuMemFreeHost(m_pinnedCounters); m_pinnedCounters = nullptr; }
        if (m_pinnedPayload)  { cuMemFreeHost(m_pinnedPayload);  m_pinnedPayload = nullptr; }
        m_pinnedPayloadCapacity = 0;

        m_encoder.destroy();
        m_stage = Stage::Idle;
        m_cuda = nullptr;
    }

    bool SectorEncoder::begin(const SectorEncodeRequest& request, CUstream stream) {
        if (!m_cuda) return false;
        if (m_stage != Stage::Idle) return false;
        if (!stream) stream = m_cuda->getMainStream();
        if (!stream || !m_event) return false;
        // A cancelled or failed gather may still own the encoder's input.
        CUDA_CHECK(traffic::wait(traffic::Staging, 1002, stream, m_event, 0));

        const uint32_t count = static_cast<uint32_t>(request.pageIndices.size());
        if (count == 0 || count > kPagesPerSector) return false;
        if (request.poolBase == 0) return false;

        if (compute::streaming::popcount64(request.occupancy) != count) {
            LOG_ERROR("[SectorEncoder] Sector {} of LOD{}: {} pages against an occupancy of {} "
                      "bits. Refusing -- the container would decode into the wrong cells.",
                      request.sectorIndex, request.lod, count,
                      compute::streaming::popcount64(request.occupancy));
            ++m_failures;
            return false;
        }

        for (uint32_t i = 0; i < count; ++i) {
            const CUdeviceptr src =
                request.poolBase + static_cast<size_t>(request.pageIndices[i]) * SVO_PAGE_VOXELS;
            const CUdeviceptr dst = m_dGather + static_cast<size_t>(i) * SVO_PAGE_VOXELS;
            CUDA_CHECK(traffic::d2d(traffic::Staging, 1003, dst, src, SVO_PAGE_VOXELS, stream));
        }

        m_raw = (request.storage == VoxelStorageMode::Raw || sectorCodecBypassed())
             && request.cls == BitstreamClass::Voxelized;

        if (m_raw) {
            CUDA_CHECK(traffic::d2h(traffic::Staging, 1004, m_pinnedPayload, m_dGather,
                                         static_cast<size_t>(count) * SVO_PAGE_VOXELS, stream));
            CUDA_CHECK(cuEventRecord(m_event, stream));

            m_stage   = Stage::ReadingRaw;
            m_request = request;
            m_stream  = stream;
            m_payloadBytes = 0;
            return true;
        }

        if (!m_encoder.encodeVolumetric(m_dGather, count, stream, request.occupancy)) {
            CUDA_CHECK(cuEventRecord(m_event, stream));
            LOG_ERROR("[SectorEncoder] encodeVolumetric refused sector {} of LOD{} ({} pages).",
                      request.sectorIndex, request.lod, count);
            ++m_failures;
            return false;
        }

        m_encoder.issueHeaderReadbackAsync(m_pinnedHeader, stream);
        m_encoder.issueOverflowReadbackAsync(&m_pinnedCounters[0],
                                             &m_pinnedCounters[kPagesPerSector],
                                             &m_pinnedCounters[2 * kPagesPerSector],
                                             count, stream);
        CUDA_CHECK(cuEventRecord(m_event, stream));

        m_stage   = Stage::ReadingHeader;
        m_request = request;
        m_stream  = stream;
        m_payloadBytes = 0;
        return true;
    }

    SectorEncoder::Poll SectorEncoder::poll() {
        if (m_stage == Stage::Idle) return Poll::Idle;

        const CUresult ready = traffic::poll(traffic::Staging, 1005, m_event);
        if (ready == CUDA_ERROR_NOT_READY) return Poll::Running;
        if (ready != CUDA_SUCCESS) {
            LOG_ERROR("[SectorEncoder] Event query failed for sector {} of LOD{}; abandoning.",
                      m_request.sectorIndex, m_request.lod);
            ++m_failures;
            return Poll::Failed;
        }

        const uint32_t count = static_cast<uint32_t>(m_request.pageIndices.size());

        if (m_stage == Stage::ReadingRaw) {
            if (!buildRawContainer()) {
                ++m_failures;
                return Poll::Failed;
            }
            ++m_encodes;
            m_chunksEncoded += count;
            return Poll::Completed;
        }

        if (m_stage == Stage::ReadingHeader) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t seeds    = m_pinnedCounters[i];
                const uint32_t payloads = m_pinnedCounters[kPagesPerSector + i];
                const uint32_t volumes  = m_pinnedCounters[2 * kPagesPerSector + i];
                if (seeds || payloads || volumes) {
                    LOG_ERROR("[SectorEncoder] Sector {} of LOD{}, batch entry {} overflowed the "
                              "encoder's scratch (seed {}, payload {}, volume {}); refusing to "
                              "store a lossy sector.",
                              m_request.sectorIndex, m_request.lod, i, seeds, payloads, volumes);
                    ++m_failures;
                    return Poll::Failed;
                }
            }

            const uint32_t bytes = m_pinnedHeader->totalSizeBytes;
            if (bytes == 0 || bytes > m_pinnedPayloadCapacity) {
                LOG_ERROR("[SectorEncoder] Sector {} of LOD{} reported {} bytes, which is 0 or "
                          "past the {}-byte staging buffer.",
                          m_request.sectorIndex, m_request.lod, bytes, m_pinnedPayloadCapacity);
                ++m_failures;
                return Poll::Failed;
            }

            m_payloadBytes = bytes;
            m_encoder.issueBitstreamReadbackAsync(m_pinnedPayload, bytes, m_stream);
            CUDA_CHECK(cuEventRecord(m_event, m_stream));
            m_stage = Stage::ReadingPayload;
            return Poll::Running;
        }

        if (m_request.canonicalRecords && !canonicalizeSector(m_pinnedPayload, m_payloadBytes, count)) {
            LOG_ERROR("[SectorEncoder] Invalid CA records in sector {} of LOD{}.",
                      m_request.sectorIndex, m_request.lod);
            ++m_failures;
            return Poll::Failed;
        }
        ++m_encodes;
        m_chunksEncoded += count;
        return Poll::Completed;
    }

    SectorEncoder::Poll SectorEncoder::drain() {
        Poll result = Poll::Idle;
        while (m_stage != Stage::Idle) {
            result = poll();
            if (result == Poll::Completed || result == Poll::Failed) return result;
            if (traffic::eventSync(traffic::Staging, 1006, m_event) != CUDA_SUCCESS) return Poll::Failed;
        }
        return result;
    }

    bool SectorEncoder::buildRawContainer() {
        const uint32_t count = static_cast<uint32_t>(m_request.pageIndices.size());

        std::vector<compute::streaming::ContainerChunkView> views;
        views.reserve(count);

        uint32_t index = 0;
        for (uint32_t slot = 0; slot < kPagesPerSector && index < count; ++slot) {
            if ((m_request.occupancy & (1ull << slot)) == 0) continue;

            compute::streaming::ContainerChunkView view;
            view.slot         = slot;
            view.seedCount    = 0;
            view.payloadCount = kRawPayloadCount;
            view.volumeCount  = 0;
            view.volumeOffset = 0;
            view.bytes        = SVO_PAGE_VOXELS;
            view.data         = m_pinnedPayload + static_cast<size_t>(index) * SVO_PAGE_VOXELS;

            views.push_back(view);
            ++index;
        }

        const compute::streaming::ContainerStatus status =
            compute::streaming::buildContainer(views, m_rawContainer, compute::VOXEL_FORMAT_RAW);

        if (status != compute::streaming::ContainerStatus::Ok) {
            LOG_ERROR("[SectorEncoder] Sector {} of LOD{}: the raw container would not build ({}).",
                      m_request.sectorIndex, m_request.lod,
                      compute::streaming::toString(status));
            return false;
        }

        m_payloadBytes = static_cast<uint32_t>(m_rawContainer.size());
        return true;
    }

    void SectorEncoder::finish() {
        m_stage = Stage::Idle;
        m_stream = nullptr;
        m_payloadBytes = 0;
        m_raw = false;
        m_rawContainer.clear();
        m_request = SectorEncodeRequest{};
    }

    bool SectorDecoder::initialize(CudaManager* cuda, Pressure pressure) {
        m_pressure = pressure;
        m_stagingWaits = m_stagingDeferrals = 0;
        m_deferred = false;
        if (!cuda || !cuda->isAvailable()) return false;

        m_cuda = cuda;
        if (!m_decoder.initialize(cuda)) {
            LOG_ERROR("[SectorDecoder] VoxelDecoder init failed.");
            return false;
        }

        // PAGE-LOCKED, AND THAT IS THE POINT. cuMemcpyHtoDAsync out of an ordinary
        // std::vector is not async at all: the driver has to copy the bytes into a pinned
        // bounce buffer of its own before it can queue the DMA, and the host blocks while
        // that happens. Measured on voxelized_rebake.scene, that block was 2.7 ms per
        // sector against a 0.008 ms launch and a 0.40 ms decode -- 98% of the dispatch.
        if (cuEventCreate(&m_containerDone, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) return false;
        m_stagingCapacity = kStagingRingBytes;

        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_stagingBase),
                                  m_stagingCapacity));
        CUDA_CHECK(cuMemAlloc(&m_dPageIndices, kStagingEvents * kPageIndexBytes));

        if (!m_stagingBase || !m_dPageIndices) {
            LOG_ERROR("[SectorDecoder] Could not page-lock {:.1f} MiB of staging; every upload "
                      "would fall back to a blocking pageable copy.",
                      m_stagingCapacity / (1024.0 * 1024.0));
            return false;
        }

        for (uint32_t i = 0; i < kStagingEvents; ++i) {
            CUDA_CHECK(cuEventCreate(&m_stagingEvents[i], CU_EVENT_DISABLE_TIMING));
            m_stagingFree.push_back(i);
        }

        m_stagingWritten = 0;

        // Worth a line because it is per-DECODER and there are several -- one per voxel
        // layer plus the density, coarse and brush pagers -- so the page-locked footprint
        // is a multiple of this, not this.
        LOG_INFO("[SectorDecoder] Ready: {:.1f} MiB pinned staging ring, {} outstanding "
                 "region(s).",
                 m_stagingCapacity / (1024.0 * 1024.0), kStagingEvents);
        return true;
    }

    bool SectorDecoder::reserveTransfer(size_t bytes) {
        if (bytes <= m_containerCapacity) return true;
        if (!m_cuda || bytes > m_stagingCapacity - kPageIndexBytes) return false;
        if (m_dContainer && m_pressure == Pressure::Defer
            && traffic::poll(traffic::Staging, 1007, m_containerDone) != CUDA_SUCCESS) {
            m_deferred = true;
            ++m_stagingDeferrals;
            return false;
        }
        CUdeviceptr next = 0;
        if (cuMemAlloc(&next, bytes) != CUDA_SUCCESS) return false;
        if (m_dContainer) {
            if (m_pressure == Pressure::Wait) CUDA_CHECK(traffic::eventSync(traffic::Staging, 1008, m_containerDone));
            CUDA_CHECK(cuMemFree(m_dContainer));
        }
        m_dContainer = next;
        m_containerCapacity = bytes;
        return true;
    }

    void SectorDecoder::destroy() {
        // Every transfer and consumer, including raw copies, owns a staging event.
        // Retiring those events is sufficient even when other GPU queues are busy.
        if (m_cuda && m_cuda->isAvailable()) while (retireStaging(true)) {}
        if (m_containerDone) { cuEventDestroy(m_containerDone); m_containerDone = nullptr; }
        m_containerStream = nullptr;

        if (m_dContainer) { cuMemFree(m_dContainer); m_dContainer = 0; }
        m_containerCapacity = 0;

        for (CUevent& event : m_stagingEvents) {
            if (event) { cuEventDestroy(event); event = nullptr; }
        }
        if (m_dPageIndices) { cuMemFree(m_dPageIndices);      m_dPageIndices = 0; }
        if (m_stagingBase)  { cuMemFreeHost(m_stagingBase);   m_stagingBase = nullptr; }

        m_stagingLive.clear();
        m_stagingFree.clear();
        m_stagingWritten = 0;
        m_stagingCapacity = 0;

        m_cache = nullptr;
        m_decoder.destroy();
        m_cuda = nullptr;
    }

    bool SectorDecoder::retireStaging(bool blocking) {
        if (m_stagingLive.empty()) return false;

        const StagingRegion& oldest = m_stagingLive.front();
        CUevent done = m_stagingEvents[oldest.event];

        if (traffic::poll(traffic::Staging, 1009, done) == CUDA_ERROR_NOT_READY) {
            if (!blocking) return false;

            // The host has run further ahead of the stream than the ring is deep. Waiting
            // here is correct but it is also the symptom worth watching: a rising
            // stagingWaits means the ring is too small for the queue, not that the copies
            // are slow.
            PROFILE_CPU("codec: staging wait");
            CUDA_CHECK(traffic::eventSync(traffic::Staging, 1010, done));
            ++m_stagingWaits;
        }

        m_stagingFree.push_back(oldest.event);
        m_stagingLive.pop_front();
        return true;
    }

    SectorDecoder::StagingClaim SectorDecoder::claimStaging(size_t bytes) {
        StagingClaim claim;
        if (!m_stagingBase || m_stagingCapacity == 0) return claim;

        const size_t need = (bytes + 255ull) & ~255ull;
        if (need > m_stagingCapacity) return claim;

        // Free what has already drained, without ever blocking: the common case is that
        // everything queued a frame ago is long since done.
        while (retireStaging(false)) {}

        uint64_t start = 0;
        while (!streaming::tryClaimStaging(m_stagingCapacity, need, !m_stagingFree.empty(),
                    !m_stagingLive.empty(), m_stagingLive.empty() ? 0 : m_stagingLive.front().writtenAt,
                    m_stagingWritten, start)) {
            if (m_pressure == Pressure::Defer || !retireStaging(true)) {
                ++m_stagingDeferrals;
                m_deferred = true;
                return claim;
            }
        }
        const size_t offset = static_cast<size_t>(start % m_stagingCapacity);

        const uint32_t event = m_stagingFree.front();
        m_stagingFree.pop_front();

        m_stagingLive.push_back(StagingRegion{ start, event });

        claim.host         = m_stagingBase + offset;
        claim.dPageIndices = m_dPageIndices + static_cast<size_t>(event) * kPageIndexBytes;
        claim.done         = m_stagingEvents[event];
        claim.valid        = true;
        return claim;
    }

    bool SectorDecoder::clearDestinations(CUdeviceptr poolBase, const uint32_t* pageIndices,
                                          uint32_t count, CUstream stream) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t run = 1;
            while (i + run < count && pageIndices[i + run] == pageIndices[i] + run) ++run;

            const CUdeviceptr dst =
                poolBase + static_cast<size_t>(pageIndices[i]) * SVO_PAGE_VOXELS;

            if (cuMemsetD8Async(dst, 0, static_cast<size_t>(run) * SVO_PAGE_VOXELS, stream)
                != CUDA_SUCCESS) {
                LOG_ERROR("[SectorDecoder] Could not clear {} destination page(s) from page {}; "
                          "refusing to decode into a buffer this decoder cannot fully define.",
                          run, pageIndices[i]);
                return false;
            }

            i += run - 1;
        }

        m_pagesCleared += count;
        return true;
    }

    bool SectorDecoder::decode(const uint8_t* container, size_t bytes,
                               CUdeviceptr poolBase, const uint32_t* pageIndices,
                               uint32_t count, CUstream stream) {
        SectorDecodeRequest request;
        request.hostContainer = container;
        request.bytes         = bytes;
        request.poolBase      = poolBase;
        request.pageIndices   = pageIndices;
        request.count         = count;

        // Every chunk. The mask is clamped to the container's own chunk count inside
        // decode(), so a caller naming more destinations than the container holds keeps
        // exactly the behaviour it had before the mask existed.
        request.chunkMask     = ~0ull;

        return decode(request, stream);
    }

    bool SectorDecoder::decode(const SectorDecodeRequest& request, CUstream stream) {
        m_deferred = false;
        if (!m_cuda) return false;
        if (!stream) stream = m_cuda->getMainStream();
        if (!stream || request.bytes == 0 || !request.pageIndices) return false;
        if (request.count == 0 || request.count > kPagesPerSector) return false;
        if (request.poolBase == 0) return false;

        const bool fromHost = request.hostContainer != nullptr;
        if (fromHost == (request.deviceContainer != 0)) {
            LOG_ERROR("[SectorDecoder] A decode named {} source(s) of bytes; it takes exactly "
                      "one, a host pointer or a device one.", fromHost ? 2 : 0);
            return false;
        }

        uint32_t containerChunks = request.containerChunks;
        if (containerChunks == 0) {
            if (!fromHost) {
                LOG_ERROR("[SectorDecoder] A container already in VRAM has to be told how many "
                          "chunks it holds. Reading its header back would need a sync, which "
                          "is the whole of what this path exists to avoid.");
                return false;
            }
            if (request.bytes < sizeof(VoxelBitstreamHeader)) return false;
            containerChunks =
                reinterpret_cast<const VoxelBitstreamHeader*>(request.hostContainer)->chunkCount;
        }

        if (containerChunks == 0 || containerChunks > kPagesPerSector) {
            LOG_ERROR("[SectorDecoder] A container claims {} chunk(s) and a sector holds at "
                      "most {}.", containerChunks, kPagesPerSector);
            return false;
        }

        const uint64_t inRange =
            (containerChunks >= 64) ? ~0ull : ((1ull << containerChunks) - 1ull);
        const uint64_t mask = request.chunkMask & inRange;

        const uint32_t kept = static_cast<uint32_t>(compute::streaming::popcount64(mask));
        if (kept == 0) return false;

        // pageIndices is indexed by the RANK of a kept bit, so more kept chunks than
        // destinations would have the kernel read past the end of the caller's array and
        // scatter pages wherever it landed. FEWER is allowed and is not an error: the
        // surplus destinations stay cleared, which is what an over-long destination list
        // got before the mask existed.
        if (kept > request.count) {
            LOG_ERROR("[SectorDecoder] A mask keeps {} chunk(s) against {} destination page(s); "
                      "refusing rather than reading past the caller's array.",
                      kept, request.count);
            return false;
        }

        {
            PROFILE_CPU("codec: clear destinations");
            if (!clearDestinations(request.poolBase, request.pageIndices, request.count,
                                   stream)) {
                return false;
            }
        }

        if (fromHost
            && compute::streaming::containerFormat(request.hostContainer, request.bytes)
                   == compute::VOXEL_FORMAT_RAW) {
            return decodeRaw(request.hostContainer, request.bytes, mask,
                             request.poolBase, request.pageIndices, request.count, stream);
        }

        // ASK THE CACHE BEFORE CLAIMING ANY STAGING. A hit needs room for the page indices
        // and nothing else -- reserving a whole container's worth first would let 71% of
        // decodes, the ones that upload nothing, still consume the ring at the rate of the
        // ones that do.
        CUdeviceptr dContainer = request.deviceContainer;

        const bool cacheable = dContainer == 0
                            && request.cacheKey != 0
                            && m_cache != nullptr
                            && m_cache->isReady();

        if (cacheable) {
            size_t   cachedBytes  = 0;
            uint32_t cachedChunks = 0;
            const CUdeviceptr resident = m_cache->find(request.cacheKey, cachedBytes,
                                                       cachedChunks);

            if (resident != 0 && cachedBytes != request.bytes) {
                // The store rewrote this sector under a name the cache already knew --
                // splicing a bake into it does exactly that. What is in VRAM is then not
                // what the caller is holding, so it is not an answer to this decode.
                m_cache->invalidate(request.cacheKey);
            } else if (resident != 0) {
                m_cache->waitForAccess(stream);
                dContainer = resident;
                ++m_cacheHits;
            }
        }

        const bool uploading = dContainer == 0;

        // The page indices are uint32 and follow the container, so the split has to be
        // aligned -- a container of odd length would otherwise hand them a misaligned
        // pointer.
        const size_t pageOffset = uploading ? ((request.bytes + 255ull) & ~255ull) : 0u;
        const size_t stagingNeed = pageOffset + kPageIndexBytes;

        const StagingClaim slot = claimStaging(stagingNeed);
        if (!slot.valid) {
            if (m_deferred) return false;
            LOG_ERROR("[SectorDecoder] Could not stage {} byte(s) in a {} byte pinned ring; "
                      "refusing rather than uploading from pageable memory, which is the "
                      "stall this path exists to remove.", stagingNeed, m_stagingCapacity);
            return false;
        }

        if (uploading) {
            PROFILE_CPU("codec: upload container");
            std::memcpy(slot.host, request.hostContainer, request.bytes);

            if (cacheable) {
                dContainer = m_cache->upload(request.cacheKey, slot.host, request.bytes,
                                             containerChunks, stream);
            }

            if (dContainer == 0) {
                // No cache, or the cache refused. The decoder's own transfer buffer, still
                // fed out of pinned memory: this path is what the GpuBitstreamCache
                // replaces, not a second implementation of it.
                // Reusing the decoder's one scratch container across queues needs an
                // ordering edge even when their pinned input regions are disjoint.
                if (m_containerStream && m_containerStream != stream)
                    CUDA_CHECK(traffic::wait(traffic::Staging, 1011, stream, m_containerDone, 0));
                if (m_containerCapacity < request.bytes) {
                    PROFILE_CPU("codec: grow staging");
                    if (!reserveTransfer(request.bytes)) return false;
                }

                CUDA_CHECK(traffic::h2d(traffic::Staging, 1012, m_dContainer, slot.host, request.bytes, stream));
                dContainer = m_dContainer;
            }

            ++m_uploads;
            m_uploadedBytes += request.bytes;
        }

        // The page indices sit after the container in the same region, so the one event
        // recorded below covers both copies.
        uint32_t* pinnedPages = reinterpret_cast<uint32_t*>(slot.host + pageOffset);

        std::memcpy(pinnedPages, request.pageIndices,
                    static_cast<size_t>(kept) * sizeof(uint32_t));
        CUDA_CHECK(traffic::h2d(traffic::Staging, 1013, slot.dPageIndices, pinnedPages,
                                     static_cast<size_t>(kept) * sizeof(uint32_t), stream));

        {
            PROFILE_CPU("codec: launch");
            m_decoder.decodeBatchAsync(dContainer, request.poolBase, containerChunks,
                                       slot.dPageIndices, stream, mask);
        }

        if (dContainer == m_dContainer) {
            CUDA_CHECK(cuEventRecord(m_containerDone, stream));
            m_containerStream = stream;
        }
        CUDA_CHECK(cuEventRecord(slot.done, stream));

        // The cache is told which stream read the region so a later upload recycling it
        // can fence against that stream rather than race it.
        if (cacheable && m_cache) m_cache->noteRead(request.cacheKey, stream);

        ++m_decodes;
        m_chunksDecoded += kept;
        m_chunksSkipped += (containerChunks - kept);
        return true;
    }

    bool SectorDecoder::decodeRaw(const uint8_t* container, size_t bytes, uint64_t chunkMask,
                                  CUdeviceptr poolBase, const uint32_t* pageIndices,
                                  uint32_t count, CUstream stream) {
        std::vector<compute::streaming::ContainerChunkView> views;
        const compute::streaming::ContainerStatus status =
            compute::streaming::readContainer(container, bytes, views);

        if (status != compute::streaming::ContainerStatus::Ok) {
            LOG_ERROR("[SectorDecoder] A raw container would not parse ({}).",
                      compute::streaming::toString(status));
            return false;
        }

        // Raw pages are memcpy'd rather than decoded, so the mask is honoured here instead
        // of in the kernel -- but it means the same thing and is indexed the same way.
        uint32_t written = 0;
        for (uint32_t i = 0; i < static_cast<uint32_t>(views.size()); ++i) {
            if (((chunkMask >> i) & 1ull) == 0ull) continue;

            if (written >= count) {
                LOG_ERROR("[SectorDecoder] A raw container's mask keeps more chunks than the "
                          "{} destination page(s) named.", count);
                return false;
            }

            if (views[i].bytes != SVO_PAGE_VOXELS) {
                LOG_ERROR("[SectorDecoder] Raw chunk {} (slot {}) is {} bytes and a page is {}.",
                          i, views[i].slot, views[i].bytes, SVO_PAGE_VOXELS);
                return false;
            }

            const auto slot = claimStaging(SVO_PAGE_VOXELS);
            if (!slot.valid) return false;
            std::memcpy(slot.host, views[i].data, SVO_PAGE_VOXELS);
            const auto copied = traffic::h2d(traffic::Staging, 1014,
                poolBase + static_cast<size_t>(pageIndices[written]) * SVO_PAGE_VOXELS,
                slot.host, SVO_PAGE_VOXELS, stream);
            if (cuEventRecord(slot.done, stream) != CUDA_SUCCESS || copied != CUDA_SUCCESS)
                return false;
            ++written;
        }

        if (written == 0) return false;

        if (m_rawDecodes == 0) {
            LOG_WARN("[SectorDecoder] Serving pages from RAW containers -- the decoder kernel "
                     "is not being launched for them.");
        }

        ++m_decodes;
        ++m_rawDecodes;
        m_chunksDecoded += written;
        m_chunksSkipped += static_cast<uint32_t>(views.size()) - written;
        return true;
    }

}
