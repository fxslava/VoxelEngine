#include "compute/svo/sectorCodec.h"
#include "core/profiler.h"

#include "compute/streaming/packetContainer.h"
#include "compute/streaming/voxelPacket.h"
#include "core/logger.h"

#include <atomic>
#include <cstdlib>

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
            CUDA_CHECK(cuCtxSynchronize());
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
            CUDA_CHECK(cuMemcpyDtoDAsync(dst, src, SVO_PAGE_VOXELS, stream));
        }

        m_raw = (request.storage == VoxelStorageMode::Raw || sectorCodecBypassed())
             && request.cls == BitstreamClass::Voxelized;

        if (m_raw) {
            CUDA_CHECK(cuMemcpyDtoHAsync(m_pinnedPayload, m_dGather,
                                         static_cast<size_t>(count) * SVO_PAGE_VOXELS, stream));
            CUDA_CHECK(cuEventRecord(m_event, stream));

            m_stage   = Stage::ReadingRaw;
            m_request = request;
            m_stream  = stream;
            m_payloadBytes = 0;
            return true;
        }

        if (!m_encoder.encodeVolumetric(m_dGather, count, stream, request.occupancy)) {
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

        const CUresult ready = cuEventQuery(m_event);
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

        ++m_encodes;
        m_chunksEncoded += count;
        return Poll::Completed;
    }

    SectorEncoder::Poll SectorEncoder::drain() {
        Poll result = Poll::Idle;
        while (m_stage != Stage::Idle) {
            result = poll();
            if (result == Poll::Completed || result == Poll::Failed) return result;
            cuStreamSynchronize(m_stream ? m_stream : m_cuda->getMainStream());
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

    bool SectorDecoder::initialize(CudaManager* cuda) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_cuda = cuda;
        if (!m_decoder.initialize(cuda)) {
            LOG_ERROR("[SectorDecoder] VoxelDecoder init failed.");
            return false;
        }

        CUDA_CHECK(cuMemAlloc(&m_dPageIndices,
                              static_cast<size_t>(kPagesPerSector) * sizeof(uint32_t)));
        return true;
    }

    void SectorDecoder::destroy() {
        if (m_cuda && m_cuda->isAvailable()) CUDA_CHECK(cuCtxSynchronize());

        if (m_dContainer)   { cuMemFree(m_dContainer);   m_dContainer = 0; }
        if (m_dPageIndices) { cuMemFree(m_dPageIndices); m_dPageIndices = 0; }
        m_containerCapacity = 0;

        m_decoder.destroy();
        m_cuda = nullptr;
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
        if (!m_cuda || !container || bytes == 0 || !pageIndices) return false;
        if (count == 0 || count > kPagesPerSector) return false;
        if (poolBase == 0) return false;

        {
            PROFILE_CPU("codec: clear destinations");
            if (!clearDestinations(poolBase, pageIndices, count, stream)) return false;
        }

        if (compute::streaming::containerFormat(container, bytes) == compute::VOXEL_FORMAT_RAW) {
            return decodeRaw(container, bytes, poolBase, pageIndices, count, stream);
        }

        if (m_containerCapacity < bytes) {
            PROFILE_CPU("codec: grow staging");
            if (m_dContainer) cuMemFree(m_dContainer);
            CUDA_CHECK(cuMemAlloc(&m_dContainer, bytes));
            m_containerCapacity = bytes;
        }

        {
            // THE DIRECTSTORAGE CANDIDATE. `container` is PAGEABLE host memory -- it came
            // out of a std::vector in the sector store -- so this is not really async: the
            // driver has to stage it through a pinned bounce buffer before the copy can be
            // queued, and the host blocks while that happens. The bytes came off disk, went
            // into CPU RAM, and are now going to VRAM; only the last hop is visible here.
            PROFILE_CPU("codec: upload container");
            CUDA_CHECK(cuMemcpyHtoDAsync(m_dContainer, container, bytes, stream));
            CUDA_CHECK(cuMemcpyHtoDAsync(m_dPageIndices, pageIndices,
                                         static_cast<size_t>(count) * sizeof(uint32_t), stream));
        }

        {
            PROFILE_CPU("codec: launch");
            m_decoder.decodeBatchAsync(m_dContainer, poolBase, count, m_dPageIndices, stream);
        }

        ++m_decodes;
        m_chunksDecoded += count;
        return true;
    }

    bool SectorDecoder::decodeRaw(const uint8_t* container, size_t bytes,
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

        if (views.size() != count) {
            LOG_ERROR("[SectorDecoder] A raw container holds {} chunk(s) against {} destination "
                      "page(s); refusing rather than pairing them off.", views.size(), count);
            return false;
        }

        for (uint32_t i = 0; i < count; ++i) {
            if (views[i].bytes != SVO_PAGE_VOXELS) {
                LOG_ERROR("[SectorDecoder] Raw chunk {} (slot {}) is {} bytes and a page is {}.",
                          i, views[i].slot, views[i].bytes, SVO_PAGE_VOXELS);
                return false;
            }

            CUDA_CHECK(cuMemcpyHtoDAsync(
                poolBase + static_cast<size_t>(pageIndices[i]) * SVO_PAGE_VOXELS,
                views[i].data, SVO_PAGE_VOXELS, stream));
        }

        if (m_rawDecodes == 0) {
            LOG_WARN("[SectorDecoder] Serving pages from RAW containers -- the decoder kernel "
                     "is not being launched for them.");
        }

        ++m_decodes;
        ++m_rawDecodes;
        m_chunksDecoded += count;
        return true;
    }

}
