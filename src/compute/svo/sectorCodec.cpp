#include "compute/svo/sectorCodec.h"

#include "compute/streaming/voxelPacket.h"   // popcount64
#include "core/logger.h"

namespace compute::svo {

    namespace {
        /// Worst case a full sector's container can reach: every chunk
        /// incompressible. 24 + 64*20 + 64*65536 = 4,195,608 bytes. Sized for it
        /// rather than for the observed size because reallocating pinned memory
        /// mid-tick is a synchronising driver call in disguise.
        constexpr size_t kSectorPayloadCapacity =
            sizeof(VoxelBitstreamHeader)
            + static_cast<size_t>(kPagesPerSector) * sizeof(VoxelChunkTOCEntry)
            + static_cast<size_t>(kPagesPerSector) * SVO_PAGE_VOXELS * sizeof(uint16_t);
    }

    // ── SectorEncoder ───────────────────────────────────────────────────────

    bool SectorEncoder::initialize(CudaManager* cuda) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_cuda = cuda;

        // THE BATCH SIZE IS THE WHOLE POINT. Shift 21 initialised this with 1.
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
        // The device is not idle by the time we get here: the pinned buffers are
        // the destination of copies this class issued and the gather scratch is
        // being read by kernels queued on somebody's stream. Freeing either under
        // a running copy is an access violation INSIDE THE DRIVER at exit, with no
        // stack pointing anywhere near here -- exactly the shutdown crash
        // densityPager.cpp's destroy() documents at length.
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
        if (m_stage != Stage::Idle) return false;      // single-flight (design.md R4)

        const uint32_t count = static_cast<uint32_t>(request.pageIndices.size());
        if (count == 0 || count > kPagesPerSector) return false;
        if (request.poolBase == 0) return false;

        // The occupancy and the batch must agree, or the container pairs chunks
        // with other chunks' cells on every decode. encodeVolumetric() refuses a
        // mismatch too; checked here as well so the refusal names the sector.
        if (compute::streaming::popcount64(request.occupancy) != count) {
            LOG_ERROR("[SectorEncoder] Sector {} of LOD{}: {} pages against an occupancy of {} "
                      "bits. Refusing -- the container would decode into the wrong cells.",
                      request.sectorIndex, request.lod, count,
                      compute::streaming::popcount64(request.occupancy));
            ++m_failures;
            return false;
        }

        // ── The gather ───────────────────────────────────────────────────────
        //
        // One D2D copy per page into the contiguous run the encoder consumes, on
        // the caller's stream so it is ordered ahead of the encode without a fence.
        for (uint32_t i = 0; i < count; ++i) {
            const CUdeviceptr src =
                request.poolBase + static_cast<size_t>(request.pageIndices[i]) * SVO_PAGE_VOXELS;
            const CUdeviceptr dst = m_dGather + static_cast<size_t>(i) * SVO_PAGE_VOXELS;
            CUDA_CHECK(cuMemcpyDtoDAsync(dst, src, SVO_PAGE_VOXELS, stream));
        }

        if (!m_encoder.encodeVolumetric(m_dGather, count, stream, request.occupancy)) {
            LOG_ERROR("[SectorEncoder] encodeVolumetric refused sector {} of LOD{} ({} pages).",
                      request.sectorIndex, request.lod, count);
            ++m_failures;
            return false;
        }

        // Hop one, queued behind the encode on the same stream: the header sizes
        // the payload, and the counters say whether the payload is worth having.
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

        if (m_stage == Stage::ReadingHeader) {
            // Overflow means the encode was LOSSY, and for voxelized density a
            // lossy store is worse than none: it would look successful and quietly
            // differ from what the pass produced, with no CSG left to compare
            // against. Per chunk, because one bad chunk in 64 condemns the batch --
            // there is no way to store the other 63 without re-encoding them.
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

    void SectorEncoder::finish() {
        m_stage = Stage::Idle;
        m_stream = nullptr;
        m_payloadBytes = 0;
        m_request = SectorEncodeRequest{};
    }

    // ── SectorDecoder ───────────────────────────────────────────────────────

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

    bool SectorDecoder::decode(const uint8_t* container, size_t bytes,
                               CUdeviceptr poolBase, const uint32_t* pageIndices,
                               uint32_t count, CUstream stream) {
        if (!m_cuda || !container || bytes == 0 || !pageIndices) return false;
        if (count == 0 || count > kPagesPerSector) return false;
        if (poolBase == 0) return false;

        if (m_containerCapacity < bytes) {
            if (m_dContainer) cuMemFree(m_dContainer);
            CUDA_CHECK(cuMemAlloc(&m_dContainer, bytes));
            m_containerCapacity = bytes;
        }

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dContainer, container, bytes, stream));
        CUDA_CHECK(cuMemcpyHtoDAsync(m_dPageIndices, pageIndices,
                                     static_cast<size_t>(count) * sizeof(uint32_t), stream));

        // The whole pool as the base and one page index per chunk: the decoder
        // scatters chunk i of the container into pageIndices[i]. This is what the
        // page indirection exists for, and it is what makes a 64-chunk fault-in one
        // launch instead of 64.
        m_decoder.decodeBatchAsync(m_dContainer, poolBase, count, m_dPageIndices, stream);

        ++m_decodes;
        m_chunksDecoded += count;
        return true;
    }

} // namespace compute::svo
