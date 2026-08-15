#include "voxelEncoder.h"
#include "compute/cuda/cudaAlgorithm.h" // The compaction algorithm
#include "core/logger.h"
#include <iostream>

namespace compute {

bool VoxelEncoder::initialize(CudaManager* cuda, uint32_t maxBatchSize) {
    if (!cuda || !cuda->isAvailable()) return false;
    
    m_cuda = cuda; 
    m_stream       = cuda->getMainStream();
    m_activeStream = m_stream;   // until an encode names another
    m_maxBatchSize = maxBatchSize;

    // Staging payloads carry headroom past one-entry-per-voxel; see PAYLOAD_CAPACITY.
    size_t maxPayloadsBytes = static_cast<size_t>(maxBatchSize) * PAYLOAD_CAPACITY * sizeof(uint16_t);
    size_t maxSeedsBytes    = static_cast<size_t>(maxBatchSize) * MAX_SEEDS_PER_CHUNK * sizeof(uint16_t);

    // IMPORTANT: allocate one extra element (+1) so CUB/Scan can write the total sum at the end!
    size_t countsBytes = (static_cast<size_t>(maxBatchSize) + 1) * sizeof(uint32_t);

    CUDA_CHECK(cuMemAlloc(&d_inSeeds, maxSeedsBytes));
    CUDA_CHECK(cuMemAlloc(&d_inSeedCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_inSeedOffsets, countsBytes));

    CUDA_CHECK(cuMemAlloc(&d_stridedSeeds, maxSeedsBytes));
    CUDA_CHECK(cuMemAlloc(&d_seedOverflow, countsBytes));

    CUDA_CHECK(cuMemAlloc(&d_outTempPayloads, maxPayloadsBytes));
    CUDA_CHECK(cuMemAlloc(&d_outPayloadCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_payloadOverflow, countsBytes));

    // Volumetric path: a shell mask and a record buffer per chunk.
    size_t maxShellMaskBytes = static_cast<size_t>(maxBatchSize) * COLUMNS_PER_CHUNK * sizeof(uint32_t);
    size_t maxVolumeBytes    = static_cast<size_t>(maxBatchSize) * MAX_VOLUMES_PER_CHUNK * sizeof(uint32_t);
    CUDA_CHECK(cuMemAlloc(&d_shellMasks, maxShellMaskBytes));
    CUDA_CHECK(cuMemAlloc(&d_volumeRecords, maxVolumeBytes));
    CUDA_CHECK(cuMemAlloc(&d_volumeCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_volumeOverflow, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_cclFallback, countsBytes));

    // New buffers for the O(1) packer
    CUDA_CHECK(cuMemAlloc(&d_chunkSizes, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_globalOffsets, countsBytes));
    // exclusiveScanTempBytes returns 0 for a single-block scan; cuMemAlloc(0) is not
    // a useful allocation, so keep a small floor.
    size_t scanTempBytes = compute::algo::exclusiveScanTempBytes(maxBatchSize + 1);
    CUDA_CHECK(cuMemAlloc(&d_scanTempBuf, scanTempBytes < 256 ? 256 : scanTempBytes));

    // The bitstream itself is bounded by the real per-voxel payload cost, not by the
    // staging headroom: the packer only ever copies the counts the TOC declares.
    size_t maxStreamPayloadBytes = static_cast<size_t>(maxBatchSize) * VOXELS_PER_CHUNK * sizeof(uint16_t);
    size_t bitstreamMaxSize = sizeof(VoxelBitstreamHeader)
                            + (static_cast<size_t>(maxBatchSize) * sizeof(VoxelChunkTOCEntry))
                            + maxStreamPayloadBytes + maxSeedsBytes + maxVolumeBytes;
    CUDA_CHECK(cuMemAlloc(&d_bitstreamBuffer, bitstreamMaxSize));

    // Warm up the module cache (JIT compilation happens here, no runtime spikes)
    m_cuda->warmupCache({
        compute::KernelID("shaders/voxel_encoder.ptx|find_ca_seeds_ccl_fixed_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|classify_and_seed_volumes_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|compact_seeds_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_encoder_kernel_256"),
        compute::KernelID("shaders/voxel_encoder.ptx|compute_chunk_sizes_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|pack_bitstream_kernel_optimized"),

        // Kernels from cudaAlgorithm used for scanning:
        compute::KernelID("shaders/compact.ptx|block_exclusive_scan_kernel"),
        compute::KernelID("shaders/compact.ptx|propagate_block_sums_kernel")
    });

    return true;
}

void VoxelEncoder::destroy() {
    auto safeFree = [](CUdeviceptr& ptr) { if (ptr) { cuMemFree(ptr); ptr = 0; } };
    safeFree(d_inSeeds); safeFree(d_inSeedCounts); safeFree(d_inSeedOffsets);
    safeFree(d_stridedSeeds); safeFree(d_seedOverflow);
    safeFree(d_outTempPayloads); safeFree(d_outPayloadCounts); safeFree(d_payloadOverflow);
    safeFree(d_shellMasks); safeFree(d_volumeRecords); safeFree(d_volumeCounts);
    safeFree(d_volumeOverflow); safeFree(d_cclFallback);
    safeFree(d_chunkSizes); safeFree(d_globalOffsets);
    safeFree(d_scanTempBuf); safeFree(d_bitstreamBuffer);

    // Neither stream is owned here -- both belong to CudaManager or to the
    // caller -- so this forgets them rather than destroying them.
    m_stream = m_activeStream = nullptr;
    m_cuda = nullptr;
}

void VoxelEncoder::uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes) {
    CUDA_CHECK(cuMemcpyHtoDAsync(d_dest, h_src, sizeBytes, m_activeStream));
}

void VoxelEncoder::uploadDataForTest(CUdeviceptr /*d_inputDensities*/, const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount) {
    if (chunkCount == 0 || chunkCount > m_maxBatchSize) return;

    // 1. SEED PREPARATION ON THE CPU
    std::vector<uint16_t> flat_seeds;
    std::vector<uint32_t> seed_counts(chunkCount, 0);
    std::vector<uint32_t> seed_offsets(chunkCount, 0);
    
    uint32_t current_offset = 0;
    for (uint32_t i = 0; i < chunkCount; ++i) {
        seed_counts[i] = static_cast<uint32_t>(host_seeds[i].size());
        seed_offsets[i] = current_offset;
        flat_seeds.insert(flat_seeds.end(), host_seeds[i].begin(), host_seeds[i].end());
        current_offset += static_cast<uint32_t>(host_seeds[i].size());
    }

    // 2. UPLOAD TO GPU (Host-to-Device)
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeeds, flat_seeds.data(), flat_seeds.size() * sizeof(uint16_t), m_activeStream));
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeedCounts, seed_counts.data(), chunkCount * sizeof(uint32_t), m_activeStream));
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeedOffsets, seed_offsets.data(), chunkCount * sizeof(uint32_t), m_activeStream));

    // Sync the bus so benchmark timers don't capture leftover copies
    cuStreamSynchronize(m_activeStream);
    cuStreamSynchronize(0); 
}

bool VoxelEncoder::generateSeedsOnGpu(CUdeviceptr d_inputDensities, uint32_t chunkCount) {
    if (!m_cuda || chunkCount == 0 || chunkCount > m_maxBatchSize) return false;

    // One uint16 label per voxel, held in dynamic shared memory. This is the reason
    // launchKernel grew a shared-memory overload: at 64 KB the kernel is past the
    // driver's no-questions-asked limit and has to opt in explicitly.
    const uint32_t labelSmemBytes = VOXELS_PER_CHUNK * sizeof(uint16_t);
    if (labelSmemBytes > m_cuda->getMaxDynamicSmemBytes()) {
        LOG_ERROR("Seed finder needs {} bytes of shared memory; this device tops out at {}.",
                  labelSmemBytes, m_cuda->getMaxDynamicSmemBytes());
        return false;
    }

    // 1. FIND SEGMENT ROOTS (strided output, one slot block per chunk)
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|find_ca_seeds_ccl_fixed_kernel"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        compute::DynamicSharedMem(labelSmemBytes),
        d_inputDensities, d_stridedSeeds, d_inSeedCounts, d_seedOverflow,
        MAX_SEEDS_PER_CHUNK, chunkCount
    );

    compactSeeds(chunkCount);
    return true;
}

void VoxelEncoder::compactSeeds(uint32_t chunkCount) {
    // The scan reads one element past the batch to land the grand total, and no
    // seed finder ever writes there.
    CUDA_CHECK(cuMemsetD8Async(d_inSeedCounts + static_cast<size_t>(chunkCount) * sizeof(uint32_t),
                               0, sizeof(uint32_t), m_activeStream));

    // EXCLUSIVE SCAN of the per-chunk counts -> packed destination offsets
    compute::algo::exclusiveScan(
        m_cuda, m_activeStream,
        d_inSeedCounts, d_inSeedOffsets,
        chunkCount + 1, d_scanTempBuf
    );

    // GATHER strided -> packed, which is the layout the megakernel indexes
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|compact_seeds_kernel"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_stridedSeeds, d_inSeedCounts, d_inSeedOffsets, d_inSeeds,
        MAX_SEEDS_PER_CHUNK, chunkCount
    );
}

bool VoxelEncoder::encodeVolumetric(CUdeviceptr d_inputDensities, uint32_t chunkCount,
                                    CUstream stream, uint64_t occupancy) {
    if (!m_cuda || chunkCount == 0 || chunkCount > m_maxBatchSize) return false;

    // ── THE OCCUPANCY IS CHECKED HERE OR IT IS NEVER CHECKED ────────────────
    //
    // Zero means "dense", which is what a contiguous batch is. Anything else has
    // to have exactly chunkCount bits set, because container index i is the i-th
    // set bit -- so a mask with the wrong population silently pairs chunks with
    // other chunks' destination pages. The result is real geometry in the wrong
    // cells of the world, which reads as corrupt terrain and not as a bad index,
    // and by the time it is visible the container is on disk.
    //
    // Refusing costs the caller one encode. Not refusing costs a world.
    if (occupancy == 0) {
        occupancy = denseVoxelOccupancy(chunkCount);
    } else if (voxelOccupancyCount(occupancy) != chunkCount) {
        LOG_ERROR("[VoxelEncoder] occupancy 0x{:016X} has {} bits set but the batch has {} chunks; "
                  "refusing to write a container that cannot be decoded back to the right pages.",
                  occupancy, voxelOccupancyCount(occupancy), chunkCount);
        return false;
    }

    if (chunkCount > kVoxelMaxChunksPerContainer) {
        // Not a hard limit of the codec -- the CA and the packer scale linearly
        // -- but of the SELF-DESCRIPTION. Past 64 chunks the occupancy word
        // cannot name them all, so such a container is only interpretable by a
        // caller that already knows the layout. Allowed, and said out loud once.
        LOG_WARN("[VoxelEncoder] batch of {} chunks exceeds the {}-slot occupancy word; the "
                 "container's occupancy describes the first {} only.",
                 chunkCount, kVoxelMaxChunksPerContainer, kVoxelMaxChunksPerContainer);
    }

    // Bind the stream for the whole encode, before anything is issued. Every
    // private helper below reads m_activeStream; see the field's comment for why
    // that is a field and not an argument.
    m_activeStream = stream ? stream : m_stream;

    // Counters are per-chunk outputs of a single launch, so clear them first: a
    // launch that never happens must read as "nothing found", not as whatever the
    // previous owner of this allocation left behind.
    const size_t countsBytes = (static_cast<size_t>(chunkCount) + 1) * sizeof(uint32_t);
    CUDA_CHECK(cuMemsetD8Async(d_inSeedCounts, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_seedOverflow, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_volumeCounts, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_volumeOverflow, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_cclFallback, 0, countsBytes, m_activeStream));

    // 1. CLASSIFY: shell mask for the CA, shell seeds (strided), volume records.
    //    All static shared memory -- the run-based labeller fits the whole chunk
    //    in 32 KB of labels, where a uint16 per voxel would need 64 KB.
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|classify_and_seed_volumes_kernel"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_inputDensities, d_shellMasks,
        d_stridedSeeds, d_inSeedCounts, d_seedOverflow,
        d_volumeRecords, d_volumeCounts, d_volumeOverflow, d_cclFallback,
        MAX_SEEDS_PER_CHUNK, MAX_VOLUMES_PER_CHUNK, chunkCount
    );

    // 2. Same strided -> packed bridge the pure-CA seed path uses.
    compactSeeds(chunkCount);

    // 3. CA over the shell alone, then size, scan and pack with the volume section.
    encodeAndPack(d_inputDensities, chunkCount, d_shellMasks, d_volumeRecords, d_volumeCounts,
                  occupancy);
    return true;
}

uint32_t VoxelEncoder::getSeedOverflowCount(uint32_t chunkCount) {
    return sumCounters(d_seedOverflow, chunkCount);
}

uint32_t VoxelEncoder::getPayloadOverflowCount(uint32_t chunkCount) {
    return sumCounters(d_payloadOverflow, chunkCount);
}

uint32_t VoxelEncoder::getVolumeOverflowCount(uint32_t chunkCount) {
    return sumCounters(d_volumeOverflow, chunkCount);
}

uint32_t VoxelEncoder::getCclFallbackCount(uint32_t chunkCount) {
    return sumCounters(d_cclFallback, chunkCount);
}

uint32_t VoxelEncoder::sumCounters(CUdeviceptr d_counters, uint32_t chunkCount) {
    if (!d_counters || chunkCount == 0) return 0;

    cuStreamSynchronize(m_activeStream);
    std::vector<uint32_t> host(chunkCount, 0);
    cuMemcpyDtoH(host.data(), d_counters, chunkCount * sizeof(uint32_t));

    uint32_t total = 0;
    for (uint32_t v : host) total += v;
    return total;
}

void VoxelEncoder::executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr /*d_chunkCoords*/) {
    // Pure CA: every solid voxel is geometry, and the stream carries no volumes.
    encodeAndPack(d_inputDensities, chunkCount, 0, 0, 0, denseVoxelOccupancy(chunkCount));
}

void VoxelEncoder::encodeAndPack(CUdeviceptr d_inputDensities,
                                 uint32_t chunkCount,
                                 CUdeviceptr d_geometryMasks,
                                 CUdeviceptr d_volRecords,
                                 CUdeviceptr d_volCounts,
                                 uint64_t occupancy) {
    // 1. CLEAN MEGA-KERNEL LAUNCH (payload generation)
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_encoder_kernel_256"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_inputDensities, d_inSeeds, d_inSeedCounts, d_inSeedOffsets,
        d_outTempPayloads, d_outPayloadCounts, PAYLOAD_CAPACITY, d_payloadOverflow, chunkCount,
        d_geometryMasks
    );

    // 2. COMPUTE CHUNK SIZES (in uint16 elements; a volume record is two)
    int gridSizeSizes = (chunkCount + 1 + 255) / 256;
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|compute_chunk_sizes_kernel"),
        gridSizeSizes, 1, 1, 256, 1, 1, m_activeStream,
        d_inSeedCounts, d_outPayloadCounts, d_volCounts, d_chunkSizes, chunkCount
    );

    // 3. EXCLUSIVE SCAN (compaction algorithm)
    // Scan chunkCount + 1 elements so the total size lands at the end of the array!
    compute::algo::exclusiveScan(
        m_cuda, m_activeStream,
        d_chunkSizes, d_globalOffsets,
        chunkCount + 1, d_scanTempBuf
    );

    // 4. INSTANT O(1) PACKING
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|pack_bitstream_kernel_optimized"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_bitstreamBuffer, d_inSeeds, d_inSeedCounts, d_inSeedOffsets,
        d_outTempPayloads, d_outPayloadCounts, d_globalOffsets, PAYLOAD_CAPACITY, chunkCount,
        d_volRecords, d_volCounts, MAX_VOLUMES_PER_CHUNK,
        // Split into two 32-bit launch arguments rather than passed as a
        // uint64_t: the kernel writes the header word by word, and one spelling
        // on each side of the ABI is one fewer place for the halves to swap.
        static_cast<uint32_t>(occupancy & 0xFFFFFFFFull),
        static_cast<uint32_t>(occupancy >> 32)
    );
}

// Legacy wrapper for backward compatibility with the first test
void VoxelEncoder::compressBatchForTest(
    CUdeviceptr d_inputDensities, 
    const std::vector<std::vector<uint16_t>>& host_seeds,
    uint32_t chunkCount, 
    CUdeviceptr d_chunkCoords) 
{
    uploadDataForTest(d_inputDensities, host_seeds, chunkCount);
    executeKernelsForTest(d_inputDensities, chunkCount, d_chunkCoords);
}

uint32_t VoxelEncoder::getCompressedSizeBytes() {
    cuStreamSynchronize(m_activeStream); 
    VoxelBitstreamHeader h_header;
    cuMemcpyDtoH(&h_header, d_bitstreamBuffer, sizeof(VoxelBitstreamHeader));
    return h_header.totalSizeBytes;
}

void VoxelEncoder::copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes) {
    if (bufferSizeBytes == 0 || !h_destArray) return;
    cuMemcpyDtoHAsync(h_destArray, d_bitstreamBuffer, bufferSizeBytes, m_activeStream);
    cuStreamSynchronize(m_activeStream);
}

// ── Pipelined readbacks ─────────────────────────────────────────────────────
//
// Deliberately trivial. The whole content of this design is that NONE of them
// call cuStreamSynchronize: ordering is the caller's, expressed as an event on
// the same stream, which is what keeps the encode off the editor thread's
// critical path. See the header for the two-hop protocol.

void VoxelEncoder::issueHeaderReadbackAsync(VoxelBitstreamHeader* h_header, CUstream stream) {
    if (!h_header || !d_bitstreamBuffer) return;
    CUDA_CHECK(cuMemcpyDtoHAsync(h_header, d_bitstreamBuffer, sizeof(VoxelBitstreamHeader),
                                 stream ? stream : m_activeStream));
}

void VoxelEncoder::issueOverflowReadbackAsync(uint32_t* h_seeds, uint32_t* h_payloads,
                                              uint32_t* h_volumes, uint32_t chunkCount,
                                              CUstream stream) {
    if (chunkCount == 0) return;
    CUstream s = stream ? stream : m_activeStream;
    const size_t bytes = (size_t)chunkCount * sizeof(uint32_t);

    if (h_seeds    && d_seedOverflow)    CUDA_CHECK(cuMemcpyDtoHAsync(h_seeds,    d_seedOverflow,    bytes, s));
    if (h_payloads && d_payloadOverflow) CUDA_CHECK(cuMemcpyDtoHAsync(h_payloads, d_payloadOverflow, bytes, s));
    if (h_volumes  && d_volumeOverflow)  CUDA_CHECK(cuMemcpyDtoHAsync(h_volumes,  d_volumeOverflow,  bytes, s));
}

void VoxelEncoder::issueBitstreamReadbackAsync(void* h_destArray, uint32_t bytes, CUstream stream) {
    if (!h_destArray || bytes == 0 || !d_bitstreamBuffer) return;
    CUDA_CHECK(cuMemcpyDtoHAsync(h_destArray, d_bitstreamBuffer, bytes,
                                 stream ? stream : m_activeStream));
}

} // namespace compute