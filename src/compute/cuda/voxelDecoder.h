#pragma once

#include "compute/cudaManager.h"
#include <cstdint>
#include "voxelCodec.h"

namespace compute {

/**
 * @brief Reconstructs dense density from a WaveCA bitstream, on the GPU.
 *
 * The inverse of VoxelEncoder. One thread block per chunk; the block replays the
 * same wavefront the encoder recorded, then floods the volume records back into
 * the interiors the encoder dropped.
 *
 * TWO THINGS THE CALLER CHOOSES, AND WHY THEY ARE PARAMETERS RATHER THAN STATE
 *
 * 1. THE STREAM. A decode is one stage of a bake job, and the bake pipeline owns
 *    its own streams so its work stays off the main stream's critical path. A
 *    decoder that always used the stream it was initialised with would serialise
 *    every job against the editor's own work -- and would do it invisibly, as a
 *    frame-time regression with no failing test. Pass the stream that the rest of
 *    the job is on; omit it and the main stream is used, which is what the
 *    benchmarks and the round-trip tests want.
 *
 * 2. THE DESTINATION LAYOUT. With no page indices the output is dense: chunk i
 *    lands at i * 32768. That is the layout the encoder consumes, so a dense
 *    decode round-trips and is also exactly the density arena's layout. With page
 *    indices the decode SCATTERS -- chunk i lands at page pageIndices[i] -- so a
 *    packet can be decoded straight into the SVO page pool with no gather pass
 *    behind it.
 *
 * THE DESTINATION MUST ALREADY BE ZERO. A decode writes only the voxels it
 * reconstructs; air is not written, it is absence. Decoding into a page holding
 * anything but zeros leaves that page's air voxels carrying the old contents --
 * a chunk that is correct wherever it is solid and stale everywhere else, which
 * looks like a codec bug and is not one. `SvoManager`'s allocator already zeroes
 * pages on allocation, so the arena path gets this for free; anything decoding
 * into a page it did not just allocate has to clear it first.
 * Pinned by DecoderScatter.ChunksLandInTheirPagesAndNowhereElse.
 *
 * AXIS CONVENTION. The bitstream's voxel order is the codec's (y, x, z), not the
 * page pool's (y, z, x). The round trip is lossless regardless -- see the comment
 * over mega_cellular_decoder_kernel_256 -- but a caller that reads decoded bytes
 * as pool-ordered gets a chunk mirrored about X=Z. Scattering into the pool is
 * subject to exactly that caveat and is why the convention is pinned by a test.
 */
class VoxelDecoder {
private:
    CudaManager* m_cuda = nullptr;
    CUstream m_stream = nullptr;

public:
    VoxelDecoder() = default;
    ~VoxelDecoder() { destroy(); }

    bool initialize(CudaManager* cuda);
    void destroy();

    /// The stream decodes go on when the caller does not name one.
    CUstream defaultStream() const { return m_stream; }

    /**
     * @brief Asynchronous batch decode of chunks straight into VRAM.
     *
     * Never synchronises. The caller orders itself against the result with an
     * event on @p stream.
     *
     * @param d_bitstream        the batch container: header + TOC[n] + payloads.
     * @param d_outDensities     destination. Dense when @p d_pageIndices is 0,
     *                           otherwise the base of the page pool.
     * @param expectedChunkCount an upper bound the kernel clamps the container's
     *                           own count against, so a damaged header cannot
     *                           make it walk past the end of the mapping.
     * @param d_pageIndices      optional uint32[expectedChunkCount] of destination
     *                           page indices. 0 means write densely.
     * @param stream             optional; defaults to the stream from initialize().
     */
    void decodeBatchAsync(
        CUdeviceptr d_bitstream,
        CUdeviceptr d_outDensities,
        uint32_t expectedChunkCount,
        CUdeviceptr d_pageIndices = 0,
        CUstream stream = nullptr
    );
};

} // namespace compute
