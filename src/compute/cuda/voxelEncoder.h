#pragma once

#include "compute/cudaManager.h"
#include "voxelCodec.h"
#include <cstdint>
#include <vector>

namespace compute {

class VoxelEncoder {
private:
    CudaManager* m_cuda = nullptr;

    /// The stream an encode goes on when the caller does not name one. Fixed at
    /// initialize() and never changed after.
    CUstream m_stream = nullptr;

    /// The stream the encode CURRENTLY RUNNING is on, and what every launch,
    /// memset and readback inside this class actually uses.
    ///
    /// A field rather than an argument threaded through eight private helpers,
    /// and that is safe for one specific reason: THIS CLASS IS NOT REENTRANT AND
    /// IS NOT MEANT TO BE. There is one d_bitstreamBuffer and one set of scratch
    /// buffers, so two concurrent encodes already corrupt each other's output --
    /// docs/virtualVoxelPaging/design.md R4 calls this out and says to serialise
    /// or instance. Given only one encode may be in flight, the stream it is on
    /// is unambiguous, and a caller that violated that has a far worse problem
    /// than a misrouted launch.
    ///
    /// Set by every public entry point that issues work; equal to m_stream until
    /// one does.
    CUstream m_activeStream = nullptr;

    uint32_t m_maxBatchSize = 0;

public:
    static constexpr uint32_t VOXELS_PER_CHUNK = 32768;

    /**
     * @brief Seed slots reserved per chunk in the seed finder's strided output.
     *
     * A pathological chunk (an alternating checkerboard, where no two solid voxels
     * are 6-connected) has one component per solid voxel and would need 16384. That
     * is not a shape the terrain pipeline produces, so this is sized for realistic
     * input and the finder reports a per-chunk overflow count when it is not enough,
     * rather than quietly truncating -- dropped seeds mean lost geometry.
     */
    static constexpr uint32_t MAX_SEEDS_PER_CHUNK = 4096;

    /**
     * @brief Payload slots reserved per chunk in the staging buffer.
     *
     * The child-mask arbitration emits each solid voxel exactly once, so a chunk can
     * never legitimately exceed VOXELS_PER_CHUNK. The buffer used to be sized at
     * exactly that, leaving no margin at all: an overshoot wrote into the next
     * chunk's slot while the published count still counted it. The slack plus the
     * clamp in the kernel turns that class of bug into a reported number.
     */
    static constexpr uint32_t PAYLOAD_HEADROOM      = 1024;
    static constexpr uint32_t PAYLOAD_CAPACITY      = VOXELS_PER_CHUNK + PAYLOAD_HEADROOM;

    /**
     * @brief Volume records reserved per chunk in the volumetric path.
     *
     * One record per homogeneous interior component. Real geometry produces a
     * handful -- a solid chunk produces exactly one -- and a component that
     * arrives after the buffer is full is demoted back into the shell and coded
     * per-voxel, so exceeding this costs compression, never correctness.
     */
    static constexpr uint32_t MAX_VOLUMES_PER_CHUNK = 2048;

    /// uint32 columns per chunk in the shell mask the classifier hands the CA.
    static constexpr uint32_t COLUMNS_PER_CHUNK = 1024;

private:
    // --- Buffers for the Mega-Kernel ---
    CUdeviceptr d_inSeeds = 0;           // Flattened array of all seeds (packed)
    CUdeviceptr d_inSeedCounts = 0;      // Seed count per chunk
    CUdeviceptr d_inSeedOffsets = 0;     // Global seed offsets

    // --- Buffers for GPU-side seed discovery ---
    CUdeviceptr d_stridedSeeds = 0;      // Finder output (stride MAX_SEEDS_PER_CHUNK)
    CUdeviceptr d_seedOverflow = 0;      // Per chunk: roots the finder could not store

    // --- Buffers for the volumetric (Volume Seeds) path ---
    CUdeviceptr d_shellMasks = 0;        // Per chunk: 1024 uint32 columns the CA must cover
    CUdeviceptr d_volumeRecords = 0;     // Per chunk: MAX_VOLUMES_PER_CHUNK uint32 records
    CUdeviceptr d_volumeCounts = 0;      // Records written per chunk
    CUdeviceptr d_volumeOverflow = 0;    // Per chunk: components demoted for want of a slot
    CUdeviceptr d_cclFallback = 0;       // Per chunk: 1 = interior CCL did not converge

    CUdeviceptr d_outTempPayloads = 0;   // Raw payloads (stride PAYLOAD_CAPACITY per chunk)
    CUdeviceptr d_outPayloadCounts = 0;  // Payload count per chunk
    CUdeviceptr d_payloadOverflow = 0;   // Per chunk: payloads that did not fit

    // --- Buffers for compaction ---
    CUdeviceptr d_chunkSizes = 0;
    CUdeviceptr d_globalOffsets = 0;
    CUdeviceptr d_scanTempBuf = 0;       // Temporary buffer for CUB Scan
    CUdeviceptr d_bitstreamBuffer = 0;   // Final dense binary

    /// Downloads a per-chunk counter array and returns its sum. Synchronizes.
    uint32_t sumCounters(CUdeviceptr d_counters, uint32_t chunkCount);

    /// Scans the per-chunk seed counts and gathers the strided finder output into
    /// the packed layout the encoder megakernel indexes.
    void compactSeeds(uint32_t chunkCount);

    /// CA, chunk sizing, scan and pack. @p d_geometryMasks restricts the CA to a
    /// voxel set (the shell) when non-null; the volume pointers add a volume
    /// section to each chunk when non-null. All three null is the pure-CA stream.
    ///
    /// @p occupancy is written into the container header verbatim. See
    /// encodeVolumetric() for what it means and why it is the caller's to say.
    void encodeAndPack(CUdeviceptr d_inputDensities,
                       uint32_t chunkCount,
                       CUdeviceptr d_geometryMasks,
                       CUdeviceptr d_volRecords,
                       CUdeviceptr d_volCounts,
                       uint64_t occupancy);

public:
    VoxelEncoder() = default;
    ~VoxelEncoder() { destroy(); }

    bool initialize(CudaManager* cuda, uint32_t maxBatchSize);
    void destroy();

    // Split methods for clean GPU profiling
    void uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes);
    void uploadDataForTest(CUdeviceptr d_inputDensities, const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount);
    void executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr d_chunkCoords = 0);

    // Special function for unit tests: takes seeds from the host
    void compressBatchForTest(
        CUdeviceptr d_inputDensities, 
        const std::vector<std::vector<uint16_t>>& host_seeds,
        uint32_t chunkCount, 
        CUdeviceptr d_chunkCoords = 0);

    /**
     * @brief Discovers the CA seeds on the GPU instead of taking them from the host.
     *
     * Runs the CCL seed finder, then compacts its strided output into the packed
     * layout the encoder megakernel expects (exclusive scan of the per-chunk counts
     * followed by a gather). Leaves d_inSeeds / d_inSeedCounts / d_inSeedOffsets in
     * exactly the state uploadDataForTest() would have produced, so
     * executeKernelsForTest() runs unchanged afterwards.
     *
     * @return false if the device cannot serve the finder's shared memory request.
     * @note Seed choice differs from the hand-picked host seeds, so the encoded
     *       bytes differ too. Both are valid streams; only the traversal order changes.
     */
    bool generateSeedsOnGpu(CUdeviceptr d_inputDensities, uint32_t chunkCount);

    /**
     * @brief Encodes a batch with Volume Seeds: shell by CA, interior by flood-fill.
     *
     * Classifies each chunk into shell (solid touching air) and interior (solid
     * with all six neighbours solid), labels both sets, collapses every
     * homogeneous interior component into a single 4-byte volume record, and runs
     * the CA over the shell alone. A component whose voxels disagree on density is
     * demoted back into the shell and coded exactly as the pure-CA path would, so
     * the result is lossless for every input -- thin terrain shells are unaffected
     * because they have almost no interior.
     *
     * Runs the whole pipeline: classification, seed compaction, CA, sizing, scan
     * and packing. Leaves a finished bitstream in getBitstreamBufferPtr().
     *
     * @return false if the batch does not fit, or the device rejects the launch.
     * @note Streams carrying volume records need a decoder with Phase B. The
     *       uint4 tile transcoder does not have one yet, so a stream produced here
     *       must not be fed to VoxelTranscoderToUint4 until it does.
     *
     * @param stream optional. An encode is one stage of a bake job, and the bake
     *        pipeline owns its own streams so its work stays off the main
     *        stream's critical path; an encoder pinned to the stream it was
     *        initialised with would serialise every job against the editor's own
     *        work, invisibly, as a frame-time regression with no failing test.
     *        Omit it and the stream from initialize() is used. Mirrors
     *        VoxelDecoder::decodeBatchAsync.
     *
     * @param occupancy Which slots of a 64-chunk macro-block these @p chunkCount
     *        chunks occupy, one bit per slot in macro order. Written into the
     *        container header so the container describes itself; see
     *        voxelCodec.h for why that is the joint between the per-chunk
     *        encode and the per-packet tiers.
     *
     *        ZERO MEANS "DENSE", i.e. the low @p chunkCount bits -- which is
     *        what every caller encoding a contiguous run wants, and what every
     *        caller that predates macro-blocks means. A non-zero value must have
     *        exactly @p chunkCount bits set, or the encode is refused: a
     *        container whose occupancy disagrees with its own chunk count
     *        pairs chunks with the wrong destination pages on decode, and that
     *        is real geometry in the wrong cells rather than a detectable fault.
     */
    bool encodeVolumetric(CUdeviceptr d_inputDensities, uint32_t chunkCount,
                          CUstream stream = nullptr, uint64_t occupancy = 0);

    /// The stream the last encode was issued on -- what a caller records its
    /// completion event against. Equal to the initialize() stream until an
    /// encode names another.
    CUstream activeStream() const { return m_activeStream; }

    /**
     * @brief Total interior components the encoder could not turn into records, across the batch.
     * @return 0 in normal operation. Non-zero means MAX_VOLUMES_PER_CHUNK was too
     *         small and those components fell back to per-voxel CA coding -- a
     *         compression loss, never a correctness one.
     * @note Synchronizes the stream.
     */
    uint32_t getVolumeOverflowCount(uint32_t chunkCount);

    /**
     * @brief Chunks whose interior labelling did not converge, across the batch.
     * @return 0 in normal operation. Such a chunk gives its whole interior back to
     *         the CA, which is lossless but costs the volumetric win.
     * @note Synchronizes the stream.
     */
    uint32_t getCclFallbackCount(uint32_t chunkCount);

    /**
     * @brief Total seeds the finder had to drop for want of capacity, across the batch.
     * @return 0 when every chunk was fully seeded. Non-zero means the stream is lossy.
     * @note Synchronizes the stream.
     */
    uint32_t getSeedOverflowCount(uint32_t chunkCount);

    /**
     * @brief Total payloads the encoder had to drop for want of capacity, across the batch.
     * @return 0 in all correct operation; non-zero indicates the one-payload-per-voxel
     *         invariant was violated and the stream is truncated.
     * @note Synchronizes the stream.
     */
    uint32_t getPayloadOverflowCount(uint32_t chunkCount);

    /// @name Blocking readbacks
    ///
    /// Each of these drains the active stream. Fine for tests, benchmarks and
    /// teardown; NOT fine on a tick, which is what the Async pair below exists
    /// for. design.md 2.4 lists the sync here as a thing to remove from the
    /// interactive path.
    /// @{
    uint32_t getCompressedSizeBytes();
    void copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes);
    /// @}

    /// @name Pipelined readbacks -- never synchronise
    ///
    /// The encode's results reach the host in two hops, because the SIZE of the
    /// payload is itself a device-side result: hop one brings back the header
    /// (and the overflow counters, which decide whether the payload is worth
    /// having at all), hop two brings back that many bytes.
    ///
    /// Neither call waits. The caller records a CUevent on the same stream and
    /// reads the destinations only once cuEventQuery reports it fired -- the
    /// same discipline VoxelBakePipeline uses between its estimate and its mesh,
    /// and the reason the editor thread never blocks on the device.
    ///
    /// DESTINATIONS SHOULD BE PINNED. A device-to-host copy into pageable memory
    /// is staged through a driver bounce buffer and is not truly asynchronous,
    /// so a pageable destination quietly reintroduces the stall this exists to
    /// remove.
    /// @{

    /// Hop one: the 16-byte stream header, whose totalSizeBytes sizes hop two.
    void issueHeaderReadbackAsync(VoxelBitstreamHeader* h_header, CUstream stream);

    /// Hop one, continued: the per-chunk overflow counters. Any non-zero entry
    /// means the encode was LOSSY and its bitstream must not be trusted.
    /// Each destination takes @p chunkCount entries; null skips that counter.
    void issueOverflowReadbackAsync(uint32_t* h_seeds, uint32_t* h_payloads,
                                    uint32_t* h_volumes, uint32_t chunkCount,
                                    CUstream stream);

    /// Hop two: @p bytes of finished container, as reported by hop one.
    void issueBitstreamReadbackAsync(void* h_destArray, uint32_t bytes, CUstream stream);
    /// @}

    CUdeviceptr getBitstreamBufferPtr() const { return d_bitstreamBuffer; }
    CUdeviceptr getSeedBufferPtr() const { return d_inSeeds; }
    CUdeviceptr getSeedCountsPtr() const { return d_inSeedCounts; }
    CUdeviceptr getVolumeRecordsPtr() const { return d_volumeRecords; }
    CUdeviceptr getVolumeCountsPtr() const { return d_volumeCounts; }
    CUdeviceptr getShellMasksPtr() const { return d_shellMasks; }
};

} // namespace compute