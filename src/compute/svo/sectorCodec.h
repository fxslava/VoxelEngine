#pragma once
/**
 * @file sectorCodec.h
 * @brief The 4x4x4 batch, on the device: 64 pages in one encode, 64 pages out of
 *        one decode, at any cascade.
 *
 * Both pagers hold one. `DensityPager` has had a two-hop encode readback since
 * shift 16; under the multi-LOD sector design the coarse cascades need the same
 * machine, because a voxelized layer's CSG primitives are destroyed and a coarse
 * page of it has nothing to re-evaluate FROM. Rather than grow a second encode
 * state machine inside `CoarsePager`, the machine lives here.
 *
 * THE ENCODER IS GLOBALLY SINGLE-FLIGHT, AND NOT BY THIS CLASS'S CHOICE.
 * `VoxelEncoder` has one bitstream buffer and one scratch set, so two concurrent
 * encodes corrupt each other and the corruption surfaces as a decode failure in a
 * different chunk minutes later (design.md R4). That is why
 * `DensityArenaConfig::maxEncodesPerTick` is 1 and cannot be raised.
 *
 * What CAN be raised is how much one encode carries, which is the point of this
 * file: at 64 chunks the 44 bytes of fixed overhead amortise 64x, the launch is 64
 * blocks, and the readback is one copy instead of 64. So ONE `SectorEncoder` is
 * shared by every cascade -- instancing one per cascade would not buy concurrency
 * and would triple the scratch. `begin()` refuses while an encode is in flight,
 * which makes the serialisation a checked property rather than a convention.
 *
 * THE DECODER IS NOT SHARED, AND THAT IS ALSO DELIBERATE. A decode uploads the
 * container into a device staging buffer, then launches. A second decode issued on
 * a DIFFERENT STREAM would overwrite that buffer before the first launch had read
 * it -- one chunk's payload reconstructed into another chunk's page, with nothing
 * reporting an error. `SectorDecoder` therefore owns its staging buffer and each
 * caller owns a `SectorDecoder`; each must also drive its own from one stream.
 */

#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/sectorSpace.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    // --- THE CODEC BYPASS ---
    //
    // A DIAGNOSTIC, NOT PART OF THE PIPELINE. With the bypass on, `SectorEncoder`
    // stores each page's 32,768 densities verbatim and `SectorDecoder` copies them
    // back, so `pack_bitstream_kernel_optimized` and
    // `mega_cellular_decoder_kernel_256` are not launched at all. Everything else --
    // the sector key, the cascade, the page indices, the store, the L2 tier, the
    // `.voxel` sidecar -- takes exactly the path it takes with the bypass off. It is
    // a controlled experiment with the codec as the only variable: an artefact that
    // survives the bypass was not produced by the codec.
    //
    // THE FORMAT IS RECORDED IN THE CONTAINER, NOT IN THIS FLAG. A raw container
    // decodes as raw after the bypass is switched off and a CA one decodes as CA
    // while it is on -- see VOXEL_FORMAT_RAW. A global mode would reconstruct one
    // format's bytes through the other's reader the first time somebody toggled it
    // against a warm L2, manufacturing the exact failure the experiment rules out.
    //
    // IT COSTS ROUGHLY 2-3x THE BYTES. Measured on `Big.scene`'s 11,035-page layer:
    // 151.90 MiB encoded against 347.16 MiB raw. Fine for a diagnostic run; not a
    // mode to ship.

    /// How one encode stores its pages. An explicit per-request choice, so a bake
    /// can be run either way without touching process state -- which is what makes
    /// "the same tree, both modes" a test rather than a procedure.
    enum class VoxelStorageMode : uint8_t {
        /// The CA bitstream codec: `pack_bitstream_kernel_optimized` in,
        /// `mega_cellular_decoder_kernel_256` out.
        Compressed = 0,

        /// VOXEL_FORMAT_RAW -- each page's 32,768 densities verbatim, no kernel on
        /// either side. Roughly 2-3x the bytes.
        Raw,
    };

    /// Turns the bypass on for every encode STARTED afterwards. Containers
    /// already stored keep the format they were written in.
    ///
    /// This is the PROCESS-WIDE diagnostic override, and it is separate from
    /// `SectorEncodeRequest::storage`: a request asking for Raw gets Raw, and the
    /// override additionally forces Raw on requests that did not ask. Callers with
    /// an opinion should set the mode on the request rather than reach for this.
    void setSectorCodecBypass(bool enabled);

    /// Reads the process-wide switch, which defaults from the `DX12_RAW_CODEC`
    /// environment variable so a bake on a worker thread needs no plumbing.
    bool sectorCodecBypassed();

    /**
     * @brief One sector's worth of pages to encode, wherever they live.
     *
     * `pageIndices` MUST BE IN ASCENDING SLOT ORDER and `occupancy` must have
     * exactly that many bits set. The codec pairs container index i with the i-th
     * SET BIT of the occupancy (voxelCodec.h), and the encoder consumes the pages
     * in the order they sit in its input buffer -- so a batch whose order and mask
     * disagree pairs every payload with another chunk's cell. `begin()` checks the
     * popcount, which catches a wrong COUNT; it cannot check the order, which is
     * why the caller's sort is documented as a requirement at both ends.
     */
    struct SectorEncodeRequest {
        /// Base of the cascade's page pool -- `getVoxelPool(0)` for the fine
        /// cascade, `getCoarsePool(lod)` for a coarse one. A parameter and not a
        /// member because it is the ONLY thing that differs between cascades.
        CUdeviceptr poolBase = 0;

        uint32_t lod = 0;
        uint32_t sectorIndex = 0;

        /// Pool page index per batch entry. At most kPagesPerSector.
        std::vector<uint32_t> pageIndices;

        /// Which of the sector's 64 slots these pages are.
        uint64_t occupancy = 0;

        /// Where the resulting container is filed. Carried through so the caller
        /// does not have to remember it across the two readback hops.
        BitstreamClass cls = BitstreamClass::Voxelized;

        /// Codec or no codec, for THIS encode. The process-wide bypass can force
        /// Raw on top of this; it can never force Compressed.
        VoxelStorageMode storage = VoxelStorageMode::Compressed;
    };

    /**
     * @brief Gathers a sector's pages, encodes them as one container, and brings
     *        the bytes back without ever blocking.
     *
     * Not thread-safe and single-flight. Driven from the tick that owns the pager.
     */
    class SectorEncoder {
    public:
        enum class Poll : uint8_t {
            Idle = 0,    ///< Nothing in flight.
            Running,     ///< In flight; the event has not fired.
            Completed,   ///< Bytes are ready. Read them, then call finish().
            Failed,      ///< The encode was lossy or malformed. Nothing to store.
        };

        bool initialize(CudaManager* cuda);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }
        bool inFlight() const { return m_stage != Stage::Idle; }

        /**
         * @brief Starts a sector encode.
         *
         * THE GATHER IS A COPY AND IT HAS TO BE. `encodeVolumetric()` consumes
         * a CONTIGUOUS run of `chunkCount * 32768` bytes -- that is the layout
         * densityArena.h opens by saying is "the encoder's input format" -- and a
         * sector's pages are wherever the arena happened to put them, which is
         * anywhere. So the batch is gathered into a 2 MiB device scratch with one
         * device-to-device copy per page, on the caller's stream, ordered ahead of
         * the encode. 64 copies of 32 KiB is a handful of microseconds of DMA
         * against an encode that is the pipeline's most expensive stage.
         *
         * @return false if an encode is already in flight, the request is
         *         malformed, or the launch was refused. Nothing is started.
         */
        bool begin(const SectorEncodeRequest& request, CUstream stream);

        /// Advances by at most one hop. NEVER BLOCKS -- completion is detected
        /// with cuEventQuery, exactly as VoxelBakePipeline detects its own stages.
        Poll poll();

        /// Blocks until the in-flight encode reaches Completed or Failed. For the
        /// forced path and for teardown, never on a tick.
        Poll drain();

        /// Valid only between a `Completed` poll and `finish()`.
        const uint8_t* container() const {
            return m_raw ? m_rawContainer.data() : m_pinnedPayload;
        }
        uint32_t containerBytes() const { return m_payloadBytes; }

        /// What `begin()` was called with. Valid while inFlight().
        const SectorEncodeRequest& request() const { return m_request; }

        /// Releases the in-flight state. Must be called after Completed or Failed.
        void finish();

        /// Encodes attempted, and the chunks they carried. `chunks / encodes` is
        /// THE NUMBER THIS FILE EXISTS FOR -- 1.0 is the shift-21 behaviour that
        /// lost to eviction by 100x, and anything near 64 is the batch working.
        uint64_t encodes() const { return m_encodes; }
        uint64_t chunksEncoded() const { return m_chunksEncoded; }
        uint64_t failures() const { return m_failures; }

    private:
        /// ReadingRaw is the bypass's single hop: there is no header to size the
        /// payload from, because the payload is `count * SVO_PAGE_VOXELS` and was
        /// known before the copy was issued.
        enum class Stage : uint8_t { Idle = 0, ReadingHeader, ReadingPayload, ReadingRaw };

        /// Builds the RAW container from the gathered pages sitting in
        /// `m_pinnedPayload`. Host only; called once the copy has landed.
        bool buildRawContainer();

        CudaManager* m_cuda = nullptr;
        VoxelEncoder m_encoder;

        /// kPagesPerSector * 32768 = 2 MiB. The contiguous run the encoder wants.
        CUdeviceptr m_dGather = 0;

        Stage m_stage = Stage::Idle;
        SectorEncodeRequest m_request;
        CUevent  m_event = nullptr;
        CUstream m_stream = nullptr;
        uint32_t m_payloadBytes = 0;

        /// PINNED. A device-to-host copy into pageable memory is staged through a
        /// driver bounce buffer and is not truly asynchronous, which would quietly
        /// put back the stall the two-hop readback exists to remove.
        VoxelBitstreamHeader* m_pinnedHeader = nullptr;
        uint32_t* m_pinnedCounters = nullptr;    ///< 3 * kPagesPerSector
        uint8_t*  m_pinnedPayload  = nullptr;
        size_t    m_pinnedPayloadCapacity = 0;

        /// Latched at begin(), so a switch flipped mid-flight cannot make the
        /// poll read the encode back through the other format's reader.
        bool m_raw = false;

        /// The bypass's container. Pageable, because it is built on the host
        /// after the one copy this path issues has already landed.
        std::vector<uint8_t> m_rawContainer;

        uint64_t m_encodes = 0;
        uint64_t m_chunksEncoded = 0;
        uint64_t m_failures = 0;
    };

    /**
     * @brief Uploads a sector container and scatters its chunks into pool pages.
     *
     * One per caller -- see the file header on why this is not shared.
     */
    class SectorDecoder {
    public:
        bool initialize(CudaManager* cuda);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        /**
         * @brief Decodes @p count chunks of @p container into @p pageIndices.
         *
         * THE DESTINATION PAGES MUST ALREADY BE ZERO. A decode writes only the
         * voxels it reconstructs -- air is absence, not a write -- so a page
         * holding anything else keeps the previous occupant's density wherever
         * this chunk is empty. voxelDecoder.h states this and it is the caller's
         * to satisfy; every caller here memsets first.
         *
         * AND @p pageIndices MUST BE IN THE CONTAINER'S OWN CHUNK ORDER, i.e.
         * ascending slot. Chunk i of the container lands in pageIndices[i]; the
         * container's chunks are in ascending slot order (packetContainer.h), so a
         * caller that builds its destination list any other way scatters real
         * geometry into the wrong cells.
         *
         * Asynchronous: everything is issued on @p stream and nothing is waited on.
         */
        /// THE CONTAINER'S OWN TAG PICKS THE PATH, not the bypass switch: a
        /// `VOXEL_FORMAT_RAW` container is copied straight into the pages and a
        /// CA one is decoded, whichever way the switch happens to be set.
        bool decode(const uint8_t* container, size_t bytes,
                    CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                    CUstream stream);

        /// Decodes served by copying raw pages rather than by launching the
        /// decoder. Zero on a run with the bypass off, and the counter to read
        /// when confirming a diagnostic run actually bypassed anything.
        uint64_t rawDecodes() const { return m_rawDecodes; }

        uint64_t decodes() const { return m_decodes; }
        uint64_t chunksDecoded() const { return m_chunksDecoded; }

    private:
        /// The bypass's decode: one host-to-device copy per page, no launch.
        bool decodeRaw(const uint8_t* container, size_t bytes,
                       CUdeviceptr poolBase, const uint32_t* pageIndices, uint32_t count,
                       CUstream stream);

        CudaManager* m_cuda = nullptr;
        VoxelDecoder m_decoder;

        CUdeviceptr m_dContainer = 0;
        size_t      m_containerCapacity = 0;

        /// kPagesPerSector uint32s, reused per decode.
        CUdeviceptr m_dPageIndices = 0;

        uint64_t m_decodes = 0;
        uint64_t m_chunksDecoded = 0;
        uint64_t m_rawDecodes = 0;
    };

} // namespace compute::svo
