// voxelCodec.h
//
// Single source of truth for the WaveCA wire format. Included by the engine, by
// the CPU reference implementations under tests/reference, and -- via the
// "-I<src>" that CudaPTX.cmake passes to nvcc -- by src/kernels/voxel_encoder.cu
// itself, so the packers and the readers cannot drift apart.
#pragma once

#include <cstdint>

// The tag helpers are called from both the packer kernels and host-side readers.
// Under nvcc a plain constexpr function is host-only, so annotate accordingly
// rather than reaching for --expt-relaxed-constexpr.
#if defined(__CUDACC__)
    #define VOXEL_CODEC_FN __host__ __device__ constexpr
#else
    #define VOXEL_CODEC_FN constexpr
#endif

namespace compute {
// STRICTLY forbid the compiler from inserting padding bytes!
// This guarantees the header sizes match bit-for-bit between CPU and GPU.
#pragma pack(push, 1)

    /**
     * @brief The container header.
     *
     * ── WHY THERE IS AN OCCUPANCY WORD IN HERE ───────────────────────────────
     *
     * A container stores its chunks POSITIONALLY: chunk i is TOC entry i, and
     * nothing in the TOC says which cell of the world that chunk came from
     * (`chunkX/Y/Z` are historical names -- the packer writes a batch index, a
     * volume count and a volume offset into those three words). That is fine
     * while a container is a dense run of chunks and the caller remembers where
     * the run started.
     *
     * It stops being fine the moment a container describes a SPARSE
     * macro-block, which is exactly what the pager needs in order to hand its
     * work to the packet tiers. The two disagree about units:
     *
     *   * the pager encodes what is dirty -- an arbitrary subset of a region;
     *   * the waterfall stores and moves packets, 4x4x4 = 64 chunks at a time,
     *     and its whole value is packet-granular I/O.
     *
     * Bridging them means one container that carries k <= 64 chunks and says
     * WHICH 64th each one is. Sixty-four is a uint64_t of bits, one per slot in
     * macro order, and popcount(occupancy) == chunkCount. Container index i is
     * then the i-th SET BIT -- a rank among set bits, not a slot number, which
     * is the trap packetDecodePlan.h spends its header on.
     *
     * Held as two uint32 words rather than one uint64 because the packer
     * kernels index this structure as `uint32_t* header` and write it word by
     * word; a 64-bit member would be spelled two different ways on the two
     * sides of the same 24 bytes. Use packetOccupancy() / setPacketOccupancy()
     * rather than touching the words.
     *
     * ⚠️ THE OCCUPANCY IS ONLY MEANINGFUL AT VERSION >= 2. Version 1 streams had
     * a 16-byte header, so these words were the first two TOC bytes -- which is
     * why isVoxelStreamTagValid() now REJECTS version 1 outright rather than
     * treating it as an older-but-readable variant. There is no persisted v1
     * data to migrate; the packet cache is derived and is rebuilt on demand.
     */
    struct VoxelBitstreamHeader {
        uint32_t chunkCount;
        uint32_t totalSizeBytes;
        uint32_t reserved[2];      ///< [0] is the stream tag; [1] is still free.
        uint32_t occupancyLo;      ///< Slots 0..31 of the macro-block.
        uint32_t occupancyHi;      ///< Slots 32..63.
    };

    struct VoxelChunkTOCEntry {
        uint32_t chunkX, chunkY, chunkZ;
        uint32_t dataOffset;
        uint16_t seedCount;
        uint16_t payloadCount;
    };

#pragma pack(pop)

    // The kernels index the header and the TOC through raw uint32_t casts with
    // these sizes hardcoded, so pin them here rather than trusting the packing
    // pragma to have been honoured.
    static_assert(sizeof(VoxelBitstreamHeader) == 24, "Bitstream header must stay 24 bytes");
    static_assert(sizeof(VoxelChunkTOCEntry)   == 20, "TOC entry must stay 20 bytes");

    constexpr uint32_t kVoxelBitstreamHeaderSize = 24;
    constexpr uint32_t kVoxelTOCEntrySize        = 20;

    /// Chunks one container may describe -- the width of the occupancy word.
    /// Mirrors streaming::kChunksPerPacket, which this file cannot include (it
    /// is compiled by nvcc as well); packetSpace.cpp static_asserts they agree.
    constexpr uint32_t kVoxelMaxChunksPerContainer = 64;

    /**
     * @brief Which layout the chunk payloads of a stream are in.
     *
     * Both layouts share the header and the 20-byte TOC entry, but reinterpret
     * the trailing count word differently: the CA form packs two uint16 counts
     * where the tile form writes a single uint32. Without a discriminator the two
     * are indistinguishable, and a reader that guesses wrong gets a plausible
     * garbage count rather than an error.
     */
    enum VoxelStreamFormat : uint32_t {
        VOXEL_FORMAT_CA        = 1,  ///< Seeds + child masks + densities (encoder/decoder).
        VOXEL_FORMAT_UINT4_TILE = 2, ///< 2x2 tile masks + offsets + dense densities (renderer).

        /// No codec at all: each block is one page's densities verbatim, one
        /// byte per voxel, and `payloadCount` is half that length so the block
        /// still measures 2s + 2p + 4v like every other. Written only by the
        /// codec bypass (sectorCodec.h) and never by the encoder kernels.
        ///
        /// ⚠️ IT IS A CONTAINER FORMAT AND NOT A FLAG, so a raw container
        /// decodes correctly after the bypass is switched off and a CA one
        /// decodes correctly while it is on. A global mode instead of a tag
        /// would reconstruct one format's bytes through the other's reader,
        /// which is the same "real geometry in the wrong cells" this whole
        /// experiment exists to rule out.
        VOXEL_FORMAT_RAW       = 3,
    };

    /// 'W','C' -- occupies the low 16 bits of the tag.
    constexpr uint32_t kVoxelStreamMagic   = 0x4357u;
    /// Bumped whenever the meaning of an existing field changes.
    /// 2: the header grew from 16 to 24 bytes to carry the occupancy word.
    constexpr uint32_t kVoxelStreamVersion = 2;

    /// The oldest version this build can read. NOT 1: a version-1 stream has a
    /// 16-byte header, so every TOC offset in it is eight bytes off from where
    /// a reader here would look. A stream whose LAYOUT differs is unreadable,
    /// not old -- and reading it anyway produces plausible garbage rather than
    /// an error, which is the whole reason this constant exists separately from
    /// the version above.
    constexpr uint32_t kVoxelStreamMinVersion = 2;

    /**
     * @brief Builds the tag written to VoxelBitstreamHeader::reserved[0].
     *
     * Layout: [31..24] version | [23..16] format | [15..0] magic.
     * Streams produced before this field existed carry uninitialised device
     * memory here, so a reader must treat a bad magic as "unknown, reject",
     * never as "old but fine".
     */
    VOXEL_CODEC_FN uint32_t makeVoxelStreamTag(uint32_t format, uint32_t version = kVoxelStreamVersion) {
        return kVoxelStreamMagic | (format << 16) | (version << 24);
    }

    VOXEL_CODEC_FN uint32_t voxelStreamTagMagic(uint32_t tag)   { return tag & 0xFFFFu; }
    VOXEL_CODEC_FN uint32_t voxelStreamTagFormat(uint32_t tag)  { return (tag >> 16) & 0xFFu; }
    VOXEL_CODEC_FN uint32_t voxelStreamTagVersion(uint32_t tag) { return (tag >> 24) & 0xFFu; }

    /// True if @p tag is a WaveCA tag of the given format at a version we can read.
    VOXEL_CODEC_FN bool isVoxelStreamTagValid(uint32_t tag, uint32_t expectedFormat) {
        return voxelStreamTagMagic(tag) == kVoxelStreamMagic
            && voxelStreamTagFormat(tag) == expectedFormat
            && voxelStreamTagVersion(tag) >= kVoxelStreamMinVersion
            && voxelStreamTagVersion(tag) <= kVoxelStreamVersion;
    }

    /// True if @p tag names a per-slot CONTAINER -- CA or RAW. Both share the
    /// header, the 20-byte TOC and the 2s + 2p + 4v block length, which is
    /// everything the host-side splice in packetContainer.h touches; they differ
    /// only in what the block's bytes mean, which only a decode reads.
    VOXEL_CODEC_FN bool isVoxelContainerTag(uint32_t tag) {
        return isVoxelStreamTagValid(tag, VOXEL_FORMAT_CA)
            || isVoxelStreamTagValid(tag, VOXEL_FORMAT_RAW);
    }

    // ── The occupancy word ────────────────────────────────────────────────────
    //
    // Read and written through these rather than through the two members, so
    // the split into words stays an encoding detail of the wire format.

    VOXEL_CODEC_FN uint64_t joinVoxelOccupancy(uint32_t lo, uint32_t hi) {
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }

    inline uint64_t packetOccupancy(const VoxelBitstreamHeader& header) {
        return joinVoxelOccupancy(header.occupancyLo, header.occupancyHi);
    }

    inline void setPacketOccupancy(VoxelBitstreamHeader& header, uint64_t occupancy) {
        header.occupancyLo = static_cast<uint32_t>(occupancy & 0xFFFFFFFFu);
        header.occupancyHi = static_cast<uint32_t>(occupancy >> 32);
    }

    /**
     * @brief The occupancy a DENSE batch of @p chunkCount chunks has.
     *
     * The low @p chunkCount bits set: chunk i is slot i. Every caller that
     * encodes a plain contiguous run -- which is every caller that existed
     * before macro-blocks -- wants this, and it keeps such a container
     * self-describing instead of leaving the word zero and indistinguishable
     * from a container that forgot to set it.
     *
     * A shift of 64 is undefined behaviour, so the full case is spelled out
     * rather than reached by arithmetic.
     */
    VOXEL_CODEC_FN uint64_t denseVoxelOccupancy(uint32_t chunkCount) {
        return (chunkCount >= kVoxelMaxChunksPerContainer)
             ? ~0ull
             : ((1ull << chunkCount) - 1ull);
    }

    /// popcount, without needing an intrinsic that host and device spell
    /// differently. Runs once per container, never per voxel.
    VOXEL_CODEC_FN uint32_t voxelOccupancyCount(uint64_t occupancy) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            if ((occupancy >> i) & 1ull) ++n;
        }
        return n;
    }
}
