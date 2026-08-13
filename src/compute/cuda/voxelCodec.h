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

    struct VoxelBitstreamHeader {
        uint32_t chunkCount;
        uint32_t totalSizeBytes;
        uint32_t reserved[2];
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
    static_assert(sizeof(VoxelBitstreamHeader) == 16, "Bitstream header must stay 16 bytes");
    static_assert(sizeof(VoxelChunkTOCEntry)   == 20, "TOC entry must stay 20 bytes");

    constexpr uint32_t kVoxelBitstreamHeaderSize = 16;
    constexpr uint32_t kVoxelTOCEntrySize        = 20;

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
    };

    /// 'W','C' -- occupies the low 16 bits of the tag.
    constexpr uint32_t kVoxelStreamMagic   = 0x4357u;
    /// Bumped whenever the meaning of an existing field changes.
    constexpr uint32_t kVoxelStreamVersion = 1;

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
            && voxelStreamTagVersion(tag) <= kVoxelStreamVersion;
    }
}
