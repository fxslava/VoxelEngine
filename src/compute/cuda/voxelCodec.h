#pragma once

#include <cstdint>

#if defined(__CUDACC__)
    #define VOXEL_CODEC_FN __host__ __device__ constexpr
#else
    #define VOXEL_CODEC_FN constexpr
#endif

namespace compute {
#pragma pack(push, 1)

    struct VoxelBitstreamHeader {
        uint32_t chunkCount;
        uint32_t totalSizeBytes;
        uint32_t reserved[2];
        uint32_t occupancyLo;
        uint32_t occupancyHi;
    };

    struct VoxelChunkTOCEntry {
        uint32_t chunkX, chunkY, chunkZ;
        uint32_t dataOffset;
        uint16_t seedCount;
        uint16_t payloadCount;
    };

#pragma pack(pop)

    static_assert(sizeof(VoxelBitstreamHeader) == 24, "Bitstream header must stay 24 bytes");
    static_assert(sizeof(VoxelChunkTOCEntry)   == 20, "TOC entry must stay 20 bytes");

    constexpr uint32_t kVoxelBitstreamHeaderSize = 24;
    constexpr uint32_t kVoxelTOCEntrySize        = 20;

    constexpr uint32_t kVoxelMaxChunksPerContainer = 64;

    enum VoxelStreamFormat : uint32_t {
        VOXEL_FORMAT_CA        = 1,
        VOXEL_FORMAT_UINT4_TILE = 2,
        VOXEL_FORMAT_RAW       = 3,
    };

    constexpr uint32_t kVoxelStreamMagic   = 0x4357u;

    constexpr uint32_t kVoxelStreamVersion = 2;

    constexpr uint32_t kVoxelStreamMinVersion = 2;

    VOXEL_CODEC_FN uint32_t makeVoxelStreamTag(uint32_t format, uint32_t version = kVoxelStreamVersion) {
        return kVoxelStreamMagic | (format << 16) | (version << 24);
    }

    VOXEL_CODEC_FN uint32_t voxelStreamTagMagic(uint32_t tag)   { return tag & 0xFFFFu; }
    VOXEL_CODEC_FN uint32_t voxelStreamTagFormat(uint32_t tag)  { return (tag >> 16) & 0xFFu; }
    VOXEL_CODEC_FN uint32_t voxelStreamTagVersion(uint32_t tag) { return (tag >> 24) & 0xFFu; }

    VOXEL_CODEC_FN bool isVoxelStreamTagValid(uint32_t tag, uint32_t expectedFormat) {
        return voxelStreamTagMagic(tag) == kVoxelStreamMagic
            && voxelStreamTagFormat(tag) == expectedFormat
            && voxelStreamTagVersion(tag) >= kVoxelStreamMinVersion
            && voxelStreamTagVersion(tag) <= kVoxelStreamVersion;
    }

    VOXEL_CODEC_FN bool isVoxelContainerTag(uint32_t tag) {
        return isVoxelStreamTagValid(tag, VOXEL_FORMAT_CA)
            || isVoxelStreamTagValid(tag, VOXEL_FORMAT_RAW);
    }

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

    VOXEL_CODEC_FN uint64_t denseVoxelOccupancy(uint32_t chunkCount) {
        return (chunkCount >= kVoxelMaxChunksPerContainer)
             ? ~0ull
             : ((1ull << chunkCount) - 1ull);
    }

    VOXEL_CODEC_FN uint32_t voxelOccupancyCount(uint64_t occupancy) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            if ((occupancy >> i) & 1ull) ++n;
        }
        return n;
    }
}
