#pragma once

#include "compute/streaming/packetSpace.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {
    enum class PacketState : uint8_t {
        Unloaded = 0,
        LoadingFromDisk,
        InRam,
        UploadingToVram,
        InVram,
        EvictingToRam,
        WritingToDisk,
        Failed,

        Count
    };

    const char* toString(PacketState state);

    bool isLegalTransition(PacketState from, PacketState to);

    bool isInFlight(PacketState state);

    bool hasRamResidency(PacketState state);

    bool hasVramResidency(PacketState state);

    enum class RamStage : uint8_t {
        Absent = 0,
        Reading,
        Resident,
        Writing,
        Failed,
    };

    enum class VramStage : uint8_t {
        Absent = 0,
        Uploading,
        Resident,
        Downloading,
        Failed,
    };

    const char* toString(RamStage stage);
    const char* toString(VramStage stage);

    PacketState composeState(RamStage ram, VramStage vram);

#pragma pack(push, 1)
    struct PacketBlobHeader {
        uint32_t magic;
        uint32_t version;

        uint64_t occupancy;
        int32_t  px, py, pz;
        uint32_t chunkCount;
        uint32_t payloadBytes;
        uint32_t payloadHash;
        uint32_t reserved[2];
    };
#pragma pack(pop)

    static_assert(sizeof(PacketBlobHeader) == 48, "packet blob header must stay 48 bytes");

    constexpr uint32_t kPacketBlobMagic   = 0x544B5056u;
    constexpr uint32_t kPacketBlobVersion = 1;

    uint32_t packetHash(const void* data, size_t bytes);

    size_t encodePacketBlob(const PacketCoord& coord, uint64_t occupancy,
                            const uint8_t* payload, size_t payloadBytes,
                            std::vector<uint8_t>& out);

    enum class BlobStatus : uint8_t {
        Ok = 0,
        TooShort,
        BadMagic,
        BadVersion,
        SizeMismatch,
        HashMismatch,
    };

    const char* toString(BlobStatus status);

    BlobStatus decodePacketBlob(const uint8_t* blob, size_t blobBytes,
                                PacketBlobHeader& outHeader, size_t& outPayloadOffset);

    struct VramSlot {
        uint64_t offset   = 0;
        uint32_t bytes    = 0;
        uint32_t capacity = 0;

        bool valid() const { return capacity != 0; }
    };

    struct VoxelPacket {
        PacketCoord coord{};
        uint32_t    index = kInvalidPacketIndex;

        PacketState state = PacketState::Unloaded;

        uint64_t occupancy = 0;

        VramSlot vram{};

        uint64_t generation = 0;

        uint64_t diskGeneration = 0;

        uint64_t lastTouchTick = 0;

        float lastDistance = 0.0f;

        uint32_t pins = 0;

        size_t payloadBytes = 0;

        bool vramDirty = false;

        bool wantRam  = false;
        bool wantVram = false;

        uint64_t retryAfterTick = 0;

        bool dirty() const { return generation != diskGeneration; }
        bool pinned() const { return pins != 0; }

        uint32_t chunkCount() const;
    };

    uint32_t popcount64(uint64_t v);

}
