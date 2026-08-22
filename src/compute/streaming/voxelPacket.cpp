#include "compute/streaming/voxelPacket.h"

#include <cstring>

namespace compute::streaming {
    const char* toString(PacketState state) {
        switch (state) {
            case PacketState::Unloaded:        return "Unloaded";
            case PacketState::LoadingFromDisk: return "LoadingFromDisk";
            case PacketState::InRam:           return "InRam";
            case PacketState::UploadingToVram: return "UploadingToVram";
            case PacketState::InVram:          return "InVram";
            case PacketState::EvictingToRam:   return "EvictingToRam";
            case PacketState::WritingToDisk:   return "WritingToDisk";
            case PacketState::Failed:          return "Failed";
            default:                           return "?";
        }
    }

    const char* toString(BlobStatus status) {
        switch (status) {
            case BlobStatus::Ok:           return "Ok";
            case BlobStatus::TooShort:     return "TooShort";
            case BlobStatus::BadMagic:     return "BadMagic";
            case BlobStatus::BadVersion:   return "BadVersion";
            case BlobStatus::SizeMismatch: return "SizeMismatch";
            case BlobStatus::HashMismatch: return "HashMismatch";
            default:                       return "?";
        }
    }

    bool isLegalTransition(PacketState from, PacketState to) {
        if (from == to) return true;

        switch (from) {
            case PacketState::Unloaded:
                return to == PacketState::LoadingFromDisk;

            case PacketState::LoadingFromDisk:
                return to == PacketState::InRam
                    || to == PacketState::Failed
                    || to == PacketState::Unloaded;

            case PacketState::InRam:
                return to == PacketState::UploadingToVram
                    || to == PacketState::WritingToDisk
                    || to == PacketState::Unloaded;

            case PacketState::UploadingToVram:
                return to == PacketState::InVram
                    || to == PacketState::InRam
                    || to == PacketState::Failed;

            case PacketState::InVram:
                return to == PacketState::InRam
                    || to == PacketState::EvictingToRam;

            case PacketState::EvictingToRam:
                return to == PacketState::InRam
                    || to == PacketState::Failed;

            case PacketState::WritingToDisk:
                return to == PacketState::Unloaded
                    || to == PacketState::Failed;

            case PacketState::Failed:
                return to == PacketState::Unloaded;

            default:
                return false;
        }
    }

    bool isInFlight(PacketState state) {
        return state == PacketState::LoadingFromDisk
            || state == PacketState::UploadingToVram
            || state == PacketState::EvictingToRam
            || state == PacketState::WritingToDisk;
    }

    bool hasRamResidency(PacketState state) {
        return state == PacketState::InRam
            || state == PacketState::UploadingToVram
            || state == PacketState::WritingToDisk;
    }

    bool hasVramResidency(PacketState state) {
        return state == PacketState::InVram
            || state == PacketState::EvictingToRam;
    }

    const char* toString(RamStage stage) {
        switch (stage) {
            case RamStage::Absent:   return "Absent";
            case RamStage::Reading:  return "Reading";
            case RamStage::Resident: return "Resident";
            case RamStage::Writing:  return "Writing";
            case RamStage::Failed:   return "Failed";
            default:                 return "?";
        }
    }

    const char* toString(VramStage stage) {
        switch (stage) {
            case VramStage::Absent:      return "Absent";
            case VramStage::Uploading:   return "Uploading";
            case VramStage::Resident:    return "Resident";
            case VramStage::Downloading: return "Downloading";
            case VramStage::Failed:      return "Failed";
            default:                     return "?";
        }
    }

    PacketState composeState(RamStage ram, VramStage vram) {
        switch (vram) {
            case VramStage::Resident:    return PacketState::InVram;
            case VramStage::Downloading: return PacketState::EvictingToRam;
            case VramStage::Uploading:   return PacketState::UploadingToVram;
            case VramStage::Failed:      return PacketState::Failed;
            case VramStage::Absent:      break;
            default:                     return PacketState::Failed;
        }

        switch (ram) {
            case RamStage::Reading:  return PacketState::LoadingFromDisk;
            case RamStage::Resident: return PacketState::InRam;
            case RamStage::Writing:  return PacketState::WritingToDisk;
            case RamStage::Failed:   return PacketState::Failed;
            case RamStage::Absent:   return PacketState::Unloaded;
            default:                 return PacketState::Failed;
        }
    }

    uint32_t packetHash(const void* data, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint32_t h = 2166136261u;
        for (size_t i = 0; i < bytes; ++i) {
            h ^= p[i];
            h *= 16777619u;
        }
        return h;
    }

    size_t encodePacketBlob(const PacketCoord& coord, uint64_t occupancy,
                            const uint8_t* payload, size_t payloadBytes,
                            std::vector<uint8_t>& out) {
        PacketBlobHeader header{};
        header.magic        = kPacketBlobMagic;
        header.version      = kPacketBlobVersion;
        header.px           = coord.px;
        header.py           = coord.py;
        header.pz           = coord.pz;
        header.occupancy    = occupancy;
        header.chunkCount   = popcount64(occupancy);
        header.payloadBytes = static_cast<uint32_t>(payloadBytes);
        header.payloadHash  = payloadBytes ? packetHash(payload, payloadBytes) : 0u;
        header.reserved[0]  = 0;
        header.reserved[1]  = 0;

        const size_t before = out.size();
        out.resize(before + sizeof(PacketBlobHeader) + payloadBytes);
        std::memcpy(out.data() + before, &header, sizeof(PacketBlobHeader));
        if (payloadBytes)
            std::memcpy(out.data() + before + sizeof(PacketBlobHeader), payload, payloadBytes);

        return out.size() - before;
    }

    BlobStatus decodePacketBlob(const uint8_t* blob, size_t blobBytes,
                                PacketBlobHeader& outHeader, size_t& outPayloadOffset) {
        if (!blob || blobBytes < sizeof(PacketBlobHeader)) return BlobStatus::TooShort;

        PacketBlobHeader header{};
        std::memcpy(&header, blob, sizeof(PacketBlobHeader));

        if (header.magic != kPacketBlobMagic)     return BlobStatus::BadMagic;
        if (header.version > kPacketBlobVersion)  return BlobStatus::BadVersion;

        const size_t total = sizeof(PacketBlobHeader) + header.payloadBytes;

        if (blobBytes != total) return BlobStatus::SizeMismatch;

        const uint32_t hash = header.payloadBytes
            ? packetHash(blob + sizeof(PacketBlobHeader), header.payloadBytes)
            : 0u;
        if (hash != header.payloadHash) return BlobStatus::HashMismatch;

        outHeader        = header;
        outPayloadOffset = sizeof(PacketBlobHeader);
        return BlobStatus::Ok;
    }

    uint32_t popcount64(uint64_t v) {
        v = v - ((v >> 1) & 0x5555555555555555ull);
        v = (v & 0x3333333333333333ull) + ((v >> 2) & 0x3333333333333333ull);
        v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0Full;
        return static_cast<uint32_t>((v * 0x0101010101010101ull) >> 56);
    }

    uint32_t VoxelPacket::chunkCount() const {
        return popcount64(occupancy);
    }

}
