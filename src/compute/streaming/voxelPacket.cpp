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
        // Re-affirming a state is always legal. A tick that decides a packet
        // should stay where it is must not look like a violation, or every
        // no-op would have to be special-cased at every call site.
        if (from == to) return true;

        switch (from) {
            case PacketState::Unloaded:
                // Only inbound. A packet with nothing behind it cannot be
                // uploaded and cannot be written back.
                return to == PacketState::LoadingFromDisk;

            case PacketState::LoadingFromDisk:
                // Unloaded is the cancellation path: a read whose packet left
                // the prefetch radius before it completed is thrown away.
                return to == PacketState::InRam
                    || to == PacketState::Failed
                    || to == PacketState::Unloaded;

            case PacketState::InRam:
                return to == PacketState::UploadingToVram   // inbound
                    || to == PacketState::WritingToDisk     // outbound, dirty
                    || to == PacketState::Unloaded;         // outbound, clean

            case PacketState::UploadingToVram:
                // Back to InRam is both cancellation and upload failure: the
                // host copy is still valid either way, which is exactly why the
                // RAM payload is held for the duration of the transfer.
                return to == PacketState::InVram
                    || to == PacketState::InRam
                    || to == PacketState::Failed;

            case PacketState::InVram:
                // TWO demotions, and the distinction is the whole reason the
                // VRAM band is a subset of the RAM band rather than a separate
                // residency. A packet whose device copy is identical to its
                // host copy -- which is every packet nothing has edited on the
                // GPU -- demotes by FREEING ITS BLOCK, with no transfer at all;
                // its state simply falls back to what the RAM tier still says.
                // Only a packet whose device copy is newer has to be read back,
                // and that is the EvictingToRam path.
                //
                // Forcing every demotion through a download would put a PCIe
                // copy on the exit of every packet the camera drives past, to
                // recover bytes the host already has.
                return to == PacketState::InRam
                    || to == PacketState::EvictingToRam;

            case PacketState::EvictingToRam:
                return to == PacketState::InRam
                    || to == PacketState::Failed;

            case PacketState::WritingToDisk:
                return to == PacketState::Unloaded
                    || to == PacketState::Failed;

            case PacketState::Failed:
                // The only way out is a full retry from the bottom of the
                // waterfall. Resuming a failed transfer would mean trusting a
                // buffer whose contents are exactly what is in doubt.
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
        // UploadingToVram counts: the host copy is the transfer's source and
        // must not be freed under it. EvictingToRam does NOT -- the host buffer
        // exists but is still being filled, so reading it would return garbage.
        return state == PacketState::InRam
            || state == PacketState::UploadingToVram
            || state == PacketState::WritingToDisk;
    }

    bool hasVramResidency(PacketState state) {
        // EvictingToRam counts: the device copy is the transfer's source and
        // its slot must not be handed to another packet until it lands.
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

    // ── Hash and container ───────────────────────────────────────────────────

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
        // Exact, not "at least". A blob longer than its header says is a
        // concatenation error, and reading the prefix of it would succeed
        // silently -- which is how a store with a bad index quietly serves the
        // wrong packet forever.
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
        // The portable Hamming-weight fold. __popcnt64 is an SSE4.2 intrinsic
        // and this is not hot enough to justify a runtime feature check.
        v = v - ((v >> 1) & 0x5555555555555555ull);
        v = (v & 0x3333333333333333ull) + ((v >> 2) & 0x3333333333333333ull);
        v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0Full;
        return static_cast<uint32_t>((v * 0x0101010101010101ull) >> 56);
    }

    uint32_t VoxelPacket::chunkCount() const {
        return popcount64(occupancy);
    }

} // namespace compute::streaming
