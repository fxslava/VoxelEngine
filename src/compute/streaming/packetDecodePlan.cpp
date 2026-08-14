#include "compute/streaming/packetDecodePlan.h"

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/voxelPacket.h"

namespace compute::streaming {

const char* toString(DecodePlanStatus status) {
    switch (status) {
        case DecodePlanStatus::Ok:                 return "Ok";
        case DecodePlanStatus::PayloadTooShort:    return "PayloadTooShort";
        case DecodePlanStatus::BadStreamTag:       return "BadStreamTag";
        case DecodePlanStatus::ChunkCountMismatch: return "ChunkCountMismatch";
        case DecodePlanStatus::TocOutOfRange:      return "TocOutOfRange";
        case DecodePlanStatus::UnresolvedPage:     return "UnresolvedPage";
    }
    return "?";
}

void packetSlotsInContainerOrder(uint64_t occupancy, std::vector<uint32_t>& outSlots) {
    outSlots.clear();
    outSlots.reserve(popcount64(occupancy));

    // Ascending slot order, which is what makes container index == rank among
    // set bits. A plain scan of 64 bits rather than a bit-scan intrinsic: this
    // runs once per packet decode, not per voxel, and voxelPacket.cpp already
    // documents why this file avoids __popcnt64 and friends.
    for (uint32_t slot = 0; slot < kChunksPerPacket; ++slot) {
        if (occupancy & (1ull << slot)) outSlots.push_back(slot);
    }
}

DecodePlanStatus buildPacketDecodePlan(uint64_t occupancy,
                                       const uint8_t* payload,
                                       size_t payloadBytes,
                                       const uint32_t pageForSlot[kChunksPerPacket],
                                       std::vector<uint32_t>& outPageIndices) {
    outPageIndices.clear();

    if (!payload || payloadBytes < kVoxelBitstreamHeaderSize) {
        return DecodePlanStatus::PayloadTooShort;
    }

    const auto* header = reinterpret_cast<const VoxelBitstreamHeader*>(payload);

    // The tag is checked before the count is trusted. A payload that is not a
    // container at all will still have *some* value in its first word, and
    // sizing a TOC walk from it is how a bad read becomes an out-of-bounds one.
    if (!isVoxelStreamTagValid(header->reserved[0], VOXEL_FORMAT_CA)) {
        return DecodePlanStatus::BadStreamTag;
    }

    const uint32_t occupancyCount = popcount64(occupancy);
    if (header->chunkCount != occupancyCount) {
        return DecodePlanStatus::ChunkCountMismatch;
    }
    if (occupancyCount == 0) {
        return DecodePlanStatus::Ok;  // An empty packet is legal and decodes to nothing.
    }

    const size_t tocBytes = static_cast<size_t>(occupancyCount) * kVoxelTOCEntrySize;
    if (payloadBytes < kVoxelBitstreamHeaderSize + tocBytes) {
        return DecodePlanStatus::PayloadTooShort;
    }

    const auto* toc = reinterpret_cast<const VoxelChunkTOCEntry*>(
        payload + kVoxelBitstreamHeaderSize);

    outPageIndices.reserve(occupancyCount);

    // One pass over the set bits in ascending order, which visits container
    // entries 0..n-1 in order. See the ordering argument in the header.
    uint32_t containerIdx = 0;
    for (uint32_t slot = 0; slot < kChunksPerPacket; ++slot) {
        if ((occupancy & (1ull << slot)) == 0) continue;

        // Every chunk's data must lie inside the payload. The decoder trusts
        // dataOffset -- on the device it is a pointer add with nothing to check
        // against -- so this is the only place it can be checked at all.
        if (toc[containerIdx].dataOffset >= payloadBytes) {
            outPageIndices.clear();
            return DecodePlanStatus::TocOutOfRange;
        }

        const uint32_t page = pageForSlot[slot];
        if (page == kNoPage) {
            outPageIndices.clear();
            return DecodePlanStatus::UnresolvedPage;
        }

        outPageIndices.push_back(page);
        ++containerIdx;
    }

    return DecodePlanStatus::Ok;
}

} // namespace compute::streaming
