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
        case DecodePlanStatus::OccupancyMismatch:  return "OccupancyMismatch";
    }
    return "?";
}

void packetSlotsInContainerOrder(uint64_t occupancy, std::vector<uint32_t>& outSlots) {
    outSlots.clear();
    outSlots.reserve(popcount64(occupancy));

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

    if (!isVoxelStreamTagValid(header->reserved[0], VOXEL_FORMAT_CA)) {
        return DecodePlanStatus::BadStreamTag;
    }

    const uint64_t declared = packetOccupancy(*header);
    if (declared != occupancy) {
        return DecodePlanStatus::OccupancyMismatch;
    }

    const uint32_t occupancyCount = popcount64(occupancy);
    if (header->chunkCount != occupancyCount) {
        return DecodePlanStatus::ChunkCountMismatch;
    }
    if (occupancyCount == 0) {
        return DecodePlanStatus::Ok;
    }

    const size_t tocBytes = static_cast<size_t>(occupancyCount) * kVoxelTOCEntrySize;
    if (payloadBytes < kVoxelBitstreamHeaderSize + tocBytes) {
        return DecodePlanStatus::PayloadTooShort;
    }

    const auto* toc = reinterpret_cast<const VoxelChunkTOCEntry*>(
        payload + kVoxelBitstreamHeaderSize);

    outPageIndices.reserve(occupancyCount);

    uint32_t containerIdx = 0;
    for (uint32_t slot = 0; slot < kChunksPerPacket; ++slot) {
        if ((occupancy & (1ull << slot)) == 0) continue;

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

}
