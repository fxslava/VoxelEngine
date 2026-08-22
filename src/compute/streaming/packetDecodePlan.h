#pragma once

#include "compute/streaming/packetSpace.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {
    static constexpr uint32_t kNoPage = 0xFFFFFFFFu;

    enum class DecodePlanStatus : uint8_t {
        Ok = 0,
        PayloadTooShort,
        BadStreamTag,
        ChunkCountMismatch,
        TocOutOfRange,
        UnresolvedPage,
        OccupancyMismatch,
    };

    const char* toString(DecodePlanStatus status);

    DecodePlanStatus buildPacketDecodePlan(uint64_t occupancy,
                                           const uint8_t* payload,
                                           size_t payloadBytes,
                                           const uint32_t pageForSlot[kChunksPerPacket],
                                           std::vector<uint32_t>& outPageIndices);

    void packetSlotsInContainerOrder(uint64_t occupancy, std::vector<uint32_t>& outSlots);

}
