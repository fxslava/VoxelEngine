#pragma once

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetSpace.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {
    enum class ContainerStatus : uint8_t {
        Ok = 0,
        TooShort,
        BadStreamTag,
        CountMismatch,
        BlockOutOfRange,
        SlotOutOfRange,
        NotPresent,
        FormatMismatch,
    };

    const char* toString(ContainerStatus status);

    struct ContainerChunkView {
        uint32_t slot = 0;

        const uint8_t* data = nullptr;
        size_t bytes = 0;

        uint16_t seedCount    = 0;
        uint16_t payloadCount = 0;
        uint32_t volumeCount  = 0;
        uint32_t volumeOffset = 0;
    };

    ContainerStatus readContainer(const uint8_t* container, size_t bytes,
                                  std::vector<ContainerChunkView>& out);

    uint64_t containerOccupancy(const uint8_t* container, size_t bytes);

    uint32_t containerFormat(const uint8_t* container, size_t bytes);

    ContainerStatus buildContainer(const std::vector<ContainerChunkView>& chunks,
                                   std::vector<uint8_t>& out,
                                   uint32_t format = compute::VOXEL_FORMAT_CA);

    ContainerStatus mergeContainers(const uint8_t* base, size_t baseBytes,
                                    const uint8_t* incoming, size_t incomingBytes,
                                    std::vector<uint8_t>& out);

    ContainerStatus retagSingleChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                     std::vector<uint8_t>& out);

    ContainerStatus removeChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                std::vector<uint8_t>& out);

    ContainerStatus extractChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                 std::vector<uint8_t>& out);

    inline size_t containerBlockBytes(uint16_t seedCount, uint16_t payloadCount,
                                      uint32_t volumeCount) {
        return static_cast<size_t>(seedCount) * 2u
             + static_cast<size_t>(payloadCount) * 2u
             + static_cast<size_t>(volumeCount) * 4u;
    }

}
