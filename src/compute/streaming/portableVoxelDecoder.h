#pragma once

#include "compute/streaming/packetContainer.h"

#include <array>

namespace compute::streaming {
    using VoxelPage = std::array<uint8_t, 32 * 32 * 32>;

    // Views alias bytes. An entry's slot is the index of its occupancy bit, not TOC rank.
    bool parseVoxelSector(const std::vector<uint8_t>& bytes, uint32_t format, uint64_t occupancy,
                          std::vector<ContainerChunkView>& views);
    bool decodeVoxelChunk(const ContainerChunkView& view, uint32_t format, VoxelPage& page);

    // Lossless CPU writer of CUDA v2 shell + volume payloads. The returned view borrows bytes.
    ContainerChunkView encodeVoxelChunk(uint32_t slot, const uint8_t* page,
                                        std::vector<uint8_t>& bytes);
}
