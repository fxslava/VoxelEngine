#pragma once

#include "compute/svo/csgContracts.h"
#include "compute/svo/csgTree.h"

#include <cstdint>

namespace compute::svo {
    struct CsgProgramBuild {
        CsgProgram program{};

        bool isEmpty = false;

        bool isBaseOnly = false;

        bool overflowed = false;

        uint32_t leafCount() const { return program.header.leafCount; }
    };

    CsgProgramBuild compileCsgProgram(const CsgTree& tree, const WorldBounds& chunkQuery,
                                      uint64_t onlyLayerUuid = 0);

    WorldBounds csgChunkQueryBounds(const SvoWorldConfig& config,
                                    int32_t cx, int32_t cy, int32_t cz);

    WorldBounds csgCoarseQueryBounds(const SvoWorldConfig& config,
                                     int32_t gx, int32_t gy, int32_t gz, uint32_t lod);

}
