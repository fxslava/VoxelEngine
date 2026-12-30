#pragma once

#include "scene/sceneComponents.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {
    inline constexpr uint32_t CSG_OP_PUSH_EMPTY    = 0u;

    inline constexpr uint32_t CSG_OP_PUSH_BASE_RETIRED = 1u;

    inline constexpr uint32_t CSG_OP_PUSH_SPHERE   = 2u;
    inline constexpr uint32_t CSG_OP_PUSH_ROCK     = 3u;
    inline constexpr uint32_t CSG_OP_PUSH_BOX      = 4u;
    inline constexpr uint32_t CSG_OP_PUSH_CYLINDER = 5u;
    inline constexpr uint32_t CSG_OP_PUSH_CAPSULE  = 6u;

    // Current composited page, in metres at the active cascade's density band.
    inline constexpr uint32_t CSG_OP_PUSH_DENSITY  = 9u;

    inline constexpr uint32_t CSG_OP_PUSH_LAYER    = 7u;

    inline constexpr uint32_t CSG_OP_PUSH_CANVAS   = 8u;

    inline constexpr uint32_t CSG_OP_PUSH_CONE    = 10u;
    inline constexpr uint32_t CSG_OP_PUSH_SPLINE = 12u;
    inline constexpr uint32_t CSG_OP_PUSH_MESH   = 13u;
    inline constexpr uint32_t CSG_OP_PUSH_TORUS   = 11u;

    inline constexpr uint32_t CSG_OP_BINARY_BASE     = 16u;
    inline constexpr uint32_t CSG_OP_UNION           = CSG_OP_BINARY_BASE + 0u;
    inline constexpr uint32_t CSG_OP_SUBTRACT        = CSG_OP_BINARY_BASE + 1u;
    inline constexpr uint32_t CSG_OP_INTERSECT       = CSG_OP_BINARY_BASE + 2u;
    inline constexpr uint32_t CSG_OP_SMOOTH_UNION    = CSG_OP_BINARY_BASE + 3u;
    inline constexpr uint32_t CSG_OP_SMOOTH_SUBTRACT = CSG_OP_BINARY_BASE + 4u;

    static_assert(CSG_OP_UNION == CSG_OP_BINARY_BASE
                      + static_cast<uint32_t>(core::VoxelBlendMode::Union),
                  "the ISA's binary numbering has drifted from core::VoxelBlendMode");
    static_assert(CSG_OP_SMOOTH_SUBTRACT == CSG_OP_BINARY_BASE
                      + static_cast<uint32_t>(core::VoxelBlendMode::SmoothSubtract),
                  "the ISA's binary numbering has drifted from core::VoxelBlendMode");

    inline constexpr uint32_t csgBinaryOpcode(core::VoxelBlendMode mode) {
        return CSG_OP_BINARY_BASE + static_cast<uint32_t>(mode);
    }

    inline constexpr uint32_t csgEncodeOp(uint32_t op, uint32_t index) {
        return (op & 0xFFu) | ((index & 0xFFFFu) << 8);
    }

    inline constexpr uint32_t kCsgMaxOps = 128u;

    inline constexpr uint32_t kCsgMaxLeaves = 32u;

    inline constexpr uint32_t kCsgMaxStack = 8u;

    inline constexpr float kCsgFarAway = 1e9f;

    enum class CsgProgramForm : uint8_t {
        Accumulator = 0,

        General = 1
    };

    struct alignas(16) CsgProgramHeader {
        uint16_t opCount   = 0;
        uint16_t leafCount = 0;

        uint8_t maxStackDepth = 0;

        uint8_t form = 0;

        uint16_t flags = 0;

        uint32_t programBytes = 0;

        uint32_t hash = 0;
    };
    static_assert(sizeof(CsgProgramHeader) == 16,
                  "CsgProgramHeader must stay 16 bytes and match csg_eval.cu");

    inline constexpr uint16_t kCsgFlagReadsCanvas = 0x1u;
    inline constexpr uint16_t kCsgFlagReadsDensity = 0x2u;

    struct alignas(16) CsgLeaf {
        float worldToLocal[12];

        float boxMin[3];
        float boxMax[3];

        float centre[3];

        float extents[3];

        float radius;
        float halfHeight;
        float cornerRadius;

        float lipschitz;

        float    ridgeAmplitude;
        float    noiseFrequency;
        float    warpStrength;
        uint32_t octaves;
        uint32_t seed;

        uint32_t shapeOp;

        float secondaryRadius;
        uint32_t _pad;
    };
    static_assert(offsetof(CsgLeaf, secondaryRadius) == 136);
    static_assert(sizeof(CsgLeaf) == 144,
                  "CsgLeaf layout mismatch - must match csg_eval.cu byte for byte");

    struct alignas(16) CsgProgram {
        CsgProgramHeader header;

        uint32_t ops[kCsgMaxOps];

        float kTable[kCsgMaxOps];

        CsgLeaf leaves[kCsgMaxLeaves];
    };

    static_assert(offsetof(CsgProgram, ops) == 16, "CsgProgram::ops moved");
    static_assert(offsetof(CsgProgram, kTable) == 16 + kCsgMaxOps * 4, "CsgProgram::kTable moved");
    static_assert(offsetof(CsgProgram, leaves) == 16 + kCsgMaxOps * 8, "CsgProgram::leaves moved");
    static_assert(sizeof(CsgProgram) == 16 + kCsgMaxOps * 8 + kCsgMaxLeaves * 144,
                  "CsgProgram layout mismatch - must match csg_eval.cu");

    inline constexpr uint32_t csgProgramBytes(uint32_t leafCount) {
        return static_cast<uint32_t>(offsetof(CsgProgram, leaves))
             + leafCount * static_cast<uint32_t>(sizeof(CsgLeaf));
    }

    struct alignas(16) CsgChunkParams {
        uint16_t cx, cy, cz, _pad;
        uint32_t pageIndex;
        uint32_t _pad2;
    };
    static_assert(sizeof(CsgChunkParams) == 16,
                  "CsgChunkParams must match ChunkParams in the kernels");

}
