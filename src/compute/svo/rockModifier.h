#pragma once

#include "compute/svo/svoWorldConfig.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <DirectXMath.h>
#include <cstdint>
#include <vector>

namespace compute::svo {
    struct WorldBounds {
        DirectX::XMFLOAT3 min{  1.0f, 1.0f, 1.0f };
        DirectX::XMFLOAT3 max{ -1.0f,-1.0f,-1.0f };

        bool isEmpty() const {
            return max.x < min.x || max.y < min.y || max.z < min.z;
        }
    };

    struct ChunkRef {
        int32_t  cx = 0, cy = 0, cz = 0;
        uint32_t macroIdx = 0;
    };

    WorldBounds rockWorldBounds(const core::VoxelRockComponent& rock,
                                const core::transform& xf);

    WorldBounds ellipsoidWorldBounds(float radius,
                                     const DirectX::XMFLOAT3& centreOffset,
                                     const core::transform& xf);

    uint32_t collectOverlappedChunks(const SvoWorldConfig& config,
                                     const WorldBounds& bounds,
                                     std::vector<ChunkRef>& outChunks);

    uint32_t collectRockChunks(const SvoWorldConfig& config,
                               const core::VoxelRockComponent& rock,
                               const core::transform& xf,
                               std::vector<ChunkRef>& outChunks);

}
