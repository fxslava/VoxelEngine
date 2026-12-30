#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#ifdef VOXEL_DX12_ONLY
struct ID3D12CommandQueue;
#endif

namespace editor {
    using CollisionSamples = std::array<uint8_t, 33 * 33 * 33>;
    using TrianglePositions = std::vector<std::array<float, 3>>;
    // One instance per collision worker. All device state stays on that worker.
    struct CollisionEmitter {
        virtual ~CollisionEmitter() = default;
        virtual bool emit(const CollisionSamples& density, TrianglePositions& vertices) = 0;
    };
#ifdef VOXEL_DX12_ONLY
    std::unique_ptr<CollisionEmitter> makeCollisionEmitter(void* device, ID3D12CommandQueue* submissions);
#else
    std::unique_ptr<CollisionEmitter> makeCollisionEmitter(void* device);
#endif
}
