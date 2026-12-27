#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace editor {
    using CollisionSamples = std::array<uint8_t, 33 * 33 * 33>;
    using TrianglePositions = std::vector<std::array<float, 3>>;
    // One instance per collision worker. All device state stays on that worker.
    struct CollisionEmitter {
        virtual ~CollisionEmitter() = default;
        virtual bool emit(const CollisionSamples& density, TrianglePositions& vertices) = 0;
    };
    std::unique_ptr<CollisionEmitter> makeCollisionEmitter(void* device);
}
