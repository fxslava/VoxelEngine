#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace compute::memory {
    struct MeshBlockAlloc {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;
        uint32_t sizeClass   = 0;
        uint32_t capacity    = 0;

        bool valid() const { return capacity > 0; }
    };

    class MeshBlockAllocator {
    public:
        static constexpr uint32_t kInvalidOffset = 0xFFFFFFFFu;
        static constexpr uint32_t kNoClass       = 0xFFFFFFFFu;

        static constexpr uint32_t kClassCount = 45;
        static const std::array<uint32_t, kClassCount>& sizeClasses();

        static uint32_t classIndexFor(uint32_t vertexCount);

        static uint32_t classCapacity(uint32_t classIndex);

        struct Stats {
            uint64_t poolVertices     = 0;
            uint64_t liveVertices     = 0;
            uint64_t reservedVertices = 0;
            uint64_t freeListVertices = 0;
            uint64_t tailVertices     = 0;
            uint32_t liveBlocks       = 0;
            uint32_t freeBlocks       = 0;
            uint32_t failedRequests   = 0;

            double overhead() const {
                return liveVertices ? static_cast<double>(reservedVertices) / static_cast<double>(liveVertices) : 1.0;
            }

            double fragmentation() const {
                return poolVertices ? static_cast<double>(freeListVertices) / static_cast<double>(poolVertices) : 0.0;
            }
        };

        void initialize(uint32_t poolVertices);

        void reset();

        MeshBlockAlloc allocate(uint32_t vertexCount);

        void free(const MeshBlockAlloc& block);

        const Stats& stats() const { return m_stats; }

        uint64_t availableVertices() const { return m_stats.tailVertices + m_stats.freeListVertices; }

    private:
        uint32_t m_poolVertices = 0;
        uint32_t m_tail         = 0;

        std::array<std::vector<uint32_t>, kClassCount> m_freeLists;

        Stats m_stats;
    };

}
