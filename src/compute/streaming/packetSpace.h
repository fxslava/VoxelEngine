#pragma once

#include <cstdint>
#include <vector>

namespace compute::streaming {
    static constexpr uint32_t kChunkVoxelDim = 32;

    static constexpr uint32_t kChunksPerPacketEdge = 4;

    static constexpr uint32_t kChunksPerPacket =
        kChunksPerPacketEdge * kChunksPerPacketEdge * kChunksPerPacketEdge;

    static_assert(kChunksPerPacket == 64, "the occupancy mask is a uint64_t");

    static constexpr uint32_t kPacketVoxelDim = kChunkVoxelDim * kChunksPerPacketEdge;

    static constexpr uint64_t kPacketRawBytes =
        static_cast<uint64_t>(kPacketVoxelDim) * kPacketVoxelDim * kPacketVoxelDim;

    static constexpr uint32_t kInvalidPacketIndex = 0xFFFFFFFFu;

    struct Int3 {
        int32_t x = 0, y = 0, z = 0;

        friend bool operator==(const Int3& a, const Int3& b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        friend bool operator!=(const Int3& a, const Int3& b) { return !(a == b); }
    };

    struct PacketCoord {
        int32_t px = 0, py = 0, pz = 0;

        friend bool operator==(const PacketCoord& a, const PacketCoord& b) {
            return a.px == b.px && a.py == b.py && a.pz == b.pz;
        }
        friend bool operator!=(const PacketCoord& a, const PacketCoord& b) { return !(a == b); }
    };

    struct Float3 {
        float x = 0.0f, y = 0.0f, z = 0.0f;
    };

    struct WorldBounds {
        Float3 min;
        Float3 max;
    };

    class PacketSpace {
    public:
        PacketSpace() = default;

        bool initialize(uint32_t chunkGridX, uint32_t chunkGridY, uint32_t chunkGridZ,
                        const WorldBounds& bounds);

        bool isValid() const { return m_valid; }

        uint32_t chunkGridX() const { return m_chunkGrid[0]; }
        uint32_t chunkGridY() const { return m_chunkGrid[1]; }
        uint32_t chunkGridZ() const { return m_chunkGrid[2]; }

        uint32_t packetGridX() const { return m_packetGrid[0]; }
        uint32_t packetGridY() const { return m_packetGrid[1]; }
        uint32_t packetGridZ() const { return m_packetGrid[2]; }

        uint32_t packetCount() const { return m_packetCount; }

        uint32_t chunkCount() const { return m_chunkCount; }

        const WorldBounds& bounds() const { return m_bounds; }

        Float3 voxelSize() const { return m_voxelSize; }

        Float3 packetSize() const { return m_packetSize; }

        Int3 worldToVoxel(const Float3& world) const;

        static Int3 voxelToChunk(const Int3& voxel);

        static PacketCoord chunkToPacket(const Int3& chunk);

        Int3        worldToChunk(const Float3& world) const;
        PacketCoord worldToPacket(const Float3& world) const;

        Float3 chunkOriginWorld(const Int3& chunk) const;

        Float3 packetOriginWorld(const PacketCoord& packet) const;

        Float3 packetCenterWorld(const PacketCoord& packet) const;

        void packetBoundsWorld(const PacketCoord& packet, Float3& outMin, Float3& outMax) const;

        float distanceToPacket(const PacketCoord& packet, const Float3& world) const;

        float distanceToPacketCenter(const PacketCoord& packet, const Float3& world) const;

        bool containsChunk(const Int3& chunk) const;
        bool containsPacket(const PacketCoord& packet) const;

        uint32_t macroIndex(const Int3& chunk) const;

        Int3 chunkFromMacroIndex(uint32_t macroIdx) const;

        uint32_t packetIndex(const PacketCoord& packet) const;

        PacketCoord packetFromIndex(uint32_t index) const;

        static Int3 packetChunkOrigin(const PacketCoord& packet);

        static uint32_t chunkSlotInPacket(const PacketCoord& packet, const Int3& chunk);

        static Int3 chunkFromSlot(const PacketCoord& packet, uint32_t slot);

        uint32_t chunksInPacket(const PacketCoord& packet) const;

        uint64_t validSlotMask(const PacketCoord& packet) const;

        void collectPacketsInRadius(const Float3& world, float radius,
                                    std::vector<uint32_t>& out) const;

    private:
        bool     m_valid = false;
        uint32_t m_chunkGrid[3]  = {0, 0, 0};
        uint32_t m_packetGrid[3] = {0, 0, 0};
        uint32_t m_packetCount   = 0;
        uint32_t m_chunkCount    = 0;

        WorldBounds m_bounds{};
        Float3      m_voxelSize{};
        Float3      m_packetSize{};
    };

    constexpr int32_t floorDiv(int32_t value, int32_t divisor) {
        const int32_t q = value / divisor;
        const int32_t r = value % divisor;
        return (r != 0 && ((r < 0) != (divisor < 0))) ? q - 1 : q;
    }

    constexpr int32_t floorMod(int32_t value, int32_t divisor) {
        const int32_t r = value % divisor;
        return (r != 0 && ((r < 0) != (divisor < 0))) ? r + divisor : r;
    }

    constexpr uint32_t ceilDiv(uint32_t value, uint32_t divisor) {
        return divisor ? (value + divisor - 1) / divisor : 0;
    }

}
