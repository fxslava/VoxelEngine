#include "compute/streaming/packetSpace.h"

#include "compute/cuda/voxelCodec.h"
#include "compute/svo/svoManager.h"

#include <algorithm>
#include <cmath>

namespace compute::streaming {

    // ── The drift alarms ──────────────────────────────────────────────────────
    //
    // packetSpace.h deliberately holds no engine types, so it restates the page
    // dimension rather than including the SVO for it. This is the only file that
    // sees both, and it is where the two are pinned together. If the page ever
    // stops being 32^3, this stops compiling -- which is the point, because the
    // alternative is a packet grid that silently addresses the wrong voxels.
    static_assert(kChunkVoxelDim == svo::SVO_PAGE_DIM,
                  "packet space and the SVO disagree about the macro-chunk size");
    static_assert(kPacketRawBytes == static_cast<uint64_t>(svo::SVO_PAGE_BYTES) * kChunksPerPacket,
                  "a packet must be exactly kChunksPerPacket pages of LOD0 density");

    // And the same pinning for the codec, which restates the packet size for the
    // same reason: voxelCodec.h is compiled by nvcc and cannot include this
    // header. The occupancy word in a container header is one bit per packet
    // slot, so if the two ever disagree a container can describe fewer chunks
    // than a packet holds -- and the surplus would decode into whatever page
    // happened to be at the end of the list.
    static_assert(kChunksPerPacket == compute::kVoxelMaxChunksPerContainer,
                  "the container's occupancy word and the packet size disagree");

    namespace {

        constexpr int32_t kEdge = static_cast<int32_t>(kChunksPerPacketEdge);

        /// Floor of a float, as an int32. std::floor then a cast, rather than a
        /// cast alone: the cast truncates toward zero, so a camera one
        /// centimetre outside the world's minimum corner would land in voxel 0
        /// instead of voxel -1 and read as being inside.
        int32_t floorToInt(float v) {
            return static_cast<int32_t>(std::floor(static_cast<double>(v)));
        }

        float clampf(float v, float lo, float hi) {
            return v < lo ? lo : (v > hi ? hi : v);
        }

    } // namespace

    // ── Construction ──────────────────────────────────────────────────────────

    bool PacketSpace::initialize(uint32_t chunkGridX, uint32_t chunkGridY, uint32_t chunkGridZ,
                                 const WorldBounds& bounds) {
        *this = PacketSpace{};

        if (chunkGridX == 0 || chunkGridY == 0 || chunkGridZ == 0) return false;

        const float spanX = bounds.max.x - bounds.min.x;
        const float spanY = bounds.max.y - bounds.min.y;
        const float spanZ = bounds.max.z - bounds.min.z;
        if (!(spanX > 0.0f) || !(spanY > 0.0f) || !(spanZ > 0.0f)) return false;

        // The packet count is a uint32 index space; a grid that overflows it is
        // refused here rather than wrapping into a valid-looking index later.
        const uint64_t chunks = static_cast<uint64_t>(chunkGridX) * chunkGridY * chunkGridZ;
        if (chunks > 0xFFFFFFFEull) return false;

        m_chunkGrid[0] = chunkGridX;
        m_chunkGrid[1] = chunkGridY;
        m_chunkGrid[2] = chunkGridZ;

        m_packetGrid[0] = ceilDiv(chunkGridX, kChunksPerPacketEdge);
        m_packetGrid[1] = ceilDiv(chunkGridY, kChunksPerPacketEdge);
        m_packetGrid[2] = ceilDiv(chunkGridZ, kChunksPerPacketEdge);

        m_chunkCount  = static_cast<uint32_t>(chunks);
        m_packetCount = m_packetGrid[0] * m_packetGrid[1] * m_packetGrid[2];

        m_bounds = bounds;

        m_voxelSize.x = spanX / static_cast<float>(chunkGridX * kChunkVoxelDim);
        m_voxelSize.y = spanY / static_cast<float>(chunkGridY * kChunkVoxelDim);
        m_voxelSize.z = spanZ / static_cast<float>(chunkGridZ * kChunkVoxelDim);

        m_packetSize.x = m_voxelSize.x * static_cast<float>(kPacketVoxelDim);
        m_packetSize.y = m_voxelSize.y * static_cast<float>(kPacketVoxelDim);
        m_packetSize.z = m_voxelSize.z * static_cast<float>(kPacketVoxelDim);

        m_valid = true;
        return true;
    }

    // ── World -> grid ─────────────────────────────────────────────────────────

    Int3 PacketSpace::worldToVoxel(const Float3& world) const {
        if (!m_valid) return Int3{};
        return Int3{
            floorToInt((world.x - m_bounds.min.x) / m_voxelSize.x),
            floorToInt((world.y - m_bounds.min.y) / m_voxelSize.y),
            floorToInt((world.z - m_bounds.min.z) / m_voxelSize.z),
        };
    }

    Int3 PacketSpace::voxelToChunk(const Int3& voxel) {
        const int32_t dim = static_cast<int32_t>(kChunkVoxelDim);
        return Int3{ floorDiv(voxel.x, dim), floorDiv(voxel.y, dim), floorDiv(voxel.z, dim) };
    }

    PacketCoord PacketSpace::chunkToPacket(const Int3& chunk) {
        return PacketCoord{ floorDiv(chunk.x, kEdge), floorDiv(chunk.y, kEdge), floorDiv(chunk.z, kEdge) };
    }

    Int3 PacketSpace::worldToChunk(const Float3& world) const {
        return voxelToChunk(worldToVoxel(world));
    }

    PacketCoord PacketSpace::worldToPacket(const Float3& world) const {
        return chunkToPacket(worldToChunk(world));
    }

    // ── Grid -> world ─────────────────────────────────────────────────────────

    Float3 PacketSpace::chunkOriginWorld(const Int3& chunk) const {
        if (!m_valid) return Float3{};
        const float dim = static_cast<float>(kChunkVoxelDim);
        return Float3{
            m_bounds.min.x + static_cast<float>(chunk.x) * dim * m_voxelSize.x,
            m_bounds.min.y + static_cast<float>(chunk.y) * dim * m_voxelSize.y,
            m_bounds.min.z + static_cast<float>(chunk.z) * dim * m_voxelSize.z,
        };
    }

    Float3 PacketSpace::packetOriginWorld(const PacketCoord& packet) const {
        return chunkOriginWorld(packetChunkOrigin(packet));
    }

    Float3 PacketSpace::packetCenterWorld(const PacketCoord& packet) const {
        const Float3 origin = packetOriginWorld(packet);
        return Float3{
            origin.x + m_packetSize.x * 0.5f,
            origin.y + m_packetSize.y * 0.5f,
            origin.z + m_packetSize.z * 0.5f,
        };
    }

    void PacketSpace::packetBoundsWorld(const PacketCoord& packet, Float3& outMin, Float3& outMax) const {
        const Float3 origin = packetOriginWorld(packet);
        outMin = origin;
        outMax = Float3{ origin.x + m_packetSize.x, origin.y + m_packetSize.y, origin.z + m_packetSize.z };

        if (!m_valid) return;

        // Clamp to the world. An edge packet describes only the part of itself
        // that has chunks behind it, so a radius test does not reach for space
        // the grid does not cover.
        outMin.x = clampf(outMin.x, m_bounds.min.x, m_bounds.max.x);
        outMin.y = clampf(outMin.y, m_bounds.min.y, m_bounds.max.y);
        outMin.z = clampf(outMin.z, m_bounds.min.z, m_bounds.max.z);
        outMax.x = clampf(outMax.x, m_bounds.min.x, m_bounds.max.x);
        outMax.y = clampf(outMax.y, m_bounds.min.y, m_bounds.max.y);
        outMax.z = clampf(outMax.z, m_bounds.min.z, m_bounds.max.z);
    }

    float PacketSpace::distanceToPacket(const PacketCoord& packet, const Float3& world) const {
        Float3 lo{}, hi{};
        packetBoundsWorld(packet, lo, hi);

        const float dx = std::max(std::max(lo.x - world.x, 0.0f), world.x - hi.x);
        const float dy = std::max(std::max(lo.y - world.y, 0.0f), world.y - hi.y);
        const float dz = std::max(std::max(lo.z - world.z, 0.0f), world.z - hi.z);

        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    float PacketSpace::distanceToPacketCenter(const PacketCoord& packet, const Float3& world) const {
        const Float3 c = packetCenterWorld(packet);
        const float dx = c.x - world.x, dy = c.y - world.y, dz = c.z - world.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    // ── Membership ────────────────────────────────────────────────────────────

    bool PacketSpace::containsChunk(const Int3& chunk) const {
        return m_valid
            && chunk.x >= 0 && chunk.y >= 0 && chunk.z >= 0
            && static_cast<uint32_t>(chunk.x) < m_chunkGrid[0]
            && static_cast<uint32_t>(chunk.y) < m_chunkGrid[1]
            && static_cast<uint32_t>(chunk.z) < m_chunkGrid[2];
    }

    bool PacketSpace::containsPacket(const PacketCoord& packet) const {
        return m_valid
            && packet.px >= 0 && packet.py >= 0 && packet.pz >= 0
            && static_cast<uint32_t>(packet.px) < m_packetGrid[0]
            && static_cast<uint32_t>(packet.py) < m_packetGrid[1]
            && static_cast<uint32_t>(packet.pz) < m_packetGrid[2];
    }

    // ── Linear indices ────────────────────────────────────────────────────────

    uint32_t PacketSpace::macroIndex(const Int3& chunk) const {
        if (!containsChunk(chunk)) return kInvalidPacketIndex;
        return static_cast<uint32_t>(
            static_cast<size_t>(chunk.y) * m_chunkGrid[0] * m_chunkGrid[2]
          + static_cast<size_t>(chunk.z) * m_chunkGrid[0]
          + static_cast<size_t>(chunk.x));
    }

    Int3 PacketSpace::chunkFromMacroIndex(uint32_t macroIdx) const {
        if (!m_valid || macroIdx >= m_chunkCount) return Int3{};
        const uint32_t layer = m_chunkGrid[0] * m_chunkGrid[2];
        const uint32_t y = macroIdx / layer;
        const uint32_t rem = macroIdx - y * layer;
        return Int3{ static_cast<int32_t>(rem % m_chunkGrid[0]),
                     static_cast<int32_t>(y),
                     static_cast<int32_t>(rem / m_chunkGrid[0]) };
    }

    uint32_t PacketSpace::packetIndex(const PacketCoord& packet) const {
        if (!containsPacket(packet)) return kInvalidPacketIndex;
        return static_cast<uint32_t>(
            static_cast<size_t>(packet.py) * m_packetGrid[0] * m_packetGrid[2]
          + static_cast<size_t>(packet.pz) * m_packetGrid[0]
          + static_cast<size_t>(packet.px));
    }

    PacketCoord PacketSpace::packetFromIndex(uint32_t index) const {
        if (!m_valid || index >= m_packetCount) return PacketCoord{};
        const uint32_t layer = m_packetGrid[0] * m_packetGrid[2];
        const uint32_t y = index / layer;
        const uint32_t rem = index - y * layer;
        return PacketCoord{ static_cast<int32_t>(rem % m_packetGrid[0]),
                            static_cast<int32_t>(y),
                            static_cast<int32_t>(rem / m_packetGrid[0]) };
    }

    // ── Packet contents ───────────────────────────────────────────────────────

    Int3 PacketSpace::packetChunkOrigin(const PacketCoord& packet) {
        return Int3{ packet.px * kEdge, packet.py * kEdge, packet.pz * kEdge };
    }

    uint32_t PacketSpace::chunkSlotInPacket(const PacketCoord& packet, const Int3& chunk) {
        const Int3 origin = packetChunkOrigin(packet);
        const int32_t lx = chunk.x - origin.x;
        const int32_t ly = chunk.y - origin.y;
        const int32_t lz = chunk.z - origin.z;

        if (lx < 0 || ly < 0 || lz < 0 || lx >= kEdge || ly >= kEdge || lz >= kEdge)
            return kInvalidPacketIndex;

        // y outer, z middle, x inner -- the same nesting as macroIndex(), so
        // ascending slot order is ascending macro order within the packet.
        return static_cast<uint32_t>(ly * kEdge * kEdge + lz * kEdge + lx);
    }

    Int3 PacketSpace::chunkFromSlot(const PacketCoord& packet, uint32_t slot) {
        const Int3 origin = packetChunkOrigin(packet);
        const uint32_t e = kChunksPerPacketEdge;
        const uint32_t ly = slot / (e * e);
        const uint32_t rem = slot - ly * e * e;
        return Int3{ origin.x + static_cast<int32_t>(rem % e),
                     origin.y + static_cast<int32_t>(ly),
                     origin.z + static_cast<int32_t>(rem / e) };
    }

    uint32_t PacketSpace::chunksInPacket(const PacketCoord& packet) const {
        if (!containsPacket(packet)) return 0;

        const Int3 origin = packetChunkOrigin(packet);
        auto span = [&](int32_t start, uint32_t gridDim) -> uint32_t {
            const int32_t end = std::min(start + kEdge, static_cast<int32_t>(gridDim));
            return end > start ? static_cast<uint32_t>(end - start) : 0u;
        };

        return span(origin.x, m_chunkGrid[0])
             * span(origin.y, m_chunkGrid[1])
             * span(origin.z, m_chunkGrid[2]);
    }

    uint64_t PacketSpace::validSlotMask(const PacketCoord& packet) const {
        if (!containsPacket(packet)) return 0;

        uint64_t mask = 0;
        for (uint32_t slot = 0; slot < kChunksPerPacket; ++slot) {
            if (containsChunk(chunkFromSlot(packet, slot)))
                mask |= (1ull << slot);
        }
        return mask;
    }

    void PacketSpace::collectPacketsInRadius(const Float3& world, float radius,
                                             std::vector<uint32_t>& out) const {
        if (!m_valid || !(radius >= 0.0f)) return;

        // Walk only the packets the radius' AABB can touch. The +1 on each side
        // covers the case where the camera sits just inside a packet and the
        // radius reaches the next one's near face by less than a packet.
        const PacketCoord lo = worldToPacket(Float3{ world.x - radius, world.y - radius, world.z - radius });
        const PacketCoord hi = worldToPacket(Float3{ world.x + radius, world.y + radius, world.z + radius });

        const int32_t x0 = std::max(lo.px, 0), x1 = std::min(hi.px, static_cast<int32_t>(m_packetGrid[0]) - 1);
        const int32_t y0 = std::max(lo.py, 0), y1 = std::min(hi.py, static_cast<int32_t>(m_packetGrid[1]) - 1);
        const int32_t z0 = std::max(lo.pz, 0), z1 = std::min(hi.pz, static_cast<int32_t>(m_packetGrid[2]) - 1);

        for (int32_t py = y0; py <= y1; ++py) {
            for (int32_t pz = z0; pz <= z1; ++pz) {
                for (int32_t px = x0; px <= x1; ++px) {
                    const PacketCoord p{ px, py, pz };
                    if (distanceToPacket(p, world) <= radius)
                        out.push_back(packetIndex(p));
                }
            }
        }
    }

} // namespace compute::streaming
