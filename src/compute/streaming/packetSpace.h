/**
 * @file packetSpace.h
 * @brief The macro-grid the streaming pipeline addresses the world in.
 *
 * WHY PACKETS EXIST AT ALL
 *
 * The codec is a batch codec. VoxelEncoder classifies, seeds, runs the CA and
 * packs over a *contiguous run of chunks* -- one thread block per chunk, one
 * scan across the batch, one bitstream container with a header and a TOC
 * (voxelCodec.h). Encoding one chunk at a time is legal and is roughly the
 * worst thing you can do with it: a 16-byte header plus a 20-byte TOC entry per
 * chunk, one launch of one block per chunk, and a device-to-host copy per chunk.
 *
 * So the unit of storage is not the chunk. It is a fixed cube of chunks --
 * a PACKET -- which is what gets encoded, written, read, uploaded and evicted
 * as one thing. Everything in compute::streaming counts in packets; chunks
 * appear only when a packet is unpacked into the page pool.
 *
 * THE SIZE, AND WHY 4x4x4
 *
 * 64 chunks is 2 MiB of LOD0 density, which is the batch the encoder is
 * comfortable in (its per-chunk scratch is sized by MAX_SEEDS_PER_CHUNK and
 * PAYLOAD_CAPACITY, so batch cost is linear and the fixed overheads amortise by
 * 64x). It is also exactly a uint64_t of chunk occupancy, which is what lets a
 * packet say which of its chunks have geometry in one word rather than a
 * side vector -- see VoxelPacket::occupancy.
 *
 * And it divides the shipping grid. The editor's default world is 128x20x128
 * macro-chunks; 4 divides 128 and 20 both, so the packet grid is 32x5x32 with
 * no partial packets. Partial packets are still handled -- chunkCount() clamps
 * against the world grid -- because an authored grid is free to be any size,
 * and a packet that silently addressed chunks past the edge would read the
 * page table out of bounds.
 *
 * WHAT IS IN HERE AND WHAT IS NOT
 *
 * Pure integer and float arithmetic, no CUDA, no D3D12, no engine types. That
 * is deliberate: the transforms below are the one part of the streaming system
 * that is provable rather than observable, and a test of them must not need a
 * device. The static_asserts tying kChunkVoxelDim to SVO_PAGE_DIM live in the
 * .cpp, which is the only file here that includes the SVO at all.
 */

#pragma once

#include <cstdint>
#include <vector>

namespace compute::streaming {

    // ── Fixed geometry ────────────────────────────────────────────────────────

    /// Voxels along one edge of a macro-chunk at LOD0. Mirrors
    /// svo::SVO_PAGE_DIM; packetSpace.cpp static_asserts that they agree.
    static constexpr uint32_t kChunkVoxelDim = 32;

    /// Macro-chunks along one edge of a packet. See the header note.
    static constexpr uint32_t kChunksPerPacketEdge = 4;

    /// Macro-chunks in a full packet. Exactly the width of the occupancy mask,
    /// and that is not a coincidence -- see VoxelPacket::occupancy.
    static constexpr uint32_t kChunksPerPacket =
        kChunksPerPacketEdge * kChunksPerPacketEdge * kChunksPerPacketEdge;

    static_assert(kChunksPerPacket == 64, "the occupancy mask is a uint64_t");

    /// LOD0 voxels along one edge of a packet.
    static constexpr uint32_t kPacketVoxelDim = kChunkVoxelDim * kChunksPerPacketEdge;

    /// Raw LOD0 density bytes a full packet stands for, uncompressed. What the
    /// compression ratio in the metrics readout is measured against.
    static constexpr uint64_t kPacketRawBytes =
        static_cast<uint64_t>(kPacketVoxelDim) * kPacketVoxelDim * kPacketVoxelDim;

    static constexpr uint32_t kInvalidPacketIndex = 0xFFFFFFFFu;

    // ── Small value types ─────────────────────────────────────────────────────

    /// A macro-chunk coordinate, or a voxel coordinate. Signed because the
    /// intermediate results of the transforms below legitimately go negative --
    /// a camera outside the world maps to a negative chunk, and clamping that
    /// to zero before the range check would make out-of-world look like the
    /// world's corner.
    struct Int3 {
        int32_t x = 0, y = 0, z = 0;

        friend bool operator==(const Int3& a, const Int3& b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        friend bool operator!=(const Int3& a, const Int3& b) { return !(a == b); }
    };

    /// A packet's position in the packet grid.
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

    /// The world's axis-aligned extent in metres. The same two corners
    /// svo::SvoWorldConfig carries, restated so this header needs no CUDA.
    struct WorldBounds {
        Float3 min;
        Float3 max;
    };

    // ── The space ─────────────────────────────────────────────────────────────

    /**
     * @brief The world's chunk grid, its packet grid, and every transform
     *        between world metres and either of them.
     *
     * Construct once per world configuration and copy freely -- it is a dozen
     * scalars with no ownership. Every method is const and total: a coordinate
     * outside the world produces an out-of-range answer that contains() and
     * containsPacket() reject, rather than an assertion or a clamp.
     */
    class PacketSpace {
    public:
        PacketSpace() = default;

        /**
         * @brief Builds the space from the world's macro-chunk grid and extent.
         * @return false if any grid dimension is zero or the extent is degenerate
         *         on any axis, in which case the object stays !isValid() and
         *         every query returns an out-of-range answer.
         */
        bool initialize(uint32_t chunkGridX, uint32_t chunkGridY, uint32_t chunkGridZ,
                        const WorldBounds& bounds);

        bool isValid() const { return m_valid; }

        // ── Grid shape ────────────────────────────────────────────────────────

        uint32_t chunkGridX() const { return m_chunkGrid[0]; }
        uint32_t chunkGridY() const { return m_chunkGrid[1]; }
        uint32_t chunkGridZ() const { return m_chunkGrid[2]; }

        uint32_t packetGridX() const { return m_packetGrid[0]; }
        uint32_t packetGridY() const { return m_packetGrid[1]; }
        uint32_t packetGridZ() const { return m_packetGrid[2]; }

        /// Packets in the world. The addressable range of packetIndex().
        uint32_t packetCount() const { return m_packetCount; }

        /// Macro-chunks in the world.
        uint32_t chunkCount() const { return m_chunkCount; }

        const WorldBounds& bounds() const { return m_bounds; }

        /// Metres per LOD0 voxel, per axis. The world is not required to be
        /// cubic and the shipping one is not -- 20 chunks tall against 128
        /// wide -- so a single scalar voxel size would be wrong on two axes.
        Float3 voxelSize() const { return m_voxelSize; }

        /// Metres per packet edge, per axis.
        Float3 packetSize() const { return m_packetSize; }

        // ── World -> grid ─────────────────────────────────────────────────────

        /// Floor of the world position in LOD0 voxels. Out-of-world goes
        /// negative or past the grid rather than clamping.
        Int3 worldToVoxel(const Float3& world) const;

        /// Floor-divides a voxel coordinate into its macro-chunk. Correct for
        /// negatives: -1 is chunk -1, not chunk 0.
        static Int3 voxelToChunk(const Int3& voxel);

        /// Floor-divides a macro-chunk coordinate into its packet.
        static PacketCoord chunkToPacket(const Int3& chunk);

        Int3        worldToChunk(const Float3& world) const;
        PacketCoord worldToPacket(const Float3& world) const;

        // ── Grid -> world ─────────────────────────────────────────────────────

        /// World position of a chunk's minimum corner.
        Float3 chunkOriginWorld(const Int3& chunk) const;

        /// World position of a packet's minimum corner.
        Float3 packetOriginWorld(const PacketCoord& packet) const;

        /// World position of a packet's centre. What the streaming radii are
        /// measured to -- using the corner instead biases the whole desired set
        /// half a packet toward the origin, which is invisible until the world
        /// is asymmetric about it.
        Float3 packetCenterWorld(const PacketCoord& packet) const;

        /// The packet's world-space extent, CLAMPED TO THE WORLD. An edge
        /// packet that hangs past the grid describes only the part that exists,
        /// so a distance test against it does not pull in empty space.
        void packetBoundsWorld(const PacketCoord& packet, Float3& outMin, Float3& outMax) const;

        /// Shortest distance from @p world to the packet's clamped box, in
        /// metres. Zero inside it. Preferred over the centre distance for the
        /// eviction test, where a large packet's near face is what matters.
        float distanceToPacket(const PacketCoord& packet, const Float3& world) const;

        /// Distance from @p world to the packet's centre, in metres.
        float distanceToPacketCenter(const PacketCoord& packet, const Float3& world) const;

        // ── Membership ────────────────────────────────────────────────────────

        bool containsChunk(const Int3& chunk) const;
        bool containsPacket(const PacketCoord& packet) const;

        // ── Linear indices ────────────────────────────────────────────────────

        /**
         * @brief The engine's macro index for a chunk: y-major, then z, then x.
         *
         * The same expression VoxelBakePipeline::macroIndex() and the page
         * table use. Restated rather than shared because this header holds no
         * engine types -- packetSpace.cpp static_asserts the layout constants
         * against the SVO, which is the drift alarm that matters.
         *
         * @return kInvalidPacketIndex when the chunk is outside the world.
         */
        uint32_t macroIndex(const Int3& chunk) const;

        /// Inverse of macroIndex(). Undefined for an out-of-range index.
        Int3 chunkFromMacroIndex(uint32_t macroIdx) const;

        /// Linear packet index, y-major then z then x -- the same ordering as
        /// macroIndex(), so a packet's chunks are a coherent, mostly-contiguous
        /// run of macro indices.
        /// @return kInvalidPacketIndex when the packet is outside the world.
        uint32_t packetIndex(const PacketCoord& packet) const;

        /// Inverse of packetIndex(). Returns {0,0,0} for an out-of-range index.
        PacketCoord packetFromIndex(uint32_t index) const;

        // ── Packet contents ───────────────────────────────────────────────────

        /// The packet's minimum-corner chunk.
        static Int3 packetChunkOrigin(const PacketCoord& packet);

        /**
         * @brief Slot a chunk occupies inside its own packet, 0..63.
         *
         * Ordered the same way as macroIndex() -- y outer, z middle, x inner --
         * so slot order and macro order agree, which is what lets the encoder
         * consume a packet's chunk list without a sort.
         *
         * @return kInvalidPacketIndex if the chunk is not in @p packet.
         */
        static uint32_t chunkSlotInPacket(const PacketCoord& packet, const Int3& chunk);

        /// Inverse of chunkSlotInPacket(). Undefined for slot >= 64.
        static Int3 chunkFromSlot(const PacketCoord& packet, uint32_t slot);

        /**
         * @brief How many of the packet's 64 chunk slots name a chunk that
         *        exists in this world.
         *
         * 64 for an interior packet, fewer for one straddling the +X/+Y/+Z
         * edge, 0 for a packet outside the world. The clamp is the whole reason
         * this is a method on the space and not a constant.
         */
        uint32_t chunksInPacket(const PacketCoord& packet) const;

        /**
         * @brief A mask of which of the packet's 64 slots exist in this world.
         *
         * Bit `slot` is set when chunkFromSlot(packet, slot) is inside the
         * grid. The upper bound on any packet's occupancy: a packet may hold
         * fewer chunks than this (empty ones are not stored), never more.
         */
        uint64_t validSlotMask(const PacketCoord& packet) const;

        /**
         * @brief Appends every packet whose clamped box is within @p radius
         *        metres of @p world to @p out, as linear indices.
         *
         * Iterates the AABB of the radius in packet space rather than the whole
         * packet grid, so the cost is the size of the answer and not the size
         * of the world -- which is what makes it safe to call on a camera that
         * has just teleported.
         */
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

    // ── Free helpers, exposed because the tests assert on them directly ───────

    /// Floor division that is correct for negative numerators. C++'s `/`
    /// truncates toward zero, which puts voxel -1 in chunk 0 alongside voxel 0
    /// -- two different chunks sharing an index, and every symptom of it looks
    /// like a streaming bug rather than an arithmetic one.
    constexpr int32_t floorDiv(int32_t value, int32_t divisor) {
        const int32_t q = value / divisor;
        const int32_t r = value % divisor;
        return (r != 0 && ((r < 0) != (divisor < 0))) ? q - 1 : q;
    }

    /// Non-negative remainder companion to floorDiv().
    constexpr int32_t floorMod(int32_t value, int32_t divisor) {
        const int32_t r = value % divisor;
        return (r != 0 && ((r < 0) != (divisor < 0))) ? r + divisor : r;
    }

    constexpr uint32_t ceilDiv(uint32_t value, uint32_t divisor) {
        return divisor ? (value + divisor - 1) / divisor : 0;
    }

} // namespace compute::streaming
