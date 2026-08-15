/**
 * @file test_packet_space.cpp
 * @brief The streaming system's coordinate algebra and its state machine.
 *
 * NO DEVICE. Everything here is integer and float arithmetic on the packet
 * grid, plus the packet state graph and the on-disk container -- deliberately
 * the parts of the waterfall that are provable rather than observable. If a
 * packet ends up holding another packet's chunks, one of these assertions is
 * the one that should have caught it, and the failure would otherwise present
 * as terrain from somewhere else appearing at the streaming rim.
 *
 * The two properties everything else rests on:
 *
 *   1. World -> voxel -> chunk -> packet is a TOTAL, FLOOR-BASED map. Negatives
 *      go negative; positions exactly on a boundary belong to the cell above
 *      it. Truncating division instead of flooring puts voxel -1 and voxel 0 in
 *      the same chunk, and every consequence of that looks like a streaming bug.
 *
 *   2. Slot order inside a packet agrees with the engine's macro index order.
 *      The encoder consumes a packet's chunks as a run; if the two orders
 *      disagree the batch decodes into transposed cells.
 */

#include <gtest/gtest.h>

// The decode-plan tests synthesise codec containers by hand, so they need the
// wire format directly. packetDecodePlan.h deliberately does not pull it in --
// the codec appears nowhere in that interface, only in its implementation.
#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetDecodePlan.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/voxelPacket.h"

#include <algorithm>
#include <array>
#include <set>
#include <vector>

using namespace compute::streaming;

namespace {

    /// A deliberately awkward world: none of 9, 6 or 7 is a multiple of the
    /// packet edge, so every axis has a partial packet at its top. Voxel size
    /// is exactly 1 m on each axis, which keeps the expected values in the
    /// tests readable.
    PacketSpace makeRaggedSpace() {
        PacketSpace space;
        WorldBounds bounds{};
        bounds.min = Float3{ 0.0f, 0.0f, 0.0f };
        bounds.max = Float3{ 9.0f * 32, 6.0f * 32, 7.0f * 32 };
        EXPECT_TRUE(space.initialize(9, 6, 7, bounds));
        return space;
    }

    /// The editor's shipping world: 128x20x128 macro-chunks over
    /// 4096x320x4096 metres. 1 m voxels in X and Z, 0.5 m in Y.
    PacketSpace makeShippingSpace() {
        PacketSpace space;
        WorldBounds bounds{};
        bounds.min = Float3{ -2048.0f, -160.0f, -2048.0f };
        bounds.max = Float3{  2048.0f,  160.0f,  2048.0f };
        EXPECT_TRUE(space.initialize(128, 20, 128, bounds));
        return space;
    }

} // namespace

// ===========================================================================
// FLOOR DIVISION
//
// The primitive under every transform below. Tested on its own because a bug
// here is invisible in the composed maps for all non-negative inputs, which is
// every input a test that only looks at the world's interior would supply.
// ===========================================================================

TEST(PacketSpace, FloorDivisionIsCorrectForNegatives) {
    EXPECT_EQ(floorDiv(0, 4), 0);
    EXPECT_EQ(floorDiv(3, 4), 0);
    EXPECT_EQ(floorDiv(4, 4), 1);
    EXPECT_EQ(floorDiv(-1, 4), -1);   // NOT 0, which is what `/` gives
    EXPECT_EQ(floorDiv(-4, 4), -1);
    EXPECT_EQ(floorDiv(-5, 4), -2);

    EXPECT_EQ(floorMod(0, 4), 0);
    EXPECT_EQ(floorMod(-1, 4), 3);
    EXPECT_EQ(floorMod(-4, 4), 0);
    EXPECT_EQ(floorMod(-5, 4), 3);

    // The identity the transforms rely on: value == div*q + mod, everywhere.
    for (int32_t v = -40; v <= 40; ++v) {
        EXPECT_EQ(floorDiv(v, 4) * 4 + floorMod(v, 4), v) << "at v=" << v;
        EXPECT_GE(floorMod(v, 4), 0);
        EXPECT_LT(floorMod(v, 4), 4);
    }

    EXPECT_EQ(ceilDiv(0u, 4u), 0u);
    EXPECT_EQ(ceilDiv(1u, 4u), 1u);
    EXPECT_EQ(ceilDiv(4u, 4u), 1u);
    EXPECT_EQ(ceilDiv(5u, 4u), 2u);
}

// ===========================================================================
// GRID SHAPE
// ===========================================================================

TEST(PacketSpace, RejectsDegenerateWorlds) {
    PacketSpace space;
    WorldBounds ok{};
    ok.min = Float3{ 0, 0, 0 };
    ok.max = Float3{ 128, 128, 128 };

    EXPECT_FALSE(space.initialize(0, 4, 4, ok));
    EXPECT_FALSE(space.isValid());
    EXPECT_FALSE(space.initialize(4, 0, 4, ok));
    EXPECT_FALSE(space.initialize(4, 4, 0, ok));

    WorldBounds flat = ok;
    flat.max.y = flat.min.y;              // zero extent on one axis
    EXPECT_FALSE(space.initialize(4, 4, 4, flat));

    WorldBounds inverted = ok;
    inverted.max.z = inverted.min.z - 1;  // max below min
    EXPECT_FALSE(space.initialize(4, 4, 4, inverted));

    // An invalid space answers rather than crashing, and its answers are out
    // of range -- the coordinator tests containsPacket(), so "no packets" is
    // the safe degenerate behaviour.
    EXPECT_EQ(space.packetCount(), 0u);
    EXPECT_FALSE(space.containsPacket(PacketCoord{ 0, 0, 0 }));
    EXPECT_EQ(space.packetIndex(PacketCoord{ 0, 0, 0 }), kInvalidPacketIndex);
}

TEST(PacketSpace, PacketGridIsTheCeilingOfTheChunkGrid) {
    const PacketSpace ragged = makeRaggedSpace();
    EXPECT_EQ(ragged.packetGridX(), 3u);   // ceil(9/4)
    EXPECT_EQ(ragged.packetGridY(), 2u);   // ceil(6/4)
    EXPECT_EQ(ragged.packetGridZ(), 2u);   // ceil(7/4)
    EXPECT_EQ(ragged.packetCount(), 12u);
    EXPECT_EQ(ragged.chunkCount(), 9u * 6u * 7u);

    // The shipping grid divides exactly, which is why 4 was chosen -- see the
    // header note in packetSpace.h. If this ever stops holding, every packet
    // on three faces of the world becomes partial.
    const PacketSpace shipping = makeShippingSpace();
    EXPECT_EQ(shipping.packetGridX(), 32u);
    EXPECT_EQ(shipping.packetGridY(), 5u);
    EXPECT_EQ(shipping.packetGridZ(), 32u);
    EXPECT_EQ(shipping.packetCount(), 32u * 5u * 32u);

    for (uint32_t i = 0; i < shipping.packetCount(); ++i) {
        ASSERT_EQ(shipping.chunksInPacket(shipping.packetFromIndex(i)), kChunksPerPacket)
            << "packet " << i << " of the shipping grid is partial";
    }
}

TEST(PacketSpace, VoxelAndPacketSizesFollowTheWorldExtent) {
    const PacketSpace shipping = makeShippingSpace();

    EXPECT_FLOAT_EQ(shipping.voxelSize().x, 1.0f);
    EXPECT_FLOAT_EQ(shipping.voxelSize().y, 0.5f);   // 320 m over 640 voxels
    EXPECT_FLOAT_EQ(shipping.voxelSize().z, 1.0f);

    EXPECT_FLOAT_EQ(shipping.packetSize().x, 128.0f);
    EXPECT_FLOAT_EQ(shipping.packetSize().y, 64.0f);
    EXPECT_FLOAT_EQ(shipping.packetSize().z, 128.0f);
}

// ===========================================================================
// WORLD <-> CHUNK <-> PACKET
// ===========================================================================

TEST(PacketSpace, WorldToVoxelFloorsAndDoesNotClamp) {
    const PacketSpace space = makeShippingSpace();

    // The world's minimum corner is voxel zero.
    EXPECT_EQ(space.worldToVoxel(Float3{ -2048.0f, -160.0f, -2048.0f }), (Int3{ 0, 0, 0 }));

    // A hair inside is still voxel zero; a hair outside is voxel -1, NOT zero.
    EXPECT_EQ(space.worldToVoxel(Float3{ -2047.99f, -159.99f, -2047.99f }), (Int3{ 0, 0, 0 }));
    EXPECT_EQ(space.worldToVoxel(Float3{ -2048.01f, -160.01f, -2048.01f }), (Int3{ -1, -1, -1 }));

    // Y has half-metre voxels, so the axes must not share a scale.
    EXPECT_EQ(space.worldToVoxel(Float3{ -2047.0f, -159.0f, -2046.0f }), (Int3{ 1, 2, 2 }));

    // Past the far corner keeps counting rather than saturating.
    EXPECT_EQ(space.worldToVoxel(Float3{ 2048.0f, 160.0f, 2048.0f }), (Int3{ 4096, 640, 4096 }));
}

TEST(PacketSpace, BoundariesBelongToTheCellAbove) {
    const PacketSpace space = makeRaggedSpace();

    // Chunk boundaries every 32 voxels.
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ 31, 31, 31 }), (Int3{ 0, 0, 0 }));
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ 32, 32, 32 }), (Int3{ 1, 1, 1 }));
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ -1, -1, -1 }), (Int3{ -1, -1, -1 }));
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ -32, -33, -32 }), (Int3{ -1, -2, -1 }));

    // Packet boundaries every 4 chunks.
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ 3, 3, 3 }), (PacketCoord{ 0, 0, 0 }));
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ 4, 4, 4 }), (PacketCoord{ 1, 1, 1 }));
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ -1, -1, -1 }), (PacketCoord{ -1, -1, -1 }));
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ -4, -5, -4 }), (PacketCoord{ -1, -2, -1 }));

    // ...and the composed world->packet map agrees with doing it in two steps.
    for (float x = -100.0f; x < 400.0f; x += 7.3f) {
        for (float z = -50.0f; z < 300.0f; z += 11.7f) {
            const Float3 w{ x, 40.0f, z };
            ASSERT_EQ(space.worldToPacket(w),
                      PacketSpace::chunkToPacket(space.worldToChunk(w))) << "at x=" << x << " z=" << z;
        }
    }
}

TEST(PacketSpace, ChunkOriginRoundTripsThroughWorldSpace) {
    const PacketSpace space = makeShippingSpace();

    for (int32_t cx : { 0, 1, 63, 127 }) {
        for (int32_t cy : { 0, 7, 19 }) {
            for (int32_t cz : { 0, 40, 127 }) {
                const Int3 chunk{ cx, cy, cz };
                const Float3 origin = space.chunkOriginWorld(chunk);

                // The origin is inside its own chunk...
                ASSERT_EQ(space.worldToChunk(origin), chunk)
                    << "chunk " << cx << "," << cy << "," << cz;

                // ...and a hair below it is inside the previous one on every
                // axis, which is the property that makes the map a partition
                // rather than an approximate lookup.
                const Float3 below{ origin.x - 0.001f, origin.y - 0.001f, origin.z - 0.001f };
                const Int3 prev = space.worldToChunk(below);
                ASSERT_EQ(prev.x, cx - 1);
                ASSERT_EQ(prev.y, cy - 1);
                ASSERT_EQ(prev.z, cz - 1);
            }
        }
    }
}

// ===========================================================================
// LINEAR INDICES
// ===========================================================================

TEST(PacketSpace, MacroIndexIsABijectionOverTheChunkGrid) {
    const PacketSpace space = makeRaggedSpace();

    std::set<uint32_t> seen;
    for (int32_t cy = 0; cy < 6; ++cy) {
        for (int32_t cz = 0; cz < 7; ++cz) {
            for (int32_t cx = 0; cx < 9; ++cx) {
                const Int3 chunk{ cx, cy, cz };
                const uint32_t idx = space.macroIndex(chunk);
                ASSERT_NE(idx, kInvalidPacketIndex);
                ASSERT_LT(idx, space.chunkCount());
                ASSERT_TRUE(seen.insert(idx).second) << "macro index " << idx << " reused";
                ASSERT_EQ(space.chunkFromMacroIndex(idx), chunk);
            }
        }
    }
    EXPECT_EQ(seen.size(), space.chunkCount());

    // Outside the grid is refused, not wrapped.
    EXPECT_EQ(space.macroIndex(Int3{ -1, 0, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.macroIndex(Int3{ 9, 0, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.macroIndex(Int3{ 0, 6, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.macroIndex(Int3{ 0, 0, 7 }), kInvalidPacketIndex);
}

TEST(PacketSpace, MacroIndexMatchesTheEngineConvention) {
    // y-major, then z, then x -- the expression VoxelBakePipeline::macroIndex()
    // and the SVO page table both use. Written out literally here so a change
    // to the packing has to be made in two places on purpose.
    const PacketSpace space = makeRaggedSpace();
    const uint32_t gx = space.chunkGridX(), gz = space.chunkGridZ();

    for (int32_t cy = 0; cy < 6; ++cy)
        for (int32_t cz = 0; cz < 7; ++cz)
            for (int32_t cx = 0; cx < 9; ++cx)
                ASSERT_EQ(space.macroIndex(Int3{ cx, cy, cz }),
                          static_cast<uint32_t>(cy) * gx * gz + static_cast<uint32_t>(cz) * gx + static_cast<uint32_t>(cx));
}

TEST(PacketSpace, PacketIndexIsABijectionOverThePacketGrid) {
    const PacketSpace space = makeRaggedSpace();

    std::set<uint32_t> seen;
    for (uint32_t i = 0; i < space.packetCount(); ++i) {
        const PacketCoord coord = space.packetFromIndex(i);
        ASSERT_TRUE(space.containsPacket(coord)) << "index " << i << " decoded outside the grid";
        ASSERT_EQ(space.packetIndex(coord), i);
        ASSERT_TRUE(seen.insert(i).second);
    }
    EXPECT_EQ(seen.size(), space.packetCount());

    EXPECT_EQ(space.packetIndex(PacketCoord{ -1, 0, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.packetIndex(PacketCoord{ 3, 0, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.packetIndex(PacketCoord{ 0, 2, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.packetIndex(PacketCoord{ 0, 0, 2 }), kInvalidPacketIndex);
}

// ===========================================================================
// PACKET CONTENTS
// ===========================================================================

TEST(PacketSpace, SlotOrderAgreesWithMacroOrder) {
    // The property the batch encoder depends on: walking a packet's slots 0..63
    // walks its chunks in ascending macro index. A packet's chunks are not
    // contiguous in macro space -- they are a 4x4x4 window of a much wider grid
    // -- but they must be MONOTONIC, or the batch's TOC and the page list
    // disagree about which chunk is which.
    const PacketSpace space = makeShippingSpace();
    const PacketCoord packet{ 5, 2, 9 };

    uint32_t previous = 0;
    bool first = true;
    for (uint32_t slot = 0; slot < kChunksPerPacket; ++slot) {
        const Int3 chunk = PacketSpace::chunkFromSlot(packet, slot);
        ASSERT_EQ(PacketSpace::chunkSlotInPacket(packet, chunk), slot) << "slot " << slot;
        ASSERT_EQ(PacketSpace::chunkToPacket(chunk), packet);

        const uint32_t macro = space.macroIndex(chunk);
        ASSERT_NE(macro, kInvalidPacketIndex);
        if (!first) ASSERT_GT(macro, previous) << "slot order is not monotonic at slot " << slot;
        previous = macro;
        first = false;
    }
}

TEST(PacketSpace, ChunksOutsideAPacketHaveNoSlot) {
    const PacketCoord packet{ 2, 1, 3 };
    const Int3 origin = PacketSpace::packetChunkOrigin(packet);
    EXPECT_EQ(origin, (Int3{ 8, 4, 12 }));

    EXPECT_EQ(PacketSpace::chunkSlotInPacket(packet, Int3{ 7, 4, 12 }), kInvalidPacketIndex);
    EXPECT_EQ(PacketSpace::chunkSlotInPacket(packet, Int3{ 12, 4, 12 }), kInvalidPacketIndex);
    EXPECT_EQ(PacketSpace::chunkSlotInPacket(packet, Int3{ 8, 3, 12 }), kInvalidPacketIndex);
    EXPECT_EQ(PacketSpace::chunkSlotInPacket(packet, Int3{ 8, 4, 16 }), kInvalidPacketIndex);

    EXPECT_EQ(PacketSpace::chunkSlotInPacket(packet, origin), 0u);
    EXPECT_EQ(PacketSpace::chunkSlotInPacket(packet, Int3{ 11, 7, 15 }), kChunksPerPacket - 1);
}

TEST(PacketSpace, PartialPacketsAtTheEdgeCountOnlyRealChunks) {
    const PacketSpace space = makeRaggedSpace();   // 9 x 6 x 7 chunks

    // The corner packet {2,1,1} covers chunks x 8..11, y 4..7, z 4..7 against a
    // world that ends at 8, 5, 6 inclusive -- so 1 x 2 x 3 real chunks.
    const PacketCoord corner{ 2, 1, 1 };
    EXPECT_EQ(space.chunksInPacket(corner), 1u * 2u * 3u);
    EXPECT_EQ(popcount64(space.validSlotMask(corner)), space.chunksInPacket(corner));

    // The interior packet is full.
    EXPECT_EQ(space.chunksInPacket(PacketCoord{ 0, 0, 0 }), kChunksPerPacket);

    // Outside the grid holds nothing at all.
    EXPECT_EQ(space.chunksInPacket(PacketCoord{ 3, 0, 0 }), 0u);
    EXPECT_EQ(space.validSlotMask(PacketCoord{ 3, 0, 0 }), 0ull);

    // THE PARTITION PROPERTY: every chunk of the world belongs to exactly one
    // packet, and no packet claims a chunk that is not there. Anything else and
    // the streamer either double-loads chunks or leaves holes.
    uint32_t total = 0;
    for (uint32_t i = 0; i < space.packetCount(); ++i)
        total += space.chunksInPacket(space.packetFromIndex(i));
    EXPECT_EQ(total, space.chunkCount());

    // ...checked from the other side too, chunk by chunk.
    for (uint32_t m = 0; m < space.chunkCount(); ++m) {
        const Int3 chunk = space.chunkFromMacroIndex(m);
        const PacketCoord packet = PacketSpace::chunkToPacket(chunk);
        ASSERT_TRUE(space.containsPacket(packet));
        const uint32_t slot = PacketSpace::chunkSlotInPacket(packet, chunk);
        ASSERT_NE(slot, kInvalidPacketIndex);
        ASSERT_NE(space.validSlotMask(packet) & (1ull << slot), 0ull)
            << "chunk " << m << " is not marked valid in its own packet";
    }
}

// ===========================================================================
// DISTANCE AND RADIUS QUERIES
// ===========================================================================

TEST(PacketSpace, PacketBoundsAreClampedToTheWorld) {
    const PacketSpace space = makeRaggedSpace();   // world is 288 x 192 x 224 m

    Float3 lo{}, hi{};
    space.packetBoundsWorld(PacketCoord{ 2, 1, 1 }, lo, hi);

    // The packet's nominal extent runs to 384 x 256 x 256; the world stops
    // first. An unclamped box would put the eviction radius' near face in
    // space that has no chunks, so distant packets would be held resident.
    EXPECT_FLOAT_EQ(lo.x, 256.0f);
    EXPECT_FLOAT_EQ(hi.x, 288.0f);
    EXPECT_FLOAT_EQ(hi.y, 192.0f);
    EXPECT_FLOAT_EQ(hi.z, 224.0f);
}

TEST(PacketSpace, DistanceIsZeroInsideAndGrowsOutside) {
    const PacketSpace space = makeShippingSpace();
    const PacketCoord packet{ 16, 2, 16 };

    const Float3 center = space.packetCenterWorld(packet);
    EXPECT_FLOAT_EQ(space.distanceToPacket(packet, center), 0.0f);
    EXPECT_FLOAT_EQ(space.distanceToPacketCenter(packet, center), 0.0f);

    // A point straight out along +X is exactly its distance from the near face.
    Float3 lo{}, hi{};
    space.packetBoundsWorld(packet, lo, hi);
    const Float3 outside{ hi.x + 75.0f, center.y, center.z };
    EXPECT_NEAR(space.distanceToPacket(packet, outside), 75.0f, 1e-3f);

    // The centre distance is the larger of the two everywhere outside, which is
    // why the eviction test uses the box: the centre measure would evict a
    // packet whose near face is still under the camera.
    EXPECT_GT(space.distanceToPacketCenter(packet, outside),
              space.distanceToPacket(packet, outside));
}

TEST(PacketSpace, RadiusQueryMatchesABruteForceScan) {
    const PacketSpace space = makeShippingSpace();
    const Float3 camera{ 137.0f, 12.0f, -450.0f };

    for (float radius : { 0.0f, 60.0f, 300.0f, 1200.0f }) {
        std::vector<uint32_t> got;
        space.collectPacketsInRadius(camera, radius, got);
        std::sort(got.begin(), got.end());

        std::vector<uint32_t> want;
        for (uint32_t i = 0; i < space.packetCount(); ++i)
            if (space.distanceToPacket(space.packetFromIndex(i), camera) <= radius)
                want.push_back(i);

        ASSERT_EQ(got, want) << "radius " << radius;
        // No duplicates: the coordinator uses this to build a set and a repeat
        // would double-count the RAM budget.
        ASSERT_EQ(std::adjacent_find(got.begin(), got.end()), got.end());
    }
}

TEST(PacketSpace, RadiusQueryCostsTheAnswerAndNotTheWorld) {
    // A camera far outside the world with a small radius must produce nothing
    // -- and, more to the point, must not have walked 5,120 packets to say so.
    // The observable half of that is the empty result; the cost is asserted by
    // the AABB walk in the implementation.
    const PacketSpace space = makeShippingSpace();

    std::vector<uint32_t> out;
    space.collectPacketsInRadius(Float3{ 100000.0f, 0.0f, 0.0f }, 50.0f, out);
    EXPECT_TRUE(out.empty());

    // A radius that swallows the world returns all of it, exactly once each.
    space.collectPacketsInRadius(Float3{ 0, 0, 0 }, 100000.0f, out);
    EXPECT_EQ(out.size(), space.packetCount());
}

// ===========================================================================
// THE STATE MACHINE
// ===========================================================================

TEST(PacketState, TheFullWaterfallIsLegalInBothDirections) {
    // Inbound: disk to VRAM.
    EXPECT_TRUE(isLegalTransition(PacketState::Unloaded,        PacketState::LoadingFromDisk));
    EXPECT_TRUE(isLegalTransition(PacketState::LoadingFromDisk, PacketState::InRam));
    EXPECT_TRUE(isLegalTransition(PacketState::InRam,           PacketState::UploadingToVram));
    EXPECT_TRUE(isLegalTransition(PacketState::UploadingToVram, PacketState::InVram));

    // Outbound, dirty: VRAM to disk.
    EXPECT_TRUE(isLegalTransition(PacketState::InVram,        PacketState::EvictingToRam));
    EXPECT_TRUE(isLegalTransition(PacketState::EvictingToRam, PacketState::InRam));
    EXPECT_TRUE(isLegalTransition(PacketState::InRam,         PacketState::WritingToDisk));
    EXPECT_TRUE(isLegalTransition(PacketState::WritingToDisk, PacketState::Unloaded));

    // Outbound, clean: both the read-back AND the write are skipped entirely.
    // A packet the GPU never edited already has an identical host copy, so its
    // demotion is a block free and its removal is a drop.
    EXPECT_TRUE(isLegalTransition(PacketState::InVram, PacketState::InRam));
    EXPECT_TRUE(isLegalTransition(PacketState::InRam,  PacketState::Unloaded));
}

TEST(PacketState, TiersCannotBeSkipped) {
    // The whole point of a waterfall is that it has steps. Every one of these
    // is a shortcut that would leave a tier's bookkeeping describing a packet
    // that is not there.
    EXPECT_FALSE(isLegalTransition(PacketState::Unloaded, PacketState::InRam));
    EXPECT_FALSE(isLegalTransition(PacketState::Unloaded, PacketState::InVram));
    EXPECT_FALSE(isLegalTransition(PacketState::InRam,    PacketState::InVram));
    EXPECT_FALSE(isLegalTransition(PacketState::InVram,   PacketState::Unloaded));
    EXPECT_FALSE(isLegalTransition(PacketState::InVram,   PacketState::WritingToDisk));

    // A failure is not resumable. Anything but a restart from the bottom means
    // trusting the buffer whose contents are exactly what is in doubt.
    EXPECT_TRUE(isLegalTransition(PacketState::Failed, PacketState::Unloaded));
    EXPECT_FALSE(isLegalTransition(PacketState::Failed, PacketState::InRam));
    EXPECT_FALSE(isLegalTransition(PacketState::Failed, PacketState::LoadingFromDisk));
    EXPECT_FALSE(isLegalTransition(PacketState::Failed, PacketState::InVram));
}

TEST(PacketState, InFlightStatesAreCancellableToWhereTheirDataStillIs) {
    // A read that is no longer wanted drops back to Unloaded -- nothing was
    // published, so nothing is lost.
    EXPECT_TRUE(isLegalTransition(PacketState::LoadingFromDisk, PacketState::Unloaded));

    // An upload that is no longer wanted drops back to InRam, NOT to Unloaded:
    // the host copy is the transfer's source and is still valid. Allowing the
    // shortcut would free a buffer the GPU is reading.
    EXPECT_TRUE(isLegalTransition(PacketState::UploadingToVram, PacketState::InRam));
    EXPECT_FALSE(isLegalTransition(PacketState::UploadingToVram, PacketState::Unloaded));

    // A download in flight cannot be abandoned at all: its destination buffer
    // is being written by the device.
    EXPECT_FALSE(isLegalTransition(PacketState::EvictingToRam, PacketState::Unloaded));
    EXPECT_FALSE(isLegalTransition(PacketState::EvictingToRam, PacketState::InVram));

    // A write-back in flight likewise: the payload is the write's source.
    EXPECT_FALSE(isLegalTransition(PacketState::WritingToDisk, PacketState::InRam));
}

TEST(PacketState, SelfTransitionsAreAlwaysLegal) {
    for (uint8_t i = 0; i < static_cast<uint8_t>(PacketState::Count); ++i) {
        const auto s = static_cast<PacketState>(i);
        EXPECT_TRUE(isLegalTransition(s, s)) << toString(s);
    }
}

TEST(PacketState, ResidencyPredicatesCoverEveryTransferSource) {
    // The invariant these exist for: a state that is the SOURCE of an in-flight
    // transfer must report residency in the tier it is being read from, or the
    // tier's eviction pass will free memory the transfer is reading.
    EXPECT_TRUE(hasRamResidency(PacketState::InRam));
    EXPECT_TRUE(hasRamResidency(PacketState::UploadingToVram));  // host->device source
    EXPECT_TRUE(hasRamResidency(PacketState::WritingToDisk));    // host->disk source
    EXPECT_FALSE(hasRamResidency(PacketState::EvictingToRam));   // destination, not yet valid
    EXPECT_FALSE(hasRamResidency(PacketState::LoadingFromDisk));
    EXPECT_FALSE(hasRamResidency(PacketState::Unloaded));
    EXPECT_FALSE(hasRamResidency(PacketState::InVram));

    EXPECT_TRUE(hasVramResidency(PacketState::InVram));
    EXPECT_TRUE(hasVramResidency(PacketState::EvictingToRam));   // device->host source
    EXPECT_FALSE(hasVramResidency(PacketState::UploadingToVram));
    EXPECT_FALSE(hasVramResidency(PacketState::InRam));

    EXPECT_TRUE(isInFlight(PacketState::LoadingFromDisk));
    EXPECT_TRUE(isInFlight(PacketState::UploadingToVram));
    EXPECT_TRUE(isInFlight(PacketState::EvictingToRam));
    EXPECT_TRUE(isInFlight(PacketState::WritingToDisk));
    EXPECT_FALSE(isInFlight(PacketState::Unloaded));
    EXPECT_FALSE(isInFlight(PacketState::InRam));
    EXPECT_FALSE(isInFlight(PacketState::InVram));
    EXPECT_FALSE(isInFlight(PacketState::Failed));
}

// ===========================================================================
// THE ON-DISK CONTAINER
// ===========================================================================

TEST(PacketBlob, RoundTripsCoordinateOccupancyAndPayload) {
    std::vector<uint8_t> payload(1500);
    for (size_t i = 0; i < payload.size(); ++i)
        payload[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);

    const PacketCoord coord{ -3, 17, 42 };
    const uint64_t occupancy = 0xF0F0'0000'DEAD'BEEFull;

    std::vector<uint8_t> blob;
    const size_t written = encodePacketBlob(coord, occupancy, payload.data(), payload.size(), blob);
    EXPECT_EQ(written, sizeof(PacketBlobHeader) + payload.size());
    EXPECT_EQ(blob.size(), written);

    PacketBlobHeader header{};
    size_t offset = 0;
    ASSERT_EQ(decodePacketBlob(blob.data(), blob.size(), header, offset), BlobStatus::Ok);

    EXPECT_EQ(header.px, coord.px);
    EXPECT_EQ(header.py, coord.py);
    EXPECT_EQ(header.pz, coord.pz);
    EXPECT_EQ(header.occupancy, occupancy);
    EXPECT_EQ(header.chunkCount, popcount64(occupancy));
    EXPECT_EQ(header.payloadBytes, payload.size());
    EXPECT_EQ(offset, sizeof(PacketBlobHeader));
    EXPECT_EQ(std::memcmp(blob.data() + offset, payload.data(), payload.size()), 0);
}

TEST(PacketBlob, AnEmptyPacketIsAValidBlob) {
    // "Known to be all air" has to be storable, or the streamer cannot tell it
    // from "not yet read" and re-reads empty sky forever.
    std::vector<uint8_t> blob;
    encodePacketBlob(PacketCoord{ 1, 2, 3 }, 0, nullptr, 0, blob);

    PacketBlobHeader header{};
    size_t offset = 0;
    ASSERT_EQ(decodePacketBlob(blob.data(), blob.size(), header, offset), BlobStatus::Ok);
    EXPECT_EQ(header.occupancy, 0ull);
    EXPECT_EQ(header.chunkCount, 0u);
    EXPECT_EQ(header.payloadBytes, 0u);
}

TEST(PacketBlob, RejectsEveryFormOfDamage) {
    std::vector<uint8_t> payload(256, 0xAB);
    std::vector<uint8_t> blob;
    encodePacketBlob(PacketCoord{ 0, 0, 0 }, 1, payload.data(), payload.size(), blob);

    PacketBlobHeader header{};
    size_t offset = 0;

    EXPECT_EQ(decodePacketBlob(nullptr, 0, header, offset), BlobStatus::TooShort);
    EXPECT_EQ(decodePacketBlob(blob.data(), sizeof(PacketBlobHeader) - 1, header, offset),
              BlobStatus::TooShort);

    // Truncated after the header: the size no longer matches what it declares.
    EXPECT_EQ(decodePacketBlob(blob.data(), blob.size() - 4, header, offset), BlobStatus::SizeMismatch);

    // Longer than declared -- a concatenation error. Accepting the prefix is
    // how a store with a bad index serves the wrong packet forever.
    std::vector<uint8_t> over = blob;
    over.push_back(0);
    EXPECT_EQ(decodePacketBlob(over.data(), over.size(), header, offset), BlobStatus::SizeMismatch);

    std::vector<uint8_t> flipped = blob;
    flipped[sizeof(PacketBlobHeader) + 100] ^= 0x01;
    EXPECT_EQ(decodePacketBlob(flipped.data(), flipped.size(), header, offset), BlobStatus::HashMismatch);

    std::vector<uint8_t> wrongMagic = blob;
    wrongMagic[0] ^= 0xFF;
    EXPECT_EQ(decodePacketBlob(wrongMagic.data(), wrongMagic.size(), header, offset), BlobStatus::BadMagic);

    std::vector<uint8_t> future = blob;
    future[4] = static_cast<uint8_t>(kPacketBlobVersion + 1);
    EXPECT_EQ(decodePacketBlob(future.data(), future.size(), header, offset), BlobStatus::BadVersion);

    // Nothing above may have written to the outputs.
    EXPECT_EQ(header.magic, 0u);
    EXPECT_EQ(offset, 0u);
}

TEST(PacketBlob, PopcountIsCorrect) {
    EXPECT_EQ(popcount64(0), 0u);
    EXPECT_EQ(popcount64(1), 1u);
    EXPECT_EQ(popcount64(~0ull), 64u);
    EXPECT_EQ(popcount64(0xF0F0F0F0F0F0F0F0ull), 32u);

    VoxelPacket packet;
    packet.occupancy = 0b1011;
    EXPECT_EQ(packet.chunkCount(), 3u);
}

TEST(PacketBlob, DirtyIsAGenerationComparison) {
    VoxelPacket packet;
    EXPECT_FALSE(packet.dirty());

    packet.generation = 1;
    EXPECT_TRUE(packet.dirty());

    // A write-back that lands clears it, with no second flag to keep in step.
    packet.diskGeneration = packet.generation;
    EXPECT_FALSE(packet.dirty());

    // ...and an edit during the write leaves it dirty afterwards, which is the
    // case a boolean flag cleared on completion would get wrong.
    packet.generation = 2;
    EXPECT_TRUE(packet.dirty());
}

// ===========================================================================
// THE DECODE PLAN
//
// The joint between the tiers and the codec: a packet's payload is a codec
// batch container, and turning it into a decode needs the one thing the
// container does not carry -- which page each of its chunks belongs in.
//
// The correctness argument is an ordering one (see packetDecodePlan.h) and its
// failure mode is silent: pairing the right chunks with the wrong pages yields
// real geometry in the wrong cells. So the fixtures below use SPARSE occupancy
// throughout. With a full or prefix-shaped occupancy word, container index and
// slot number coincide, and a plan that confused the two would pass.
// ===========================================================================

namespace {

    /// A minimal but well-formed CA container for @p chunkCount chunks. Only the
    /// fields the plan reads are meaningful; the bytes past the TOC are filler,
    /// because the plan never looks at them.
    ///
    /// @param occupancy what the container DECLARES it holds. Zero means "make
    ///        it agree with whatever the test passes to the plan" and is filled
    ///        in by the caller through makeContainerFor(); a test that wants the
    ///        two to disagree passes a value here on purpose.
    std::vector<uint8_t> makeContainer(uint32_t chunkCount, uint32_t trailingBytes = 64,
                                       uint64_t occupancy = 0) {
        const size_t tocBytes = static_cast<size_t>(chunkCount) * compute::kVoxelTOCEntrySize;
        std::vector<uint8_t> buf(compute::kVoxelBitstreamHeaderSize + tocBytes + trailingBytes, 0);

        auto* header = reinterpret_cast<compute::VoxelBitstreamHeader*>(buf.data());
        header->chunkCount     = chunkCount;
        header->totalSizeBytes = static_cast<uint32_t>(buf.size());
        header->reserved[0]    = compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_CA);
        compute::setPacketOccupancy(*header, occupancy ? occupancy
                                                       : compute::denseVoxelOccupancy(chunkCount));

        auto* toc = reinterpret_cast<compute::VoxelChunkTOCEntry*>(
            buf.data() + compute::kVoxelBitstreamHeaderSize);
        for (uint32_t i = 0; i < chunkCount; ++i) {
            toc[i].dataOffset =
                static_cast<uint32_t>(compute::kVoxelBitstreamHeaderSize + tocBytes);
        }
        return buf;
    }

    /// A container that agrees with @p occupancy: the shape a real encode
    /// produces, since version 2 puts the mask the batch was built from into the
    /// header. Most tests below want this -- they are about the ORDERING, and a
    /// container disagreeing with its index is a different failure with its own
    /// test.
    std::vector<uint8_t> makeContainerFor(uint64_t occupancy, uint32_t trailingBytes = 64) {
        return makeContainer(compute::voxelOccupancyCount(occupancy), trailingBytes, occupancy);
    }

    /// pageForSlot with every slot unresolved, for a test to fill selectively.
    std::array<uint32_t, kChunksPerPacket> noPages() {
        std::array<uint32_t, kChunksPerPacket> pages{};
        pages.fill(kNoPage);
        return pages;
    }

} // namespace

class PacketDecodePlanTest : public ::testing::Test {};

// THE ORDERING CLAIM ITSELF. Container index is a RANK among set bits, not a
// slot number, and this occupancy makes the two disagree at every entry.
TEST_F(PacketDecodePlanTest, ContainerOrderIsRankAmongSetBitsNotSlotNumber) {
    const uint64_t occupancy = (1ull << 3) | (1ull << 17) | (1ull << 40) | (1ull << 63);

    std::vector<uint32_t> slots;
    packetSlotsInContainerOrder(occupancy, slots);
    ASSERT_EQ(slots.size(), 4u);
    EXPECT_EQ(slots[0],  3u);
    EXPECT_EQ(slots[1], 17u);
    EXPECT_EQ(slots[2], 40u);
    EXPECT_EQ(slots[3], 63u);

    // Deliberately unordered pages, so a plan that returned slot numbers, or the
    // caller's array unpermuted, is visibly wrong.
    auto pages = noPages();
    pages[3]  = 900;
    pages[17] = 12;
    pages[40] = 0;      // page 0 is a real page and must not read as "no page"
    pages[63] = 77;

    const std::vector<uint8_t> container = makeContainerFor(occupancy);
    std::vector<uint32_t> plan;
    ASSERT_EQ(buildPacketDecodePlan(occupancy, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::Ok);

    ASSERT_EQ(plan.size(), 4u);
    EXPECT_EQ(plan[0], 900u);
    EXPECT_EQ(plan[1],  12u);
    EXPECT_EQ(plan[2],   0u);
    EXPECT_EQ(plan[3],  77u);
}

// A full packet is the case that hides the bug above, so it is worth asserting
// that it still works rather than only testing the sparse one.
TEST_F(PacketDecodePlanTest, FullPacketMapsEverySlotInOrder) {
    auto pages = noPages();
    for (uint32_t s = 0; s < kChunksPerPacket; ++s) pages[s] = 1000 + s;

    const std::vector<uint8_t> container = makeContainerFor(~0ull);
    std::vector<uint32_t> plan;
    ASSERT_EQ(buildPacketDecodePlan(~0ull, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::Ok);

    ASSERT_EQ(plan.size(), kChunksPerPacket);
    for (uint32_t s = 0; s < kChunksPerPacket; ++s) EXPECT_EQ(plan[s], 1000u + s);
}

// An empty packet is legal -- the world is mostly air, and a packet with no
// geometry is never uploaded at all. It must plan to nothing rather than fail.
TEST_F(PacketDecodePlanTest, EmptyOccupancyPlansNothing) {
    const std::vector<uint8_t> container = makeContainerFor(0ull);
    const auto pages = noPages();
    std::vector<uint32_t> plan;

    EXPECT_EQ(buildPacketDecodePlan(0ull, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::Ok);
    EXPECT_TRUE(plan.empty());
}

// The index and the payload disagreeing is the case that would decode a
// neighbour's chunks into this packet's cells. It has to be caught here,
// because on the device there is nothing left to check it against.
TEST_F(PacketDecodePlanTest, RejectsAContainerThatDisagreesWithTheOccupancy) {
    const uint64_t occupancy = (1ull << 1) | (1ull << 2) | (1ull << 9);  // 3 chunks

    // Declares the caller's occupancy but carries two chunks. The masks agree,
    // so this gets past the header check and is caught by the count.
    const std::vector<uint8_t> container = makeContainer(2, /*trailing*/ 64, occupancy);

    auto pages = noPages();
    pages[1] = 4; pages[2] = 5; pages[9] = 6;

    std::vector<uint32_t> plan;
    EXPECT_EQ(buildPacketDecodePlan(occupancy, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::ChunkCountMismatch);
    EXPECT_TRUE(plan.empty());
}

// ⚠️ THE CHECK POPCOUNT CANNOT DO, and the reason the occupancy word was worth
// eight bytes of header.
//
// Both masks below have three bits set, so the count test above passes them
// both. They name DIFFERENT SLOTS -- so under the old rules every chunk in this
// container would have been decoded into some other chunk's page, producing
// real geometry in the wrong cells of the world with nothing anywhere reporting
// a fault. The container's own copy of the mask is what makes that detectable.
TEST_F(PacketDecodePlanTest, RejectsAContainerWhoseOwnOccupancyNamesOtherSlots) {
    const uint64_t indexSays     = (1ull << 1) | (1ull << 2) | (1ull << 9);
    const uint64_t containerSays = (1ull << 1) | (1ull << 2) | (1ull << 40);
    ASSERT_EQ(compute::voxelOccupancyCount(indexSays),
              compute::voxelOccupancyCount(containerSays))
        << "the masks must be the same SIZE, or the count check would catch this and "
           "the test would prove nothing about the header";

    const std::vector<uint8_t> container = makeContainerFor(containerSays);

    auto pages = noPages();
    pages[1] = 4; pages[2] = 5; pages[9] = 6; pages[40] = 7;

    std::vector<uint32_t> plan;
    EXPECT_EQ(buildPacketDecodePlan(indexSays, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::OccupancyMismatch);
    EXPECT_TRUE(plan.empty());
}

// Damage and misidentification, distinguished. Each is a different operational
// problem and collapsing them into one bool would lose that.
TEST_F(PacketDecodePlanTest, DistinguishesEveryRejectionReason) {
    const uint64_t occupancy = (1ull << 0) | (1ull << 5);
    auto pages = noPages();
    pages[0] = 11; pages[5] = 12;
    std::vector<uint32_t> plan;

    // Nothing at all, and less than a header.
    EXPECT_EQ(buildPacketDecodePlan(occupancy, nullptr, 0, pages.data(), plan),
              DecodePlanStatus::PayloadTooShort);
    const std::vector<uint8_t> runt(8, 0);
    EXPECT_EQ(buildPacketDecodePlan(occupancy, runt.data(), runt.size(), pages.data(), plan),
              DecodePlanStatus::PayloadTooShort);

    // A header whose tag is not ours. Checked BEFORE the count, so a payload
    // that is not a container at all cannot size a TOC walk.
    {
        std::vector<uint8_t> bad = makeContainerFor(occupancy);
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->reserved[0] = 0xDEADBEEFu;
        EXPECT_EQ(buildPacketDecodePlan(occupancy, bad.data(), bad.size(), pages.data(), plan),
                  DecodePlanStatus::BadStreamTag);
    }

    // The right codec, the wrong format: a tile stream is not a CA stream, and
    // the two are indistinguishable without the tag.
    {
        std::vector<uint8_t> tiles = makeContainerFor(occupancy);
        reinterpret_cast<compute::VoxelBitstreamHeader*>(tiles.data())->reserved[0] =
            compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_UINT4_TILE);
        EXPECT_EQ(buildPacketDecodePlan(occupancy, tiles.data(), tiles.size(),
                                        pages.data(), plan),
                  DecodePlanStatus::BadStreamTag);
    }

    // A container truncated inside its own TOC: the count is plausible, the
    // entries are not all there.
    {
        std::vector<uint8_t> cut = makeContainerFor(occupancy);
        cut.resize(compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize);
        EXPECT_EQ(buildPacketDecodePlan(occupancy, cut.data(), cut.size(), pages.data(), plan),
                  DecodePlanStatus::PayloadTooShort);
    }

    // A TOC entry pointing past the end. The decoder would follow it into
    // whatever the allocator handed out next.
    {
        std::vector<uint8_t> bad = makeContainerFor(occupancy);
        auto* toc = reinterpret_cast<compute::VoxelChunkTOCEntry*>(
            bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[1].dataOffset = static_cast<uint32_t>(bad.size()) + 1;
        EXPECT_EQ(buildPacketDecodePlan(occupancy, bad.data(), bad.size(), pages.data(), plan),
                  DecodePlanStatus::TocOutOfRange);
    }

    // The caller's own bookkeeping being incomplete -- the one recoverable
    // failure, and the only one worth retrying rather than reporting.
    {
        const std::vector<uint8_t> ok = makeContainerFor(occupancy);
        auto missing = noPages();
        missing[0] = 11;  // slot 5 left unresolved
        EXPECT_EQ(buildPacketDecodePlan(occupancy, ok.data(), ok.size(), missing.data(), plan),
                  DecodePlanStatus::UnresolvedPage);
        EXPECT_TRUE(plan.empty()) << "A refused plan must not leave a partial one behind.";
    }
}
