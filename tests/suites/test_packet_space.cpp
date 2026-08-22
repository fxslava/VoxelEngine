

#include <gtest/gtest.h>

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
    PacketSpace makeRaggedSpace() {
        PacketSpace space;
        WorldBounds bounds{};
        bounds.min = Float3{ 0.0f, 0.0f, 0.0f };
        bounds.max = Float3{ 9.0f * 32, 6.0f * 32, 7.0f * 32 };
        EXPECT_TRUE(space.initialize(9, 6, 7, bounds));
        return space;
    }

    PacketSpace makeShippingSpace() {
        PacketSpace space;
        WorldBounds bounds{};
        bounds.min = Float3{ -2048.0f, -160.0f, -2048.0f };
        bounds.max = Float3{  2048.0f,  160.0f,  2048.0f };
        EXPECT_TRUE(space.initialize(128, 20, 128, bounds));
        return space;
    }

}

TEST(PacketSpace, FloorDivisionIsCorrectForNegatives) {
    EXPECT_EQ(floorDiv(0, 4), 0);
    EXPECT_EQ(floorDiv(3, 4), 0);
    EXPECT_EQ(floorDiv(4, 4), 1);
    EXPECT_EQ(floorDiv(-1, 4), -1);
    EXPECT_EQ(floorDiv(-4, 4), -1);
    EXPECT_EQ(floorDiv(-5, 4), -2);

    EXPECT_EQ(floorMod(0, 4), 0);
    EXPECT_EQ(floorMod(-1, 4), 3);
    EXPECT_EQ(floorMod(-4, 4), 0);
    EXPECT_EQ(floorMod(-5, 4), 3);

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
    flat.max.y = flat.min.y;
    EXPECT_FALSE(space.initialize(4, 4, 4, flat));

    WorldBounds inverted = ok;
    inverted.max.z = inverted.min.z - 1;
    EXPECT_FALSE(space.initialize(4, 4, 4, inverted));

    EXPECT_EQ(space.packetCount(), 0u);
    EXPECT_FALSE(space.containsPacket(PacketCoord{ 0, 0, 0 }));
    EXPECT_EQ(space.packetIndex(PacketCoord{ 0, 0, 0 }), kInvalidPacketIndex);
}

TEST(PacketSpace, PacketGridIsTheCeilingOfTheChunkGrid) {
    const PacketSpace ragged = makeRaggedSpace();
    EXPECT_EQ(ragged.packetGridX(), 3u);
    EXPECT_EQ(ragged.packetGridY(), 2u);
    EXPECT_EQ(ragged.packetGridZ(), 2u);
    EXPECT_EQ(ragged.packetCount(), 12u);
    EXPECT_EQ(ragged.chunkCount(), 9u * 6u * 7u);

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
    EXPECT_FLOAT_EQ(shipping.voxelSize().y, 0.5f);
    EXPECT_FLOAT_EQ(shipping.voxelSize().z, 1.0f);

    EXPECT_FLOAT_EQ(shipping.packetSize().x, 128.0f);
    EXPECT_FLOAT_EQ(shipping.packetSize().y, 64.0f);
    EXPECT_FLOAT_EQ(shipping.packetSize().z, 128.0f);
}

TEST(PacketSpace, WorldToVoxelFloorsAndDoesNotClamp) {
    const PacketSpace space = makeShippingSpace();

    EXPECT_EQ(space.worldToVoxel(Float3{ -2048.0f, -160.0f, -2048.0f }), (Int3{ 0, 0, 0 }));

    EXPECT_EQ(space.worldToVoxel(Float3{ -2047.99f, -159.99f, -2047.99f }), (Int3{ 0, 0, 0 }));
    EXPECT_EQ(space.worldToVoxel(Float3{ -2048.01f, -160.01f, -2048.01f }), (Int3{ -1, -1, -1 }));

    EXPECT_EQ(space.worldToVoxel(Float3{ -2047.0f, -159.0f, -2046.0f }), (Int3{ 1, 2, 2 }));

    EXPECT_EQ(space.worldToVoxel(Float3{ 2048.0f, 160.0f, 2048.0f }), (Int3{ 4096, 640, 4096 }));
}

TEST(PacketSpace, BoundariesBelongToTheCellAbove) {
    const PacketSpace space = makeRaggedSpace();

    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ 31, 31, 31 }), (Int3{ 0, 0, 0 }));
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ 32, 32, 32 }), (Int3{ 1, 1, 1 }));
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ -1, -1, -1 }), (Int3{ -1, -1, -1 }));
    EXPECT_EQ(PacketSpace::voxelToChunk(Int3{ -32, -33, -32 }), (Int3{ -1, -2, -1 }));

    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ 3, 3, 3 }), (PacketCoord{ 0, 0, 0 }));
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ 4, 4, 4 }), (PacketCoord{ 1, 1, 1 }));
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ -1, -1, -1 }), (PacketCoord{ -1, -1, -1 }));
    EXPECT_EQ(PacketSpace::chunkToPacket(Int3{ -4, -5, -4 }), (PacketCoord{ -1, -2, -1 }));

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

                ASSERT_EQ(space.worldToChunk(origin), chunk)
                    << "chunk " << cx << "," << cy << "," << cz;

                const Float3 below{ origin.x - 0.001f, origin.y - 0.001f, origin.z - 0.001f };
                const Int3 prev = space.worldToChunk(below);
                ASSERT_EQ(prev.x, cx - 1);
                ASSERT_EQ(prev.y, cy - 1);
                ASSERT_EQ(prev.z, cz - 1);
            }
        }
    }
}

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

    EXPECT_EQ(space.macroIndex(Int3{ -1, 0, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.macroIndex(Int3{ 9, 0, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.macroIndex(Int3{ 0, 6, 0 }), kInvalidPacketIndex);
    EXPECT_EQ(space.macroIndex(Int3{ 0, 0, 7 }), kInvalidPacketIndex);
}

TEST(PacketSpace, MacroIndexMatchesTheEngineConvention) {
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

TEST(PacketSpace, SlotOrderAgreesWithMacroOrder) {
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
    const PacketSpace space = makeRaggedSpace();

    const PacketCoord corner{ 2, 1, 1 };
    EXPECT_EQ(space.chunksInPacket(corner), 1u * 2u * 3u);
    EXPECT_EQ(popcount64(space.validSlotMask(corner)), space.chunksInPacket(corner));

    EXPECT_EQ(space.chunksInPacket(PacketCoord{ 0, 0, 0 }), kChunksPerPacket);

    EXPECT_EQ(space.chunksInPacket(PacketCoord{ 3, 0, 0 }), 0u);
    EXPECT_EQ(space.validSlotMask(PacketCoord{ 3, 0, 0 }), 0ull);

    uint32_t total = 0;
    for (uint32_t i = 0; i < space.packetCount(); ++i)
        total += space.chunksInPacket(space.packetFromIndex(i));
    EXPECT_EQ(total, space.chunkCount());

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

TEST(PacketSpace, PacketBoundsAreClampedToTheWorld) {
    const PacketSpace space = makeRaggedSpace();

    Float3 lo{}, hi{};
    space.packetBoundsWorld(PacketCoord{ 2, 1, 1 }, lo, hi);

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

    Float3 lo{}, hi{};
    space.packetBoundsWorld(packet, lo, hi);
    const Float3 outside{ hi.x + 75.0f, center.y, center.z };
    EXPECT_NEAR(space.distanceToPacket(packet, outside), 75.0f, 1e-3f);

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

        ASSERT_EQ(std::adjacent_find(got.begin(), got.end()), got.end());
    }
}

TEST(PacketSpace, RadiusQueryCostsTheAnswerAndNotTheWorld) {
    const PacketSpace space = makeShippingSpace();

    std::vector<uint32_t> out;
    space.collectPacketsInRadius(Float3{ 100000.0f, 0.0f, 0.0f }, 50.0f, out);
    EXPECT_TRUE(out.empty());

    space.collectPacketsInRadius(Float3{ 0, 0, 0 }, 100000.0f, out);
    EXPECT_EQ(out.size(), space.packetCount());
}

TEST(PacketState, TheFullWaterfallIsLegalInBothDirections) {
    EXPECT_TRUE(isLegalTransition(PacketState::Unloaded,        PacketState::LoadingFromDisk));
    EXPECT_TRUE(isLegalTransition(PacketState::LoadingFromDisk, PacketState::InRam));
    EXPECT_TRUE(isLegalTransition(PacketState::InRam,           PacketState::UploadingToVram));
    EXPECT_TRUE(isLegalTransition(PacketState::UploadingToVram, PacketState::InVram));

    EXPECT_TRUE(isLegalTransition(PacketState::InVram,        PacketState::EvictingToRam));
    EXPECT_TRUE(isLegalTransition(PacketState::EvictingToRam, PacketState::InRam));
    EXPECT_TRUE(isLegalTransition(PacketState::InRam,         PacketState::WritingToDisk));
    EXPECT_TRUE(isLegalTransition(PacketState::WritingToDisk, PacketState::Unloaded));

    EXPECT_TRUE(isLegalTransition(PacketState::InVram, PacketState::InRam));
    EXPECT_TRUE(isLegalTransition(PacketState::InRam,  PacketState::Unloaded));
}

TEST(PacketState, TiersCannotBeSkipped) {
    EXPECT_FALSE(isLegalTransition(PacketState::Unloaded, PacketState::InRam));
    EXPECT_FALSE(isLegalTransition(PacketState::Unloaded, PacketState::InVram));
    EXPECT_FALSE(isLegalTransition(PacketState::InRam,    PacketState::InVram));
    EXPECT_FALSE(isLegalTransition(PacketState::InVram,   PacketState::Unloaded));
    EXPECT_FALSE(isLegalTransition(PacketState::InVram,   PacketState::WritingToDisk));

    EXPECT_TRUE(isLegalTransition(PacketState::Failed, PacketState::Unloaded));
    EXPECT_FALSE(isLegalTransition(PacketState::Failed, PacketState::InRam));
    EXPECT_FALSE(isLegalTransition(PacketState::Failed, PacketState::LoadingFromDisk));
    EXPECT_FALSE(isLegalTransition(PacketState::Failed, PacketState::InVram));
}

TEST(PacketState, InFlightStatesAreCancellableToWhereTheirDataStillIs) {
    EXPECT_TRUE(isLegalTransition(PacketState::LoadingFromDisk, PacketState::Unloaded));

    EXPECT_TRUE(isLegalTransition(PacketState::UploadingToVram, PacketState::InRam));
    EXPECT_FALSE(isLegalTransition(PacketState::UploadingToVram, PacketState::Unloaded));

    EXPECT_FALSE(isLegalTransition(PacketState::EvictingToRam, PacketState::Unloaded));
    EXPECT_FALSE(isLegalTransition(PacketState::EvictingToRam, PacketState::InVram));

    EXPECT_FALSE(isLegalTransition(PacketState::WritingToDisk, PacketState::InRam));
}

TEST(PacketState, SelfTransitionsAreAlwaysLegal) {
    for (uint8_t i = 0; i < static_cast<uint8_t>(PacketState::Count); ++i) {
        const auto s = static_cast<PacketState>(i);
        EXPECT_TRUE(isLegalTransition(s, s)) << toString(s);
    }
}

TEST(PacketState, ResidencyPredicatesCoverEveryTransferSource) {
    EXPECT_TRUE(hasRamResidency(PacketState::InRam));
    EXPECT_TRUE(hasRamResidency(PacketState::UploadingToVram));
    EXPECT_TRUE(hasRamResidency(PacketState::WritingToDisk));
    EXPECT_FALSE(hasRamResidency(PacketState::EvictingToRam));
    EXPECT_FALSE(hasRamResidency(PacketState::LoadingFromDisk));
    EXPECT_FALSE(hasRamResidency(PacketState::Unloaded));
    EXPECT_FALSE(hasRamResidency(PacketState::InVram));

    EXPECT_TRUE(hasVramResidency(PacketState::InVram));
    EXPECT_TRUE(hasVramResidency(PacketState::EvictingToRam));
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

    EXPECT_EQ(decodePacketBlob(blob.data(), blob.size() - 4, header, offset), BlobStatus::SizeMismatch);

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

    packet.diskGeneration = packet.generation;
    EXPECT_FALSE(packet.dirty());

    packet.generation = 2;
    EXPECT_TRUE(packet.dirty());
}

namespace {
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

    std::vector<uint8_t> makeContainerFor(uint64_t occupancy, uint32_t trailingBytes = 64) {
        return makeContainer(compute::voxelOccupancyCount(occupancy), trailingBytes, occupancy);
    }

    std::array<uint32_t, kChunksPerPacket> noPages() {
        std::array<uint32_t, kChunksPerPacket> pages{};
        pages.fill(kNoPage);
        return pages;
    }

}

class PacketDecodePlanTest : public ::testing::Test {};

TEST_F(PacketDecodePlanTest, ContainerOrderIsRankAmongSetBitsNotSlotNumber) {
    const uint64_t occupancy = (1ull << 3) | (1ull << 17) | (1ull << 40) | (1ull << 63);

    std::vector<uint32_t> slots;
    packetSlotsInContainerOrder(occupancy, slots);
    ASSERT_EQ(slots.size(), 4u);
    EXPECT_EQ(slots[0],  3u);
    EXPECT_EQ(slots[1], 17u);
    EXPECT_EQ(slots[2], 40u);
    EXPECT_EQ(slots[3], 63u);

    auto pages = noPages();
    pages[3]  = 900;
    pages[17] = 12;
    pages[40] = 0;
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

TEST_F(PacketDecodePlanTest, EmptyOccupancyPlansNothing) {
    const std::vector<uint8_t> container = makeContainerFor(0ull);
    const auto pages = noPages();
    std::vector<uint32_t> plan;

    EXPECT_EQ(buildPacketDecodePlan(0ull, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::Ok);
    EXPECT_TRUE(plan.empty());
}

TEST_F(PacketDecodePlanTest, RejectsAContainerThatDisagreesWithTheOccupancy) {
    const uint64_t occupancy = (1ull << 1) | (1ull << 2) | (1ull << 9);

    const std::vector<uint8_t> container = makeContainer(2,  64, occupancy);

    auto pages = noPages();
    pages[1] = 4; pages[2] = 5; pages[9] = 6;

    std::vector<uint32_t> plan;
    EXPECT_EQ(buildPacketDecodePlan(occupancy, container.data(), container.size(),
                                    pages.data(), plan),
              DecodePlanStatus::ChunkCountMismatch);
    EXPECT_TRUE(plan.empty());
}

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

TEST_F(PacketDecodePlanTest, DistinguishesEveryRejectionReason) {
    const uint64_t occupancy = (1ull << 0) | (1ull << 5);
    auto pages = noPages();
    pages[0] = 11; pages[5] = 12;
    std::vector<uint32_t> plan;

    EXPECT_EQ(buildPacketDecodePlan(occupancy, nullptr, 0, pages.data(), plan),
              DecodePlanStatus::PayloadTooShort);
    const std::vector<uint8_t> runt(8, 0);
    EXPECT_EQ(buildPacketDecodePlan(occupancy, runt.data(), runt.size(), pages.data(), plan),
              DecodePlanStatus::PayloadTooShort);

    {
        std::vector<uint8_t> bad = makeContainerFor(occupancy);
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->reserved[0] = 0xDEADBEEFu;
        EXPECT_EQ(buildPacketDecodePlan(occupancy, bad.data(), bad.size(), pages.data(), plan),
                  DecodePlanStatus::BadStreamTag);
    }

    {
        std::vector<uint8_t> tiles = makeContainerFor(occupancy);
        reinterpret_cast<compute::VoxelBitstreamHeader*>(tiles.data())->reserved[0] =
            compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_UINT4_TILE);
        EXPECT_EQ(buildPacketDecodePlan(occupancy, tiles.data(), tiles.size(),
                                        pages.data(), plan),
                  DecodePlanStatus::BadStreamTag);
    }

    {
        std::vector<uint8_t> cut = makeContainerFor(occupancy);
        cut.resize(compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize);
        EXPECT_EQ(buildPacketDecodePlan(occupancy, cut.data(), cut.size(), pages.data(), plan),
                  DecodePlanStatus::PayloadTooShort);
    }

    {
        std::vector<uint8_t> bad = makeContainerFor(occupancy);
        auto* toc = reinterpret_cast<compute::VoxelChunkTOCEntry*>(
            bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[1].dataOffset = static_cast<uint32_t>(bad.size()) + 1;
        EXPECT_EQ(buildPacketDecodePlan(occupancy, bad.data(), bad.size(), pages.data(), plan),
                  DecodePlanStatus::TocOutOfRange);
    }

    {
        const std::vector<uint8_t> ok = makeContainerFor(occupancy);
        auto missing = noPages();
        missing[0] = 11;
        EXPECT_EQ(buildPacketDecodePlan(occupancy, ok.data(), ok.size(), missing.data(), plan),
                  DecodePlanStatus::UnresolvedPage);
        EXPECT_TRUE(plan.empty()) << "A refused plan must not leave a partial one behind.";
    }
}
