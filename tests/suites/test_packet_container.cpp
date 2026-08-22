#include <gtest/gtest.h>

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetContainer.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

using namespace compute::streaming;

namespace {
    ContainerChunkView makeChunk(uint32_t slot, uint16_t seeds, uint16_t payloads,
                                 uint32_t volumes, std::vector<uint8_t>& storage,
                                 uint8_t tag) {
        ContainerChunkView c;
        c.slot         = slot;
        c.seedCount    = seeds;
        c.payloadCount = payloads;
        c.volumeCount  = volumes;
        c.volumeOffset = static_cast<uint32_t>(seeds) * 2u + static_cast<uint32_t>(payloads) * 2u;
        c.bytes        = containerBlockBytes(seeds, payloads, volumes);

        storage.assign(c.bytes, 0);
        for (size_t i = 0; i < storage.size(); ++i) {
            storage[i] = static_cast<uint8_t>(tag + (i % 251));
        }
        c.data = storage.data();
        return c;
    }

    std::map<uint32_t, std::vector<uint8_t>> blocksBySlot(const std::vector<uint8_t>& container) {
        std::vector<ContainerChunkView> views;
        EXPECT_EQ(readContainer(container.data(), container.size(), views), ContainerStatus::Ok);

        std::map<uint32_t, std::vector<uint8_t>> out;
        for (const ContainerChunkView& v : views) {
            out[v.slot].assign(v.data, v.data + v.bytes);
        }
        return out;
    }

}

class PacketContainerTest : public ::testing::Test {};

TEST_F(PacketContainerTest, ARawContainerRoundTripsAndKeepsItsLabel) {
    std::vector<uint8_t> a, b;
    const std::vector<ContainerChunkView> chunks{
        makeChunk(5,  0, 8, 0, a, 0x11),
        makeChunk(40, 0, 8, 0, b, 0x22),
    };

    std::vector<uint8_t> container;
    ASSERT_EQ(buildContainer(chunks, container, compute::VOXEL_FORMAT_RAW),
              ContainerStatus::Ok);

    EXPECT_EQ(containerFormat(container.data(), container.size()), compute::VOXEL_FORMAT_RAW);
    EXPECT_EQ(containerOccupancy(container.data(), container.size()),
              (1ull << 5) | (1ull << 40));

    const auto blocks = blocksBySlot(container);
    ASSERT_EQ(blocks.size(), 2u);
    EXPECT_EQ(blocks.at(5),  std::vector<uint8_t>(a.begin(), a.end()));
    EXPECT_EQ(blocks.at(40), std::vector<uint8_t>(b.begin(), b.end()));
}

TEST_F(PacketContainerTest, TheDefaultFormatIsStillCa) {
    std::vector<uint8_t> a;
    const std::vector<ContainerChunkView> chunks{ makeChunk(0, 2, 6, 0, a, 0x33) };

    std::vector<uint8_t> container;
    ASSERT_EQ(buildContainer(chunks, container), ContainerStatus::Ok);
    EXPECT_EQ(containerFormat(container.data(), container.size()), compute::VOXEL_FORMAT_CA);
}

TEST_F(PacketContainerTest, EverySpliceCarriesTheFormatThroughUnchanged) {
    std::vector<uint8_t> a, b, c;
    std::vector<uint8_t> base;
    ASSERT_EQ(buildContainer({ makeChunk(1, 0, 8, 0, a, 0x40),
                               makeChunk(9, 0, 8, 0, b, 0x50) },
                             base, compute::VOXEL_FORMAT_RAW),
              ContainerStatus::Ok);

    std::vector<uint8_t> incoming;
    ASSERT_EQ(buildContainer({ makeChunk(33, 0, 8, 0, c, 0x60) }, incoming,
                             compute::VOXEL_FORMAT_RAW),
              ContainerStatus::Ok);

    std::vector<uint8_t> merged;
    ASSERT_EQ(mergeContainers(base.data(), base.size(), incoming.data(), incoming.size(), merged),
              ContainerStatus::Ok);
    EXPECT_EQ(containerFormat(merged.data(), merged.size()), compute::VOXEL_FORMAT_RAW);

    std::vector<uint8_t> one;
    ASSERT_EQ(extractChunk(merged.data(), merged.size(), 9, one), ContainerStatus::Ok);
    EXPECT_EQ(containerFormat(one.data(), one.size()), compute::VOXEL_FORMAT_RAW);

    std::vector<uint8_t> without;
    ASSERT_EQ(removeChunk(merged.data(), merged.size(), 1, without), ContainerStatus::Ok);
    EXPECT_EQ(containerFormat(without.data(), without.size()), compute::VOXEL_FORMAT_RAW);

    std::vector<uint8_t> retagged;
    ASSERT_EQ(retagSingleChunk(one.data(), one.size(), 62, retagged), ContainerStatus::Ok);
    EXPECT_EQ(containerFormat(retagged.data(), retagged.size()), compute::VOXEL_FORMAT_RAW);
    EXPECT_EQ(containerOccupancy(retagged.data(), retagged.size()), 1ull << 62);
}

TEST_F(PacketContainerTest, MixingTheTwoFormatsInOneContainerIsRefused) {
    std::vector<uint8_t> a, b;
    std::vector<uint8_t> ca;
    ASSERT_EQ(buildContainer({ makeChunk(2, 2, 6, 0, a, 0x70) }, ca), ContainerStatus::Ok);

    std::vector<uint8_t> raw;
    ASSERT_EQ(buildContainer({ makeChunk(7, 0, 8, 0, b, 0x80) }, raw, compute::VOXEL_FORMAT_RAW),
              ContainerStatus::Ok);

    std::vector<uint8_t> merged;
    EXPECT_EQ(mergeContainers(ca.data(), ca.size(), raw.data(), raw.size(), merged),
              ContainerStatus::FormatMismatch);
    EXPECT_EQ(mergeContainers(raw.data(), raw.size(), ca.data(), ca.size(), merged),
              ContainerStatus::FormatMismatch);

    std::vector<uint8_t> fresh;
    ASSERT_EQ(mergeContainers(nullptr, 0, raw.data(), raw.size(), fresh), ContainerStatus::Ok);
    EXPECT_EQ(containerFormat(fresh.data(), fresh.size()), compute::VOXEL_FORMAT_RAW);
}

TEST_F(PacketContainerTest, AFormatThisBuildCannotReadIsNeitherWrittenNorRead) {
    std::vector<uint8_t> a;
    std::vector<uint8_t> out;
    EXPECT_EQ(buildContainer({ makeChunk(0, 2, 6, 0, a, 0x90) }, out,
                             compute::VOXEL_FORMAT_UINT4_TILE),
              ContainerStatus::BadStreamTag);

    std::vector<uint8_t> ca;
    ASSERT_EQ(buildContainer({ makeChunk(0, 2, 6, 0, a, 0x91) }, ca), ContainerStatus::Ok);
    reinterpret_cast<compute::VoxelBitstreamHeader*>(ca.data())->reserved[0] =
        compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_UINT4_TILE);

    std::vector<ContainerChunkView> views;
    EXPECT_EQ(readContainer(ca.data(), ca.size(), views), ContainerStatus::BadStreamTag);
    EXPECT_EQ(containerFormat(ca.data(), ca.size()), 0u);
    EXPECT_EQ(containerOccupancy(ca.data(), ca.size()), 0ull);
}

TEST_F(PacketContainerTest, ABuiltContainerReadsBackChunkForChunk) {
    std::vector<uint8_t> s0, s1, s2;

    const std::vector<ContainerChunkView> chunks = {
        makeChunk(40, 3, 11, 1, s0, 0x10),
        makeChunk(2,  7,  5, 0, s1, 0x40),
        makeChunk(17, 0,  9, 2, s2, 0x80),
    };

    std::vector<uint8_t> container;
    ASSERT_EQ(buildContainer(chunks, container), ContainerStatus::Ok);

    const auto* header = reinterpret_cast<const compute::VoxelBitstreamHeader*>(container.data());
    EXPECT_EQ(header->chunkCount, 3u);
    EXPECT_EQ(compute::packetOccupancy(*header),
              (1ull << 2) | (1ull << 17) | (1ull << 40));
    EXPECT_EQ(header->totalSizeBytes, container.size());

    std::vector<ContainerChunkView> views;
    ASSERT_EQ(readContainer(container.data(), container.size(), views), ContainerStatus::Ok);
    ASSERT_EQ(views.size(), 3u);

    EXPECT_EQ(views[0].slot,  2u);
    EXPECT_EQ(views[1].slot, 17u);
    EXPECT_EQ(views[2].slot, 40u);

    for (const ContainerChunkView& want : chunks) {
        const auto it = std::find_if(views.begin(), views.end(),
                                     [&](const ContainerChunkView& v) { return v.slot == want.slot; });
        ASSERT_NE(it, views.end());
        EXPECT_EQ(it->seedCount,    want.seedCount);
        EXPECT_EQ(it->payloadCount, want.payloadCount);
        EXPECT_EQ(it->volumeCount,  want.volumeCount);
        EXPECT_EQ(it->bytes,        want.bytes);
        EXPECT_EQ(std::memcmp(it->data, want.data, want.bytes), 0)
            << "slot " << want.slot << " came back as some other chunk's bytes";
    }
}

TEST_F(PacketContainerTest, AnEmptyContainerIsLegalAndDeclaresNothing) {
    std::vector<uint8_t> container;
    ASSERT_EQ(buildContainer({}, container), ContainerStatus::Ok);

    EXPECT_EQ(container.size(), compute::kVoxelBitstreamHeaderSize);
    EXPECT_EQ(containerOccupancy(container.data(), container.size()), 0ull);

    std::vector<ContainerChunkView> views;
    EXPECT_EQ(readContainer(container.data(), container.size(), views), ContainerStatus::Ok);
    EXPECT_TRUE(views.empty());
}

TEST_F(PacketContainerTest, AZeroLengthBlockKeepsItsSlot) {
    std::vector<uint8_t> s0, s1;
    const std::vector<ContainerChunkView> chunks = {
        makeChunk(5, 0, 0, 0, s0, 0x00),
        makeChunk(9, 2, 3, 0, s1, 0x30),
    };
    ASSERT_EQ(chunks[0].bytes, 0u);

    std::vector<uint8_t> container;
    ASSERT_EQ(buildContainer(chunks, container), ContainerStatus::Ok);
    EXPECT_EQ(containerOccupancy(container.data(), container.size()),
              (1ull << 5) | (1ull << 9));

    std::vector<ContainerChunkView> views;
    ASSERT_EQ(readContainer(container.data(), container.size(), views), ContainerStatus::Ok);
    ASSERT_EQ(views.size(), 2u);
    EXPECT_EQ(views[0].slot, 5u);
    EXPECT_EQ(views[0].bytes, 0u);
}

TEST_F(PacketContainerTest, ADuplicateSlotIsRefusedRatherThanResolved) {
    std::vector<uint8_t> s0, s1;
    const std::vector<ContainerChunkView> chunks = {
        makeChunk(7, 1, 1, 0, s0, 0x11),
        makeChunk(7, 2, 2, 0, s1, 0x22),
    };

    std::vector<uint8_t> container;
    EXPECT_EQ(buildContainer(chunks, container), ContainerStatus::CountMismatch)
        << "two payloads claiming one cell of the world must not be resolved by luck";
}

TEST_F(PacketContainerTest, ASlotPastTheOccupancyWordIsRefused) {
    std::vector<uint8_t> s0;
    const std::vector<ContainerChunkView> chunks = { makeChunk(64, 1, 1, 0, s0, 0x55) };

    std::vector<uint8_t> container;
    EXPECT_EQ(buildContainer(chunks, container), ContainerStatus::SlotOutOfRange);
}

TEST_F(PacketContainerTest, MergingAddsASlotAndLeavesTheOthersByteIdentical) {
    std::vector<uint8_t> s0, s1, s2;
    std::vector<uint8_t> base;
    ASSERT_EQ(buildContainer({ makeChunk(3, 4, 12, 1, s0, 0x10),
                               makeChunk(40, 2,  6, 0, s1, 0x60) }, base),
              ContainerStatus::Ok);
    const auto before = blocksBySlot(base);

    std::vector<uint8_t> incoming;
    ASSERT_EQ(buildContainer({ makeChunk(17, 5, 8, 2, s2, 0xA0) }, incoming),
              ContainerStatus::Ok);

    std::vector<uint8_t> merged;
    ASSERT_EQ(mergeContainers(base.data(), base.size(),
                              incoming.data(), incoming.size(), merged),
              ContainerStatus::Ok);

    EXPECT_EQ(containerOccupancy(merged.data(), merged.size()),
              (1ull << 3) | (1ull << 17) | (1ull << 40));

    const auto after = blocksBySlot(merged);
    ASSERT_EQ(after.size(), 3u);

    EXPECT_EQ(after.at(3),  before.at(3));
    EXPECT_EQ(after.at(40), before.at(40));
    EXPECT_EQ(after.at(17), blocksBySlot(incoming).at(17));
}

TEST_F(PacketContainerTest, MergingReplacesASharedSlotWithTheIncomingCopy) {
    std::vector<uint8_t> sOld, sKeep, sNew;
    std::vector<uint8_t> base;
    ASSERT_EQ(buildContainer({ makeChunk(17, 3, 9, 0, sOld,  0x10),
                               makeChunk(40, 1, 4, 0, sKeep, 0x50) }, base),
              ContainerStatus::Ok);
    const auto before = blocksBySlot(base);

    std::vector<uint8_t> incoming;
    ASSERT_EQ(buildContainer({ makeChunk(17, 8, 20, 3, sNew, 0xC0) }, incoming),
              ContainerStatus::Ok);

    std::vector<uint8_t> merged;
    ASSERT_EQ(mergeContainers(base.data(), base.size(),
                              incoming.data(), incoming.size(), merged),
              ContainerStatus::Ok);

    const auto after = blocksBySlot(merged);
    ASSERT_EQ(after.size(), 2u);
    EXPECT_EQ(after.at(17), blocksBySlot(incoming).at(17)) << "the newer copy did not win";
    EXPECT_NE(after.at(17), before.at(17));
    EXPECT_EQ(after.at(40), before.at(40)) << "an untouched neighbour moved or changed";
}

TEST_F(PacketContainerTest, MergingIntoNothingProducesTheIncomingContainer) {
    std::vector<uint8_t> s0;
    std::vector<uint8_t> incoming;
    ASSERT_EQ(buildContainer({ makeChunk(31, 6, 7, 1, s0, 0x77) }, incoming),
              ContainerStatus::Ok);

    std::vector<uint8_t> merged;
    ASSERT_EQ(mergeContainers(nullptr, 0, incoming.data(), incoming.size(), merged),
              ContainerStatus::Ok);

    EXPECT_EQ(containerOccupancy(merged.data(), merged.size()), 1ull << 31);
    EXPECT_EQ(blocksBySlot(merged).at(31), blocksBySlot(incoming).at(31));
}

TEST_F(PacketContainerTest, SixtyFourSingleChunkMergesFillAPacketWithoutDisturbingEachOther) {
    std::vector<uint8_t> packet;
    std::map<uint32_t, std::vector<uint8_t>> expected;

    for (uint32_t i = 0; i < kChunksPerPacket; ++i) {
        const uint32_t slot = (i * 37u) % kChunksPerPacket;

        std::vector<uint8_t> storage;
        const ContainerChunkView chunk =
            makeChunk(slot, static_cast<uint16_t>(1 + slot % 5),
                      static_cast<uint16_t>(2 + slot % 13), slot % 3, storage,
                      static_cast<uint8_t>(slot));

        std::vector<uint8_t> incoming;
        ASSERT_EQ(buildContainer({ chunk }, incoming), ContainerStatus::Ok);
        expected[slot].assign(chunk.data, chunk.data + chunk.bytes);

        std::vector<uint8_t> merged;
        ASSERT_EQ(mergeContainers(packet.data(), packet.size(),
                                  incoming.data(), incoming.size(), merged),
                  ContainerStatus::Ok)
            << "merge " << i << " (slot " << slot << ")";
        packet.swap(merged);

        const auto got = blocksBySlot(packet);
        ASSERT_EQ(got.size(), expected.size()) << "after merge " << i;
        for (const auto& [slotKey, bytes] : expected) {
            ASSERT_TRUE(got.count(slotKey) > 0) << "slot " << slotKey << " lost at merge " << i;
            ASSERT_EQ(got.at(slotKey), bytes) << "slot " << slotKey << " damaged at merge " << i;
        }
    }

    EXPECT_EQ(containerOccupancy(packet.data(), packet.size()), ~0ull)
        << "a full packet must declare every slot";
}

TEST_F(PacketContainerTest, ExtractingASlotKeepsItsOriginalSlotNumber) {
    std::vector<uint8_t> s0, s1;
    std::vector<uint8_t> packet;
    ASSERT_EQ(buildContainer({ makeChunk(6,  2, 5, 0, s0, 0x20),
                               makeChunk(51, 4, 9, 1, s1, 0x90) }, packet),
              ContainerStatus::Ok);

    std::vector<uint8_t> one;
    ASSERT_EQ(extractChunk(packet.data(), packet.size(), 51, one), ContainerStatus::Ok);

    EXPECT_EQ(containerOccupancy(one.data(), one.size()), 1ull << 51);
    EXPECT_EQ(blocksBySlot(one).at(51), blocksBySlot(packet).at(51));

    EXPECT_EQ(extractChunk(packet.data(), packet.size(), 7, one), ContainerStatus::NotPresent);
}

TEST_F(PacketContainerTest, RemovingASlotLeavesTheRestIntact) {
    std::vector<uint8_t> s0, s1, s2;
    std::vector<uint8_t> packet;
    ASSERT_EQ(buildContainer({ makeChunk(1,  2, 5, 0, s0, 0x20),
                               makeChunk(33, 4, 9, 1, s1, 0x50),
                               makeChunk(62, 1, 2, 0, s2, 0x90) }, packet),
              ContainerStatus::Ok);
    const auto before = blocksBySlot(packet);

    std::vector<uint8_t> smaller;
    ASSERT_EQ(removeChunk(packet.data(), packet.size(), 33, smaller), ContainerStatus::Ok);

    EXPECT_EQ(containerOccupancy(smaller.data(), smaller.size()), (1ull << 1) | (1ull << 62));
    const auto after = blocksBySlot(smaller);
    ASSERT_EQ(after.size(), 2u);
    EXPECT_EQ(after.at(1),  before.at(1));
    EXPECT_EQ(after.at(62), before.at(62));

    EXPECT_EQ(removeChunk(packet.data(), packet.size(), 20, smaller), ContainerStatus::NotPresent);
}

TEST_F(PacketContainerTest, DistinguishesEveryRejectionReason) {
    std::vector<uint8_t> s0, s1;
    std::vector<uint8_t> good;
    ASSERT_EQ(buildContainer({ makeChunk(4, 3, 6, 1, s0, 0x30),
                               makeChunk(9, 2, 4, 0, s1, 0x70) }, good),
              ContainerStatus::Ok);

    std::vector<ContainerChunkView> views;

    EXPECT_EQ(readContainer(nullptr, 0, views), ContainerStatus::TooShort);
    {
        const std::vector<uint8_t> runt(8, 0);
        EXPECT_EQ(readContainer(runt.data(), runt.size(), views), ContainerStatus::TooShort);
    }

    {
        std::vector<uint8_t> bad = good;
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->reserved[0] = 0xDEADBEEFu;
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BadStreamTag);
    }

    {
        std::vector<uint8_t> old = good;
        reinterpret_cast<compute::VoxelBitstreamHeader*>(old.data())->reserved[0] =
            compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_CA, 1);
        EXPECT_EQ(readContainer(old.data(), old.size(), views), ContainerStatus::BadStreamTag);
    }

    {
        std::vector<uint8_t> bad = good;
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->chunkCount = 3;
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::CountMismatch);
    }

    {
        std::vector<uint8_t> cut = good;
        cut.resize(compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize);
        EXPECT_EQ(readContainer(cut.data(), cut.size(), views), ContainerStatus::TooShort);
    }

    {
        std::vector<uint8_t> bad = good;
        auto* toc = reinterpret_cast<uint32_t*>(bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[3] = static_cast<uint32_t>(bad.size());
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BlockOutOfRange);
    }

    {
        std::vector<uint8_t> bad = good;
        auto* toc = reinterpret_cast<uint32_t*>(bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[3] = 0xFFFFFFF0u;
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BlockOutOfRange);
    }

    {
        std::vector<uint8_t> bad = good;
        auto* toc = reinterpret_cast<uint32_t*>(bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[2] = 0xFFFF0000u;
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BlockOutOfRange);
    }

    {
        std::vector<uint8_t> bad = good;
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->reserved[0] = 0u;
        std::vector<uint8_t> merged;
        EXPECT_EQ(mergeContainers(bad.data(), bad.size(), good.data(), good.size(), merged),
                  ContainerStatus::BadStreamTag);
        EXPECT_TRUE(merged.empty());
    }
}
