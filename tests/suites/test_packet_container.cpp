/**
 * @file test_packet_container.cpp
 * @brief Merging and splitting codec containers by slot, on the host.
 *
 * NO DEVICE. The splice is pure byte manipulation over a header, a table of
 * contents and a run of independent per-chunk blocks -- and it is the piece that
 * finally lets the pager keep encoding one chunk at a time while the waterfall
 * keeps storing whole packets.
 *
 * ── WHY THESE ASSERTIONS AND NOT "IT ROUND TRIPS" ────────────────────────────
 *
 * A splice that pairs the right bytes with the wrong slot produces a container
 * that decodes perfectly, into the wrong cells of the world. There is no fault
 * anywhere: the counts are right, the offsets are in range, every chunk
 * reconstructs. So a round-trip test passes on exactly the bug worth catching.
 *
 * What has to be asserted instead is the CORRESPONDENCE -- that the bytes which
 * came in for slot s are the bytes that come out for slot s -- and the
 * arithmetic that carries it: the occupancy word, the rank-among-set-bits
 * ordering, and every block's offset. Hence the fixture below builds chunks
 * whose contents identify them, and hence the sparse, unsorted, non-prefix
 * occupancies throughout. A prefix mask makes container index and slot number
 * coincide, which is the case that hides everything.
 */

#include <gtest/gtest.h>

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetContainer.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

using namespace compute::streaming;

namespace {

    /// A chunk whose BYTES SAY WHICH CHUNK IT IS. Every byte of the block is
    /// derived from the tag, so a block copied to the wrong place, truncated, or
    /// overlapped with its neighbour is visible in the comparison rather than
    /// only in a length.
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

    /// Everything a container holds, keyed by slot, copied out so it survives
    /// the container being rebuilt underneath it.
    std::map<uint32_t, std::vector<uint8_t>> blocksBySlot(const std::vector<uint8_t>& container) {
        std::vector<ContainerChunkView> views;
        EXPECT_EQ(readContainer(container.data(), container.size(), views), ContainerStatus::Ok);

        std::map<uint32_t, std::vector<uint8_t>> out;
        for (const ContainerChunkView& v : views) {
            out[v.slot].assign(v.data, v.data + v.bytes);
        }
        return out;
    }

} // namespace

class PacketContainerTest : public ::testing::Test {};

// ===========================================================================
// THE RAW FORMAT, WHICH IS THE CODEC BYPASS
//
// A raw container is the same header, the same TOC and the same block-length
// arithmetic; only the meaning of a block's bytes differs. That is what lets
// the store, the splice and the `.voxel` sidecar carry it unchanged -- and it
// is also what makes the one thing that CAN go wrong go wrong silently: a
// container that ends up labelled with the format it is not decodes into
// plausible garbage in the right cells, which is indistinguishable on screen
// from the LOD-mixing artefact the bypass exists to rule out.
//
// So every operation that rebuilds a container is asserted to preserve the
// label, and mixing the two in one container is asserted to be refused.
// ===========================================================================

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
    // ⚠️ THE ONE THAT MATTERS. buildContainer() is the single emitter, so if it
    // labelled every container it produced with the default, a raw sector would
    // come out of the very first merge -- or extract, or erase -- claiming to be
    // CA, and the decoder would run the wrong reconstruction over the right
    // bytes for the rest of the session.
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
    // A container is decoded ONE way for all its slots. Splicing raw blocks into
    // a CA container produces bytes that parse, merge, persist and reconstruct
    // into the wrong densities for exactly the slots that came from the other
    // side -- a hole or a wall in some cells and not others, which reads as a
    // codec bug in a cell that has nothing wrong with it.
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

    // An empty base is not a format, so a first put still lands either way.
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

    // And a tile-format stream is not a container: its trailing TOC word means
    // something else, so reading it here would produce a plausible block length.
    std::vector<uint8_t> ca;
    ASSERT_EQ(buildContainer({ makeChunk(0, 2, 6, 0, a, 0x91) }, ca), ContainerStatus::Ok);
    reinterpret_cast<compute::VoxelBitstreamHeader*>(ca.data())->reserved[0] =
        compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_UINT4_TILE);

    std::vector<ContainerChunkView> views;
    EXPECT_EQ(readContainer(ca.data(), ca.size(), views), ContainerStatus::BadStreamTag);
    EXPECT_EQ(containerFormat(ca.data(), ca.size()), 0u);
    EXPECT_EQ(containerOccupancy(ca.data(), ca.size()), 0ull);
}

// ===========================================================================
// BUILD AND READ
// ===========================================================================

TEST_F(PacketContainerTest, ABuiltContainerReadsBackChunkForChunk) {
    std::vector<uint8_t> s0, s1, s2;
    // Deliberately handed to the builder OUT of slot order: the emitter has to
    // sort, because container index must be the rank among set bits.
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

    // Ascending slot order, whatever order they went in.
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

// A chunk that encoded to nothing -- all air -- is not a malformed chunk. It
// still occupies its slot, and a container that dropped it would disagree with
// the packet index that says the slot is there.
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

// ===========================================================================
// THE MERGE -- the operation the pager's store is built from
// ===========================================================================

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

    // THE CLAIM THAT MATTERS. A chunk not being replaced comes through
    // bit-identical, however many times its packet is rewritten around it --
    // no decode, no re-encode, no drift.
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

    // Same slot, DIFFERENT SIZE as well as different bytes: a splice that kept
    // the old length would produce a container whose later offsets are all
    // wrong, and one that kept the old bytes would silently lose the edit.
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

// The first edit in a region: there is no packet container yet, and that is an
// ordinary path rather than an error.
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

// Sixty-four merges, one chunk at a time -- what a session of sculpting across
// a whole packet actually does to its container. Every earlier chunk has to
// survive every later splice.
TEST_F(PacketContainerTest, SixtyFourSingleChunkMergesFillAPacketWithoutDisturbingEachOther) {
    std::vector<uint8_t> packet;   // starts empty
    std::map<uint32_t, std::vector<uint8_t>> expected;

    for (uint32_t i = 0; i < kChunksPerPacket; ++i) {
        // A scattered order, so the container is repeatedly rebuilt with new
        // chunks landing in the MIDDLE of it rather than always at the end.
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

        // Checked EVERY iteration, not just at the end: a splice that corrupts
        // one neighbour would otherwise be masked by a later splice that
        // rewrote it, and the failure would name the wrong merge.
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

// ===========================================================================
// EXTRACT AND REMOVE
// ===========================================================================

TEST_F(PacketContainerTest, ExtractingASlotKeepsItsOriginalSlotNumber) {
    std::vector<uint8_t> s0, s1;
    std::vector<uint8_t> packet;
    ASSERT_EQ(buildContainer({ makeChunk(6,  2, 5, 0, s0, 0x20),
                               makeChunk(51, 4, 9, 1, s1, 0x90) }, packet),
              ContainerStatus::Ok);

    std::vector<uint8_t> one;
    ASSERT_EQ(extractChunk(packet.data(), packet.size(), 51, one), ContainerStatus::Ok);

    // NOT renumbered to slot 0. The occupancy word is the only thing saying
    // where these bytes belong, and a decode of this container has to land in
    // slot 51's page.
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

// ===========================================================================
// WHAT IT REFUSES
//
// Every one of these would otherwise be read past the end of a buffer, on the
// host or on the device. This is the only layer that can check them: on the
// device a dataOffset is a pointer add with nothing to compare against.
// ===========================================================================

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

    // Checked BEFORE the counts, so bytes that are not a container at all
    // cannot size a TOC walk.
    {
        std::vector<uint8_t> bad = good;
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->reserved[0] = 0xDEADBEEFu;
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BadStreamTag);
    }

    // A version-1 stream is not an old container, it is a DIFFERENT LAYOUT --
    // its header was 16 bytes, so every offset in it is eight bytes from where
    // this reader looks.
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

    // Truncated inside its own TOC: the count is plausible, the entries are not
    // all there.
    {
        std::vector<uint8_t> cut = good;
        cut.resize(compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize);
        EXPECT_EQ(readContainer(cut.data(), cut.size(), views), ContainerStatus::TooShort);
    }

    // A block pointing past the end. The decoder would follow it into whatever
    // the allocator handed out next.
    {
        std::vector<uint8_t> bad = good;
        auto* toc = reinterpret_cast<uint32_t*>(bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[3] = static_cast<uint32_t>(bad.size());   // dataOffset at the very end
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BlockOutOfRange);
    }

    // ...and one whose offset is in range but whose LENGTH runs off the end.
    // Computed in size_t on purpose: as a 32-bit add this pair wraps to
    // something that looks perfectly reasonable.
    {
        std::vector<uint8_t> bad = good;
        auto* toc = reinterpret_cast<uint32_t*>(bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[3] = 0xFFFFFFF0u;
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BlockOutOfRange);
    }

    // A volume section claiming to live outside its own block.
    {
        std::vector<uint8_t> bad = good;
        auto* toc = reinterpret_cast<uint32_t*>(bad.data() + compute::kVoxelBitstreamHeaderSize);
        toc[2] = 0xFFFF0000u;   // volume offset
        EXPECT_EQ(readContainer(bad.data(), bad.size(), views), ContainerStatus::BlockOutOfRange);
    }

    // And damage propagates rather than being spliced around: merging from a
    // broken container must not produce a plausible-looking result.
    {
        std::vector<uint8_t> bad = good;
        reinterpret_cast<compute::VoxelBitstreamHeader*>(bad.data())->reserved[0] = 0u;
        std::vector<uint8_t> merged;
        EXPECT_EQ(mergeContainers(bad.data(), bad.size(), good.data(), good.size(), merged),
                  ContainerStatus::BadStreamTag);
        EXPECT_TRUE(merged.empty());
    }
}
