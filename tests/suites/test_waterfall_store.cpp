#include <gtest/gtest.h>

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetContainer.h"
#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetStore.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/streaming/waterfallBitstreamStore.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace compute::streaming;

namespace {
    class TempDir {
    public:
        TempDir() {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            m_path = std::filesystem::temp_directory_path()
                   / ("vstore_test_" + std::to_string(static_cast<unsigned long long>(stamp)));
            std::filesystem::create_directories(m_path);
        }
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
        }
        std::string str() const { return m_path.string(); }

    private:
        std::filesystem::path m_path;
    };

    std::vector<uint8_t> makePagerContainer(uint8_t tag, uint16_t seeds = 5,
                                            uint16_t payloads = 9, uint32_t volumes = 1) {
        std::vector<uint8_t> block(containerBlockBytes(seeds, payloads, volumes));
        for (size_t i = 0; i < block.size(); ++i) {
            block[i] = static_cast<uint8_t>(tag + (i % 251));
        }

        ContainerChunkView view;
        view.slot         = 0;
        view.seedCount    = seeds;
        view.payloadCount = payloads;
        view.volumeCount  = volumes;
        view.volumeOffset = static_cast<uint32_t>(seeds) * 2u + static_cast<uint32_t>(payloads) * 2u;
        view.bytes        = block.size();
        view.data         = block.data();

        std::vector<uint8_t> out;
        EXPECT_EQ(buildContainer({ view }, out), ContainerStatus::Ok);
        return out;
    }

    struct LoneChunk {
        uint32_t slot = 0;
        std::vector<uint8_t> block;
    };

    LoneChunk loneChunkOf(const std::vector<uint8_t>& container) {
        std::vector<ContainerChunkView> views;
        EXPECT_EQ(readContainer(container.data(), container.size(), views), ContainerStatus::Ok);
        EXPECT_EQ(views.size(), size_t{ 1 });

        LoneChunk out;
        if (views.size() == 1) {
            out.slot = views[0].slot;
            out.block.assign(views[0].data, views[0].data + views[0].bytes);
        }
        return out;
    }

    class WaterfallStoreTest : public ::testing::Test {
    protected:
        TempDir dir;
        FilePacketStore    disk;
        PacketIoThreadPool io;
        RamStagingCache    ram;
        PacketSpace        space;
        WaterfallBitstreamStore store;

        void SetUp() override {
            WorldBounds bounds{};
            bounds.min = Float3{ -2048.0f, -160.0f, -2048.0f };
            bounds.max = Float3{  2048.0f,  160.0f,  2048.0f };
            ASSERT_TRUE(space.initialize(128, 20, 128, bounds));

            ASSERT_TRUE(disk.open(dir.str()));
            ASSERT_TRUE(io.start(&disk, 2));

            RamCacheConfig cacheConfig;
            cacheConfig.policy = EvictionPolicy::LeastRecentlyUsed;
            ASSERT_TRUE(ram.initialize(&io, cacheConfig));

            ASSERT_TRUE(store.initialize(&ram, space));
        }

        void TearDown() override {
            store.shutdown();
            ram.shutdown();
            io.stop();
            disk.close();
        }

        uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) const {
            return space.macroIndex(Int3{ cx, cy, cz });
        }

        void placeOf(int32_t cx, int32_t cy, int32_t cz,
                     uint32_t& outPacket, uint32_t& outSlot) const {
            const Int3 chunk{ cx, cy, cz };
            const PacketCoord coord = PacketSpace::chunkToPacket(chunk);
            outPacket = space.packetIndex(coord);
            outSlot   = PacketSpace::chunkSlotInPacket(coord, chunk);
        }
    };

    TEST_F(WaterfallStoreTest, AStoredChunkComesBackAsItsOwnContainer) {
        const std::vector<uint8_t> encoded = makePagerContainer(0x30);
        const LoneChunk original = loneChunkOf(encoded);
        ASSERT_EQ(original.slot, 0u) << "the fixture is not producing what the pager produces";

        const uint32_t macro = macroOf(9, 3, 5);
        store.put(macro, encoded.data(), encoded.size());

        ASSERT_TRUE(store.has(macro));

        const std::vector<uint8_t>* back = store.get(macro);
        ASSERT_NE(back, nullptr);

        const LoneChunk returned = loneChunkOf(*back);
        EXPECT_EQ(returned.block.size(), original.block.size());
        EXPECT_EQ(std::memcmp(returned.block.data(), original.block.data(), original.block.size()), 0)
            << "the bytes that came back are not the bytes that went in";
    }

    TEST_F(WaterfallStoreTest, AChunkIsStoredInItsOwnPacketSlot) {
        const uint32_t macro = macroOf(9, 3, 5);

        uint32_t packetIndex = 0, slot = 0;
        placeOf(9, 3, 5, packetIndex, slot);
        ASSERT_NE(slot, 0u) << "pick a chunk that is not its packet's first, or this proves nothing";

        const std::vector<uint8_t> encoded = makePagerContainer(0x30);
        store.put(macro, encoded.data(), encoded.size());

        const std::vector<uint8_t>* payload = ram.peek(packetIndex);
        ASSERT_NE(payload, nullptr);
        EXPECT_EQ(containerOccupancy(payload->data(), payload->size()), (1ull << slot))
            << "the packet declares the wrong slot for this chunk";

        const std::vector<uint8_t>* back = store.get(macro);
        ASSERT_NE(back, nullptr);
        EXPECT_EQ(loneChunkOf(*back).slot, slot);
    }

    TEST_F(WaterfallStoreTest, EverySlotOfAPacketAccumulatesWithoutDisturbingTheOthers) {
        std::map<uint32_t, LoneChunk> expected;

        uint32_t firstPacket = kInvalidPacketIndex;

        for (int32_t cy = 0; cy < 4; ++cy) {
            for (int32_t cz = 0; cz < 4; ++cz) {
                for (int32_t cx = 0; cx < 4; ++cx) {
                    const uint32_t macro = macroOf(cx, cy, cz);

                    uint32_t packetIndex = 0, slot = 0;
                    placeOf(cx, cy, cz, packetIndex, slot);
                    if (firstPacket == kInvalidPacketIndex) firstPacket = packetIndex;
                    ASSERT_EQ(packetIndex, firstPacket) << "the fixture straddled two packets";

                    const std::vector<uint8_t> encoded = makePagerContainer(
                        static_cast<uint8_t>(slot + 1),
                        static_cast<uint16_t>(1 + slot % 7),
                        static_cast<uint16_t>(3 + slot % 11),
                        slot % 3);

                    LoneChunk went = loneChunkOf(encoded);
                    went.slot = slot;
                    expected[macro] = went;

                    store.put(macro, encoded.data(), encoded.size());

                    for (const auto& [earlierMacro, earlier] : expected) {
                        const std::vector<uint8_t>* back = store.get(earlierMacro);
                        ASSERT_NE(back, nullptr) << "chunk " << earlierMacro << " went missing after "
                                                 << expected.size() << " insertions";

                        const LoneChunk got = loneChunkOf(*back);
                        ASSERT_EQ(got.slot, earlier.slot);
                        ASSERT_EQ(got.block.size(), earlier.block.size());
                        ASSERT_EQ(std::memcmp(got.block.data(), earlier.block.data(),
                                              earlier.block.size()), 0)
                            << "slot " << earlier.slot << " was overwritten by a later splice";
                    }
                }
            }
        }

        const WaterfallStoreStats stats = store.stats();
        EXPECT_EQ(stats.packetsHeld, 1u) << "64 chunks should be ONE packet -- that is the whole point";
        EXPECT_EQ(stats.chunksHeld, 64u);
        EXPECT_EQ(stats.lostPackets, 0ull);

        const std::vector<uint8_t>* payload = ram.peek(firstPacket);
        ASSERT_NE(payload, nullptr);
        EXPECT_EQ(containerOccupancy(payload->data(), payload->size()), ~0ull)
            << "a full packet must declare all 64 slots";
    }

    TEST_F(WaterfallStoreTest, ReStoringAChunkReplacesOnlyThatChunk) {
        const uint32_t keep    = macroOf(1, 0, 0);
        const uint32_t rewrite = macroOf(2, 0, 0);

        const std::vector<uint8_t> keepBytes = makePagerContainer(0x11);
        const std::vector<uint8_t> firstPass = makePagerContainer(0x22);
        const std::vector<uint8_t> secondPass = makePagerContainer(0x99, 8, 4, 2);

        store.put(keep,    keepBytes.data(),  keepBytes.size());
        store.put(rewrite, firstPass.data(),  firstPass.size());
        store.put(rewrite, secondPass.data(), secondPass.size());

        const LoneChunk wantKeep    = loneChunkOf(keepBytes);
        const LoneChunk wantRewrite = loneChunkOf(secondPass);

        const std::vector<uint8_t>* gotKeep = store.get(keep);
        ASSERT_NE(gotKeep, nullptr);
        EXPECT_EQ(loneChunkOf(*gotKeep).block, wantKeep.block)
            << "the neighbour was rewritten by an unrelated re-encode";

        const std::vector<uint8_t>* gotRewrite = store.get(rewrite);
        ASSERT_NE(gotRewrite, nullptr);
        EXPECT_EQ(loneChunkOf(*gotRewrite).block, wantRewrite.block)
            << "the second encode did not win";

        EXPECT_EQ(store.stats().chunksHeld, 2u) << "a replaced chunk was counted twice";
    }

    TEST_F(WaterfallStoreTest, AnUnwrittenChunkIsAbsentRatherThanEmpty) {
        const uint32_t written   = macroOf(1, 0, 0);
        const uint32_t unwritten = macroOf(2, 0, 0);

        const std::vector<uint8_t> encoded = makePagerContainer(0x55);
        store.put(written, encoded.data(), encoded.size());

        EXPECT_TRUE(store.has(written));
        EXPECT_FALSE(store.has(unwritten));
        EXPECT_EQ(store.get(unwritten), nullptr)
            << "a chunk of the packet that was never encoded came back as bytes";

        EXPECT_EQ(store.stats().extractFailures, 0ull)
            << "asking for a chunk that was never stored is not an error";
    }

    TEST_F(WaterfallStoreTest, AChunkOutsideTheWorldIsRefusedRatherThanStored) {
        const uint32_t past = space.chunkCount() + 17u;

        const std::vector<uint8_t> encoded = makePagerContainer(0x77);
        store.put(past, encoded.data(), encoded.size());

        EXPECT_FALSE(store.has(past));
        EXPECT_EQ(store.get(past), nullptr);
        EXPECT_EQ(store.stats().packetsHeld, 0u);
        EXPECT_EQ(store.stats().spliceFailures, 1ull);
    }

    TEST_F(WaterfallStoreTest, TheBudgetPassCannotEvictAChunkTheStoreHolds) {
        const uint32_t macro = macroOf(5, 1, 7);

        const std::vector<uint8_t> encoded = makePagerContainer(0xA0, 40, 60, 8);
        store.put(macro, encoded.data(), encoded.size());

        const LoneChunk want = loneChunkOf(encoded);

        RamCacheConfig tight = ram.config();
        tight.budgetBytes = 16;
        ram.setConfig(tight);

        for (uint64_t tick = 1; tick <= 8; ++tick) ram.update(tick);

        EXPECT_TRUE(ram.isPinned(store.heldPackets().front()));

        const std::vector<uint8_t>* back = store.get(macro);
        ASSERT_NE(back, nullptr) << "the user's density was evicted and reads as never authored";
        EXPECT_EQ(loneChunkOf(*back).block, want.block);

        EXPECT_EQ(store.stats().lostPackets, 0ull);
        EXPECT_GT(ram.stats().bytesResident, size_t{ 0 });
    }

    TEST_F(WaterfallStoreTest, ClearGivesEveryPacketBack) {
        const uint32_t first  = macroOf(1, 0, 0);
        const uint32_t second = macroOf(40, 2, 40);

        uint32_t firstPacket = 0, secondPacket = 0, slot = 0;
        placeOf(1, 0, 0, firstPacket, slot);
        placeOf(40, 2, 40, secondPacket, slot);
        ASSERT_NE(firstPacket, secondPacket);

        const std::vector<uint8_t> a = makePagerContainer(0x01);
        const std::vector<uint8_t> b = makePagerContainer(0x02);
        store.put(first,  a.data(), a.size());
        store.put(second, b.data(), b.size());

        ASSERT_EQ(store.stats().packetsHeld, 2u);

        store.clear();

        EXPECT_EQ(store.stats().packetsHeld, 0u);
        EXPECT_EQ(store.totalBytes(), size_t{ 0 });
        EXPECT_FALSE(ram.isPinned(firstPacket));
        EXPECT_FALSE(ram.isPinned(secondPacket));
        EXPECT_FALSE(store.has(first));

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint64_t tick = 1;
        while (std::chrono::steady_clock::now() < deadline) {
            ram.update(tick++);
            if (ram.stats().residentPackets == 0 && ram.stats().writesInFlight == 0) break;
            std::this_thread::yield();
        }

        EXPECT_EQ(ram.stats().residentPackets, 0u) << "a pin was left behind and stranded a packet";
        EXPECT_EQ(ram.stats().writebacks, 2ull) << "the density left without reaching the disk";
    }

    TEST_F(WaterfallStoreTest, APacketCostsOneHeaderRatherThanSixtyFour) {
        size_t perChunkTotal = 0;

        for (int32_t cy = 0; cy < 4; ++cy) {
            for (int32_t cz = 0; cz < 4; ++cz) {
                for (int32_t cx = 0; cx < 4; ++cx) {
                    const std::vector<uint8_t> encoded = makePagerContainer(
                        static_cast<uint8_t>(cx * 16 + cz * 4 + cy + 1));
                    perChunkTotal += encoded.size();
                    store.put(macroOf(cx, cy, cz), encoded.data(), encoded.size());
                }
            }
        }

        const size_t packed = store.totalBytes();
        ASSERT_GT(packed, size_t{ 0 });

        const size_t saved = 63u * (compute::kVoxelBitstreamHeaderSize);
        EXPECT_EQ(perChunkTotal - packed, saved)
            << "the splice is not folding the per-chunk container overhead away";

        EXPECT_EQ(store.stats().bytes, packed);
    }

}
