#include <gtest/gtest.h>

#include "compute/streaming/packetContainer.h"
#include "compute/streaming/packetSpace.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"

#include <set>
#include <vector>

using namespace compute::svo;

namespace {
    constexpr uint32_t kGridX = 128, kGridY = 20, kGridZ = 128;

}

TEST(SectorSpaceTest, TheGridCeilsSoTheMaximumCornerIsAddressable) {
    SectorSpace space;
    ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));

    EXPECT_EQ(space.sectorGrid().x, 32u);
    EXPECT_EQ(space.sectorGrid().y, 5u);
    EXPECT_EQ(space.sectorGrid().z, 32u);
    EXPECT_EQ(space.sectorCount(), 32u * 5u * 32u);

    SectorSpace odd;
    ASSERT_TRUE(odd.initialize(9, 3, 5));
    EXPECT_EQ(odd.sectorGrid().x, 3u);
    EXPECT_EQ(odd.sectorGrid().y, 1u);
    EXPECT_EQ(odd.sectorGrid().z, 2u);

    const uint32_t lastPage = odd.pageCount() - 1;
    EXPECT_NE(odd.sectorOf(lastPage), kInvalidSector)
        << "the page at the maximum corner belongs to no sector";
}

TEST(SectorSpaceTest, EveryPageMapsToExactlyOneSectorAndSlotAndBack) {
    SectorSpace space;
    ASSERT_TRUE(space.initialize(9, 3, 5));

    for (uint32_t page = 0; page < space.pageCount(); ++page) {
        const uint32_t sector = space.sectorOf(page);
        const uint32_t slot   = space.slotOf(page);

        ASSERT_NE(sector, kInvalidSector) << "page " << page;
        ASSERT_LT(slot, kPagesPerSector)  << "page " << page;
        EXPECT_EQ(space.pageAt(sector, slot), page)
            << "page " << page << " -> sector " << sector << " slot " << slot
            << " -> some other page";
    }

    std::set<uint64_t> seen;
    for (uint32_t page = 0; page < space.pageCount(); ++page) {
        const uint64_t cell = (uint64_t(space.sectorOf(page)) << 8) | space.slotOf(page);
        EXPECT_TRUE(seen.insert(cell).second) << "two pages share a slot; page " << page;
    }
}

TEST(SectorSpaceTest, AnEdgeSectorReportsOnlyTheSlotsThatExist) {
    SectorSpace space;
    ASSERT_TRUE(space.initialize(9, 3, 5));

    for (uint32_t sector = 0; sector < space.sectorCount(); ++sector) {
        const uint64_t mask = space.validSlotMask(sector);
        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            const bool inMask = (mask & (1ull << slot)) != 0;
            const bool real   = space.pageAt(sector, slot) != UINT32_MAX;
            EXPECT_EQ(inMask, real) << "sector " << sector << " slot " << slot;
        }
    }
}

TEST(SectorSpaceTest, AnInvalidSpaceAnswersNoSuchThingRatherThanZero) {
    SectorSpace space;
    EXPECT_FALSE(space.initialize(0, 4, 4));
    EXPECT_FALSE(space.isValid());

    EXPECT_EQ(space.sectorOf(0), kInvalidSector);
    EXPECT_EQ(space.slotOf(0), kInvalidSectorSlot);
    EXPECT_EQ(space.pageAt(0, 0), UINT32_MAX);
    EXPECT_EQ(space.validSlotMask(0), 0ull);
}

TEST(SectorSpaceTest, ASectorKeyIsNeverMistakenForAMacroIndex) {
    EXPECT_TRUE(isSectorKey(makeSectorKey(0, 0)));
    EXPECT_FALSE(isSectorKey(0u));

    for (uint32_t macroIdx : { 0u, 1u, 4102u, 327679u, 1u << 20, (1u << 31) - 1u }) {
        EXPECT_FALSE(isSectorKey(macroIdx)) << "macro index " << macroIdx;
    }

    std::set<uint32_t> keys;
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        for (uint32_t sector = 0; sector < 8; ++sector) {
            const uint32_t key = makeSectorKey(lod, sector);
            ASSERT_NE(key, kInvalidSector);
            EXPECT_EQ(sectorKeyLod(key), lod);
            EXPECT_EQ(sectorKeyIndex(key), sector);
            EXPECT_TRUE(keys.insert(key).second) << "LOD" << lod << " sector " << sector;
        }
    }
}

TEST(SectorSpaceTest, AnOutOfRangeCascadeOrIndexIsRefusedRatherThanWrapped) {
    EXPECT_EQ(makeSectorKey(SVO_MAX_LODS, 0), kInvalidSector);
    EXPECT_EQ(makeSectorKey(0, kMaxSectorsPerCascade), kInvalidSector);

    EXPECT_TRUE(isSectorKey(kInvalidSector));
}

TEST(SectorSpaceTest, EachCascadeIsSectoredOverItsOwnPageGrid) {
    CascadeSectorSpace space;
    ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const SectorSpace* cascade = space.cascade(lod);
        ASSERT_NE(cascade, nullptr) << "LOD" << lod;

        const CoarseGrid expected = (lod == 0)
            ? CoarseGrid{ kGridX, kGridY, kGridZ }
            : coarseGridFor(kGridX, kGridY, kGridZ, lod);

        EXPECT_EQ(cascade->pageGridX(), expected.x) << "LOD" << lod;
        EXPECT_EQ(cascade->pageGridY(), expected.y) << "LOD" << lod;
        EXPECT_EQ(cascade->pageGridZ(), expected.z) << "LOD" << lod;
    }

    EXPECT_EQ(space.cascade(SVO_MAX_LODS), nullptr);

    EXPECT_LT(space.cascade(2)->sectorCount(), space.cascade(0)->sectorCount());
}

TEST(SectorSpaceTest, AtLod0TheSectorIsExactlyTheStreamingPacket) {
    compute::streaming::PacketSpace packets;
    compute::streaming::WorldBounds bounds;
    bounds.min = { 0.0f, 0.0f, 0.0f };
    bounds.max = { 4096.0f, 640.0f, 4096.0f };
    ASSERT_TRUE(packets.initialize(kGridX, kGridY, kGridZ, bounds));

    CascadeSectorSpace space;
    ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));
    const SectorSpace* fine = space.cascade(0);
    ASSERT_NE(fine, nullptr);

    EXPECT_EQ(fine->sectorCount(), packets.packetCount());

    for (uint32_t macroIdx : { 0u, 1u, 5u, 129u, 4102u, 16384u, 100000u, 327679u }) {
        const compute::streaming::Int3 chunk = packets.chunkFromMacroIndex(macroIdx);
        const auto packet = compute::streaming::PacketSpace::chunkToPacket(chunk);

        EXPECT_EQ(fine->sectorOf(macroIdx), packets.packetIndex(packet))
            << "macro " << macroIdx << ": the sector and the packet disagree";
        EXPECT_EQ(fine->slotOf(macroIdx),
                  compute::streaming::PacketSpace::chunkSlotInPacket(packet, chunk))
            << "macro " << macroIdx << ": the slot within the container disagrees";
    }
}

namespace {
    std::vector<uint8_t> chunkContainer(uint32_t slot, uint8_t fill) {
        std::vector<compute::streaming::ContainerChunkView> chunks(1);
        static std::vector<uint8_t> payload;
        payload.assign(16, fill);

        chunks[0].slot         = slot;
        chunks[0].data         = payload.data();
        chunks[0].bytes        = payload.size();
        chunks[0].seedCount    = 2;
        chunks[0].payloadCount = 6;
        chunks[0].volumeCount  = 0;
        chunks[0].volumeOffset = 0;

        std::vector<uint8_t> out;
        EXPECT_EQ(compute::streaming::buildContainer(chunks, out),
                  compute::streaming::ContainerStatus::Ok);
        return out;
    }

}

class SectorStoreTest : public ::testing::Test {
protected:
    BitstreamArena       pool;
    CascadeSectorSpace   space;
    SectorBitstreamStore store;

    void SetUp() override {
        BitstreamArenaConfig cfg;
        cfg.budgetBytes = 4u * 1024u * 1024u;
        pool.initialize(cfg);

        ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));
        ASSERT_TRUE(store.initialize(&pool, &space));
    }

    void TearDown() override {
        store.shutdown();
        pool.shutdown();
    }
};

TEST_F(SectorStoreTest, APartialSectorAccumulatesInsteadOfReplacing) {
    ASSERT_TRUE(store.putSector(0, 0, chunkContainer(3, 0xA1).data(),
                                chunkContainer(3, 0xA1).size(), BitstreamClass::Voxelized));
    EXPECT_EQ(store.occupancyOf(0, 0), 1ull << 3);

    const std::vector<uint8_t> second = chunkContainer(17, 0xB2);
    ASSERT_TRUE(store.putSector(0, 0, second.data(), second.size(), BitstreamClass::Voxelized));

    EXPECT_EQ(store.occupancyOf(0, 0), (1ull << 3) | (1ull << 17))
        << "the second put replaced the sector instead of splicing into it";
    EXPECT_EQ(store.stats().sectors[0], 1u) << "two entries for one sector";
    EXPECT_EQ(store.stats().pages[0], 2u);
    EXPECT_EQ(store.stats().merges, 1u);
    EXPECT_TRUE(store.validate());
}

TEST_F(SectorStoreTest, TheOccupancyMirrorAgreesWithTheContainerItself) {
    for (uint32_t slot : { 0u, 1u, 5u, 63u }) {
        const std::vector<uint8_t> c = chunkContainer(slot, uint8_t(0x10 + slot));
        ASSERT_TRUE(store.putSector(0, 7, c.data(), c.size(), BitstreamClass::Voxelized));
    }

    EXPECT_TRUE(store.validate()) << "the mirror disagrees with the stored bytes";

    const SectorSpace* fine = space.cascade(0);
    for (uint32_t slot : { 0u, 1u, 5u, 63u }) {
        const uint32_t page = fine->pageAt(7, slot);
        ASSERT_NE(page, UINT32_MAX);
        EXPECT_TRUE(store.hasPage(0, page)) << "slot " << slot;
    }
    EXPECT_FALSE(store.hasPage(0, fine->pageAt(7, 2)));
}

TEST_F(SectorStoreTest, ErasingAPageDropsOnlyThatSlot) {
    for (uint32_t slot : { 4u, 9u }) {
        const std::vector<uint8_t> c = chunkContainer(slot, uint8_t(slot));
        ASSERT_TRUE(store.putSector(0, 2, c.data(), c.size(), BitstreamClass::Voxelized));
    }

    const SectorSpace* fine = space.cascade(0);
    ASSERT_TRUE(store.erasePage(0, fine->pageAt(2, 4)));

    EXPECT_EQ(store.occupancyOf(0, 2), 1ull << 9);
    EXPECT_FALSE(store.hasPage(0, fine->pageAt(2, 4)));
    EXPECT_TRUE(store.hasPage(0, fine->pageAt(2, 9))) << "the neighbour went with it";
    EXPECT_TRUE(store.validate());

    ASSERT_TRUE(store.erasePage(0, fine->pageAt(2, 9)));
    EXPECT_EQ(store.stats().sectors[0], 0u);
    EXPECT_EQ(store.occupancyOf(0, 2), 0ull);
    EXPECT_TRUE(store.validate());
}

TEST_F(SectorStoreTest, TheThreeCascadesDoNotSeeEachOthersSectors) {
    const std::vector<uint8_t> c = chunkContainer(0, 0xC3);
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        ASSERT_TRUE(store.putSector(lod, 0, c.data(), c.size(), BitstreamClass::Voxelized));
    }

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_EQ(store.stats().sectors[lod], 1u) << "LOD" << lod;
        EXPECT_EQ(store.stats().pages[lod], 1u)   << "LOD" << lod;
        EXPECT_TRUE(store.cascadeHasAny(lod));
    }
    EXPECT_EQ(pool.stats().entries, SVO_MAX_LODS)
        << "the cascades shared an entry, so one overwrote another";
    EXPECT_TRUE(store.validate());

    store.clear();
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_FALSE(store.cascadeHasAny(lod));
    }
    EXPECT_EQ(pool.stats().entries, 0u);
}

TEST_F(SectorStoreTest, EachCascadeReadsBackItsOwnBytesAndNotItsNeighbours) {
    std::vector<std::vector<uint8_t>> written;
    written.reserve(SVO_MAX_LODS);

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        written.push_back(chunkContainer(0, static_cast<uint8_t>(0xD0u + lod)));
        ASSERT_TRUE(store.putSector(lod, 0, written[lod].data(), written[lod].size(),
                                    BitstreamClass::Voxelized))
            << "LOD" << lod;
    }

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const std::vector<uint8_t>* held = store.getSector(lod, 0);
        ASSERT_NE(held, nullptr) << "LOD" << lod << " lost its sector";
        EXPECT_EQ(*held, written[lod])
            << "LOD" << lod << " read back another cascade's bytes";
    }

    const SectorSpace* fine   = space.cascade(0);
    const SectorSpace* coarse = space.cascade(SVO_MAX_LODS - 1);
    ASSERT_NE(fine, nullptr);
    ASSERT_NE(coarse, nullptr);
    ASSERT_GT(fine->sectorCount(), coarse->sectorCount());

    const uint32_t beyondCoarse = coarse->sectorCount();
    const std::vector<uint8_t> edge = chunkContainer(0, 0xEE);
    ASSERT_TRUE(store.putSector(0, beyondCoarse, edge.data(), edge.size(),
                                BitstreamClass::Voxelized));

    EXPECT_FALSE(store.hasSector(SVO_MAX_LODS - 1, beyondCoarse))
        << "a sector index outside the coarse cascade's grid resolved to the fine "
           "cascade's sector -- the cascades are sharing a key space";
    EXPECT_EQ(store.getSector(SVO_MAX_LODS - 1, beyondCoarse), nullptr);
    EXPECT_TRUE(store.validate());
}

TEST_F(SectorStoreTest, TheKeyOfEveryCascadeDecodesBackToThatCascade) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        for (uint32_t sector : { 0u, 1u, 63u, 4095u }) {
            const uint32_t key = makeSectorKey(lod, sector);
            ASSERT_NE(key, kInvalidSector) << "LOD" << lod << " sector " << sector;

            EXPECT_TRUE(isSectorKey(key));
            EXPECT_EQ(sectorKeyLod(key), lod)     << "LOD" << lod << " sector " << sector;
            EXPECT_EQ(sectorKeyIndex(key), sector) << "LOD" << lod << " sector " << sector;

            EXPECT_LT(sector, kMaxSectorsPerCascade);
            EXPECT_EQ(key & (kMaxSectorsPerCascade - 1u), sector);
            EXPECT_EQ((key & ~kSectorKeyTag) >> kSectorKeyLodShift, lod);
        }
    }
}

TEST_F(SectorStoreTest, DensityStoredAtOneCascadeIsInvisibleAtEveryOther) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const SectorSpace* cascade = space.cascade(lod);
        ASSERT_NE(cascade, nullptr) << "LOD" << lod;
        ASSERT_TRUE(cascade->isValid()) << "LOD" << lod;

        const uint32_t page = 0;
        const uint32_t sector = cascade->sectorOf(page);
        const uint32_t slot   = cascade->slotOf(page);
        ASSERT_NE(sector, kInvalidSector) << "LOD" << lod;
        ASSERT_LT(slot, kPagesPerSector)  << "LOD" << lod;

        const std::vector<uint8_t> container =
            chunkContainer(slot, static_cast<uint8_t>(0xC0 + lod));
        ASSERT_TRUE(store.putSector(lod, sector, container.data(), container.size(),
                                    BitstreamClass::Voxelized)) << "LOD" << lod;

        for (uint32_t other = 0; other < SVO_MAX_LODS; ++other) {
            if (other == lod) continue;
            EXPECT_FALSE(store.hasPage(other, page))
                << "density stored at LOD" << lod << " is readable at LOD" << other
                << " -- the cascades are sharing a key space";
        }
        EXPECT_TRUE(store.hasPage(lod, page)) << "LOD" << lod;

        ASSERT_TRUE(store.erasePage(lod, page)) << "LOD" << lod;
    }

    EXPECT_TRUE(store.validate());
}

TEST_F(SectorStoreTest, ASlotOutsideTheGridIsRefusedRatherThanStored) {
    BitstreamArena raggedPool;
    raggedPool.initialize({});

    CascadeSectorSpace raggedSpace;
    ASSERT_TRUE(raggedSpace.initialize(9, 3, 5));
    SectorBitstreamStore ragged;
    ASSERT_TRUE(ragged.initialize(&raggedPool, &raggedSpace));

    const SectorSpace* fine = raggedSpace.cascade(0);
    const uint32_t lastSector = fine->sectorCount() - 1;
    const uint64_t valid = fine->validSlotMask(lastSector);

    uint32_t absent = kPagesPerSector;
    for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
        if ((valid & (1ull << slot)) == 0) { absent = slot; break; }
    }
    ASSERT_LT(absent, kPagesPerSector)
        << "a 9x3x5 grid must have a partial sector, or this test is vacuous";

    const std::vector<uint8_t> c = chunkContainer(absent, 0xD4);
    EXPECT_FALSE(ragged.putSector(0, lastSector, c.data(), c.size(),
                                  BitstreamClass::Voxelized));
    EXPECT_EQ(ragged.stats().rejects, 1u);
    EXPECT_EQ(ragged.stats().sectors[0], 0u);
    EXPECT_TRUE(ragged.validate());

    ragged.shutdown();
    raggedPool.shutdown();
}

TEST_F(SectorStoreTest, AVoxelizedSectorIsNeverDroppedToHonourTheBudget) {
    BitstreamArena bounded_pool;
    BitstreamArenaConfig cfg;
    cfg.budgetBytes  = 64u * 1024u;
    cfg.segmentBytes = 64u * 1024u;
    bounded_pool.initialize(cfg);

    CascadeSectorSpace tiny;
    ASSERT_TRUE(tiny.initialize(kGridX, kGridY, kGridZ));
    SectorBitstreamStore bounded;
    ASSERT_TRUE(bounded.initialize(&bounded_pool, &tiny));

    for (uint32_t sector = 0; sector < 200; ++sector) {
        const std::vector<uint8_t> c = chunkContainer(0, uint8_t(sector));
        ASSERT_TRUE(bounded.putSector(0, sector, c.data(), c.size(),
                                      BitstreamClass::Voxelized));
    }

    EXPECT_EQ(bounded.stats().sectors[0], 200u) << "a voxelized sector was forgotten";
    EXPECT_EQ(bounded_pool.stats().warmEvictions, 0u);
    EXPECT_GT(bounded_pool.stats().budgetOverruns, 0u)
        << "the budget was never exceeded, so the safety rule was not actually tested";
    EXPECT_EQ(bounded_pool.stats().voxelizedEntries, 200u);
    EXPECT_TRUE(bounded.validate());

    bounded.shutdown();
    bounded_pool.shutdown();
}
