/**
 * @file test_sector_space.cpp
 * @brief The 4x4x4 addressing, and the sector store's schema over it.
 *
 * ══ WHY THIS IS DEVICE-FREE AND WHY IT MATTERS MORE THAN IT LOOKS ═══════════
 *
 * Everything here is integer arithmetic, and its failure mode is the one
 * `packetDecodePlan.h` calls the silent one: a sector key or a slot that is
 * plausibly wrong pairs one chunk's compressed bytes with another chunk's
 * destination page, decodes without complaint, and puts real geometry in a cell
 * nobody authored -- minutes later, with nothing connecting it to the arithmetic
 * that caused it. This codebase has spent two shifts on exactly that shape of bug
 * (§0.8.5), which is why the algebra lands with its own tests and no GPU.
 */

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

    /// The editor's shipping grid. Not a round number on any axis at the coarse
    /// cascades, which is the point: 20 / 2 = 10 and 10 / 4 = 3 (ceil), so the
    /// ceil-division slack is exercised by the configuration that actually ships
    /// rather than by a hypothetical one.
    constexpr uint32_t kGridX = 128, kGridY = 20, kGridZ = 128;

} // namespace

// ===========================================================================
// 1. ONE CASCADE'S SECTOR GRID
// ===========================================================================

TEST(SectorSpaceTest, TheGridCeilsSoTheMaximumCornerIsAddressable) {
    SectorSpace space;
    ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));

    // 128/4 = 32 exactly; 20/4 = 5 exactly. Both clean at LOD0.
    EXPECT_EQ(space.sectorGrid().x, 32u);
    EXPECT_EQ(space.sectorGrid().y, 5u);
    EXPECT_EQ(space.sectorGrid().z, 32u);
    EXPECT_EQ(space.sectorCount(), 32u * 5u * 32u);

    // ⚠️ AND AN AXIS THAT IS NOT A MULTIPLE OF FOUR STILL COVERS ITS LAST PAGE.
    // Flooring would lose the pages at the maximum corner entirely -- a strip of
    // world that can be written into L1 and can never be banked, because no sector
    // addresses it. That is not a hole you would see; it is density that silently
    // stops being saved.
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
    ASSERT_TRUE(space.initialize(9, 3, 5));   // deliberately ragged on all three axes

    // ⚠️ THE ROUND TRIP IS THE WHOLE PROPERTY. sectorOf/slotOf and pageAt are two
    // derivations of the same mapping, written in two places; if they disagree the
    // encode files a chunk under one slot and the decode reads it from another.
    for (uint32_t page = 0; page < space.pageCount(); ++page) {
        const uint32_t sector = space.sectorOf(page);
        const uint32_t slot   = space.slotOf(page);

        ASSERT_NE(sector, kInvalidSector) << "page " << page;
        ASSERT_LT(slot, kPagesPerSector)  << "page " << page;
        EXPECT_EQ(space.pageAt(sector, slot), page)
            << "page " << page << " -> sector " << sector << " slot " << slot
            << " -> some other page";
    }

    // ...and no two pages share a (sector, slot), which the round trip above
    // implies but does not state -- a mapping that collapsed two pages onto one
    // slot would still round-trip for whichever of them was checked last.
    std::set<uint64_t> seen;
    for (uint32_t page = 0; page < space.pageCount(); ++page) {
        const uint64_t cell = (uint64_t(space.sectorOf(page)) << 8) | space.slotOf(page);
        EXPECT_TRUE(seen.insert(cell).second) << "two pages share a slot; page " << page;
    }
}

TEST(SectorSpaceTest, AnEdgeSectorReportsOnlyTheSlotsThatExist) {
    SectorSpace space;
    ASSERT_TRUE(space.initialize(9, 3, 5));

    // Sector 0 is interior on X (4 of 9) but the world is only 3 pages tall and 5
    // deep, so even it is partial. What matters is that the mask and pageAt() agree
    // -- the mask is the upper bound a stored container's occupancy is checked
    // against, and a mask claiming a slot pageAt() refuses would let the store
    // accept a container the decoder then aims at page UINT32_MAX.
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

    // Zero is a perfectly good sector and a perfectly good slot, so a degenerate
    // space must not answer with them.
    EXPECT_EQ(space.sectorOf(0), kInvalidSector);
    EXPECT_EQ(space.slotOf(0), kInvalidSectorSlot);
    EXPECT_EQ(space.pageAt(0, 0), UINT32_MAX);
    EXPECT_EQ(space.validSlotMask(0), 0ull);
}

// ===========================================================================
// 2. THE KEY -- AND THE COLLISION IT EXISTS TO PREVENT
// ===========================================================================

TEST(SectorSpaceTest, ASectorKeyIsNeverMistakenForAMacroIndex) {
    // ⚠️ THIS IS A REAL BUG THAT WAS SHIPPED AND CAUGHT, not a hypothetical. Both
    // tiers share one BitstreamArena pool, so the key spaces are one uint32 space.
    // Without the tag bit, sector 0 of LOD0 is key 0 -- and so is macro index 0, so
    // banking the world's first sector overwrote the world's first chunk's SAVE
    // BYTES, with every counter reading normal and validate() agreeing on both
    // sides.
    EXPECT_TRUE(isSectorKey(makeSectorKey(0, 0)));
    EXPECT_FALSE(isSectorKey(0u));

    // No plausible macro index carries the tag: the page table is uint32 and 2^31
    // chunks is 68 billion cubic metres of world.
    for (uint32_t macroIdx : { 0u, 1u, 4102u, 327679u, 1u << 20, (1u << 31) - 1u }) {
        EXPECT_FALSE(isSectorKey(macroIdx)) << "macro index " << macroIdx;
    }

    // The three cascades are disjoint from each other as well, which is what lets
    // one tier serve all of them.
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

    // ...and the refusal itself reads as a sector key rather than as chunk 2^32-1,
    // so a caller that forwards it is refused again instead of filing bytes.
    EXPECT_TRUE(isSectorKey(kInvalidSector));
}

// ===========================================================================
// 3. THE CASCADES, AND WHICH GRID EACH IS INDEXED IN
// ===========================================================================

TEST(SectorSpaceTest, EachCascadeIsSectoredOverItsOwnPageGrid) {
    CascadeSectorSpace space;
    ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));

    // ⚠️ THE ONE THING EVERY CONSUMER HAS TO AGREE ABOUT. LOD0's pages are macro
    // chunks; LOD1's and LOD2's are coarse GROUPS. Handing a group index to a space
    // built over the chunk grid gives a valid answer about the wrong cell of the
    // world -- which is why coarseGridFor() is asked rather than re-derived.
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

    // A coarse cascade covers far fewer sectors, which is the migration's whole
    // point restated in the storage tier: a LOD2 sector spans 4x4x4 groups =
    // 16x16x16 chunks of world.
    EXPECT_LT(space.cascade(2)->sectorCount(), space.cascade(0)->sectorCount());
}

TEST(SectorSpaceTest, AtLod0TheSectorIsExactlyTheStreamingPacket) {
    // ⚠️ THE TWO 4x4x4 DIVISIONS MUST BE THE SAME ONE. `PacketSpace` divides the
    // LOD0 chunk grid for the disk and RAM tiers; `SectorSpace` divides it for the
    // codec's batch. They index the same cells with the same ordering, and if they
    // ever stopped agreeing the container occupancy word would address one set of
    // chunks while the packet index addressed another.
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

    // Spot-checked across the grid rather than exhaustively: 327,680 chunks is a
    // slow test, and a mapping that agrees at the origin, the corners and a
    // scattering between is not going to disagree in the middle.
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

// ===========================================================================
// 4. THE STORE'S SCHEMA -- PARTIAL SECTORS, SPLICING, AND THE MIRROR
// ===========================================================================

namespace {

    /// A one-chunk container declaring @p slot, built the way the codec does.
    /// Real bytes rather than a stub: the store splices with packetContainer, so a
    /// hand-rolled blob would be testing the test.
    std::vector<uint8_t> chunkContainer(uint32_t slot, uint8_t fill) {
        std::vector<compute::streaming::ContainerChunkView> chunks(1);
        static std::vector<uint8_t> payload;
        payload.assign(16, fill);

        chunks[0].slot         = slot;
        chunks[0].data         = payload.data();
        chunks[0].bytes        = payload.size();
        chunks[0].seedCount    = 2;      // 2*2 = 4 bytes
        chunks[0].payloadCount = 6;      // 2*6 = 12 bytes -> 16 total
        chunks[0].volumeCount  = 0;
        chunks[0].volumeOffset = 0;

        std::vector<uint8_t> out;
        EXPECT_EQ(compute::streaming::buildContainer(chunks, out),
                  compute::streaming::ContainerStatus::Ok);
        return out;
    }

} // namespace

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
    // ⚠️ THE NORMAL CASE, AND THE REASON put() MERGES. A sector's 64 pages are
    // almost never all resident at once, so each encode carries whichever subset
    // was dirty -- and storing it must not discard what the previous one banked.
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
    // The mirror is MAINTAINED rather than derived, so a missed update does not
    // crash -- it makes hasPage() lie. A hasPage() that lies low turns a voxelized
    // chunk into air; one that lies high hands the decoder a slot that is not there.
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
    // The staleness guard: a voxelized chunk that is then SCULPTED has its new
    // density in the durable tier while this one still holds the version from
    // before the stroke -- a valid container with the wrong answer in it.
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

    // Erasing the last slot drops the entry rather than keeping an empty container,
    // which is bytes and a hash entry saying what absence already says for free.
    ASSERT_TRUE(store.erasePage(0, fine->pageAt(2, 9)));
    EXPECT_EQ(store.stats().sectors[0], 0u);
    EXPECT_EQ(store.occupancyOf(0, 2), 0ull);
    EXPECT_TRUE(store.validate());
}

TEST_F(SectorStoreTest, TheThreeCascadesDoNotSeeEachOthersSectors) {
    // Objective 3's storage half: LOD2's sectors are its own, over its own grid,
    // under their own keys. If they collided, asking for a coarse page would return
    // fine density -- 64x too detailed for the cell and in the wrong place.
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

    // ...and clearing takes all of them, because a world wipe falsifies every
    // index at every cascade (§0.12.11 is what happens when it does not).
    store.clear();
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_FALSE(store.cascadeHasAny(lod));
    }
    EXPECT_EQ(pool.stats().entries, 0u);
}

// ⚠️ THE ENTRY COUNT IS NOT THE PROPERTY. The test above proves the cascades
// occupy eleven DISTINCT pool entries, which rules out one key overwriting
// another -- and would still pass if `getSector()` handed back the wrong one of
// the eleven, because the mirror and the pool would both be perfectly consistent
// about a lookup that reads the wrong row.
//
// So this one gives every cascade DIFFERENT BYTES and reads them all back. That
// is the claim a coarse fault-in actually depends on: not "the cascades were
// stored separately" but "the bytes this cascade gets are the bytes this cascade
// stored". The failure it catches is the one nothing else can see -- a coarse
// page served fine density, which decodes cleanly, fills the page, and puts
// 64x-too-detailed geometry in a cell nobody authored.
TEST_F(SectorStoreTest, EachCascadeReadsBackItsOwnBytesAndNotItsNeighbours) {
    std::vector<std::vector<uint8_t>> written;
    written.reserve(SVO_MAX_LODS);

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        // The fill byte NAMES the cascade, so a mismatch says which one leaked
        // rather than merely that one did.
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

    // ...and the same holds in the other direction: a sector index that exists at
    // one cascade and not at another must MISS rather than fall through to the
    // cascade that has it. The coarse cascades have far fewer sectors (a LOD2
    // sector spans 16x16x16 chunks), so a LOD0 index near the top of the fine
    // grid names nothing at all up the chain.
    const SectorSpace* fine   = space.cascade(0);
    const SectorSpace* coarse = space.cascade(SVO_MAX_LODS - 1);
    ASSERT_NE(fine, nullptr);
    ASSERT_NE(coarse, nullptr);
    ASSERT_GT(fine->sectorCount(), coarse->sectorCount());

    const uint32_t beyondCoarse = coarse->sectorCount();   // valid at LOD0, not up there
    const std::vector<uint8_t> edge = chunkContainer(0, 0xEE);
    ASSERT_TRUE(store.putSector(0, beyondCoarse, edge.data(), edge.size(),
                                BitstreamClass::Voxelized));

    EXPECT_FALSE(store.hasSector(SVO_MAX_LODS - 1, beyondCoarse))
        << "a sector index outside the coarse cascade's grid resolved to the fine "
           "cascade's sector -- the cascades are sharing a key space";
    EXPECT_EQ(store.getSector(SVO_MAX_LODS - 1, beyondCoarse), nullptr);
    EXPECT_TRUE(store.validate());
}

// The other half of the same guarantee, at the level of the key rather than the
// store: writing every cascade's sector 0 must produce eleven keys that differ
// in the CASCADE FIELD and agree on the index. A packing that dropped the
// cascade -- or shifted it by the wrong amount -- gives eleven keys that are
// still distinct (so the entry count above stays right) while naming the wrong
// cascades, which is exactly the failure that survives a counter.
TEST_F(SectorStoreTest, TheKeyOfEveryCascadeDecodesBackToThatCascade) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        for (uint32_t sector : { 0u, 1u, 63u, 4095u }) {
            const uint32_t key = makeSectorKey(lod, sector);
            ASSERT_NE(key, kInvalidSector) << "LOD" << lod << " sector " << sector;

            EXPECT_TRUE(isSectorKey(key));
            EXPECT_EQ(sectorKeyLod(key), lod)     << "LOD" << lod << " sector " << sector;
            EXPECT_EQ(sectorKeyIndex(key), sector) << "LOD" << lod << " sector " << sector;

            // The index must not be able to reach into the cascade field. This is
            // the arithmetic that decides whether two cascades can collide, and
            // it is one shift away from being wrong.
            EXPECT_LT(sector, kMaxSectorsPerCascade);
            EXPECT_EQ(key & (kMaxSectorsPerCascade - 1u), sector);
            EXPECT_EQ((key & ~kSectorKeyTag) >> kSectorKeyLodShift, lod);
        }
    }
}

// The claim the whole sector tier rests on, stated as the question somebody
// staring at mixed-up LODs would actually ask: can density stored for ONE
// cascade come back out as another cascade's?
//
// It cannot, and the reason is that the cascade is in the KEY rather than in the
// bytes -- the codec is handed a pool base and a page list and has no cascade
// input at all (voxelCodec.h has no LOD in it, and neither kernel does). So the
// isolation is decided here, by the key packing and by each cascade owning its
// own SectorSpace over its own page grid, and this walks all eleven of them.
TEST_F(SectorStoreTest, DensityStoredAtOneCascadeIsInvisibleAtEveryOther) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const SectorSpace* cascade = space.cascade(lod);
        ASSERT_NE(cascade, nullptr) << "LOD" << lod;
        ASSERT_TRUE(cascade->isValid()) << "LOD" << lod;

        // Page 0 exists in every cascade's grid, so the same NUMBER is a live
        // page at all eleven -- which is the case a shared key space would pass
        // and a per-cascade one has to refuse.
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
    // An edge sector legitimately addresses cells past the maximum corner (the
    // ceil), so a container claiming one would be stored, found by hasPage() for a
    // page that does not exist, and handed to the decoder with a destination page
    // index of UINT32_MAX.
    //
    // ⚠️ A RAGGED GRID, DELIBERATELY, AND NOT THE FIXTURE'S. The editor's
    // 128x20x128 divides by 4 exactly on every axis at LOD0, so its last sector is
    // FULL and this refusal cannot be reached against it -- the first version of
    // this test used the fixture and skipped itself, which is a test that proves
    // nothing while reading green.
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
    // The tier holds the ONLY copy of a voxelized layer, so the arena must sooner
    // exceed its own budget than forget one. Same polarity as DensityArena's one
    // rule, one tier down -- and the counter is what makes the overrun visible
    // rather than a surprise in Task Manager.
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
