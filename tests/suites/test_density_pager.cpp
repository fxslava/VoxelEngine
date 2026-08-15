/**
 * @file test_density_pager.cpp
 * @brief The Zero-VRAM loop, end to end, on a real device.
 *
 * NEEDS CUDA. This is the test Phase 1 exists to pass:
 *
 *     stamp density -> encode -> evict -> page table says COMPRESSED
 *                   -> decode back -> byte-identical
 *
 * Every piece of that has its own unit test already -- the codec round trip, the
 * decoder's scatter, the arena's eviction policy. What none of them can say is
 * whether the pieces agree with each other about page indices, about the axis
 * convention, and about who is allowed to clear a page and when. That is what
 * fails first when a subsystem is wired in, and it is what this file is for.
 *
 * ── WHY BYTE-IDENTICAL IS THE RIGHT BAR ──────────────────────────────────────
 *
 * A freeform sculpt brush is planned, so the bitstream is the SAVE FORMAT
 * (docs/virtualVoxelPaging/design.md 6.3, answered). "Close enough" density is
 * not a rendering artefact here, it is a corrupted save. The codec is lossless
 * by construction and the arena refuses to drop unencoded work, so anything less
 * than an exact match means one of those two claims is false.
 */

#include "support/test_utils.h"

#include "compute/svo/densityPager.h"

#include <algorithm>
#include <vector>

using namespace test_utils;
using namespace compute::svo;

namespace {

    /// A world small enough that the whole page table fits in a cache line or
    /// two, with room for a handful of chunks.
    SvoWorldConfig tinyWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { 128.0f, 128.0f, 128.0f };
        cfg.gridX = 4; cfg.gridY = 4; cfg.gridZ = 4;
        return cfg;
    }

    /// Density with structure in all three axes, so an X/Z transpose or an
    /// off-by-one page offset cannot survive a comparison. Seeded per chunk so
    /// two chunks never hold the same bytes.
    std::vector<uint8_t> patternedChunk(uint32_t seed) {
        std::vector<uint8_t> d(SVO_PAGE_VOXELS, 0);
        for (uint32_t y = 0; y < 32; ++y) {
            for (uint32_t z = 0; z < 32; ++z) {
                for (uint32_t x = 0; x < 32; ++x) {
                    // A solid blob offset by the seed: interior voxels give the
                    // volume records something to do, and the surface gives the
                    // CA a real wavefront.
                    const int dx = int(x) - int(8 + (seed % 5));
                    const int dy = int(y) - int(16);
                    const int dz = int(z) - int(20 - (seed % 7));
                    const bool solid = (dx * dx + dy * dy + dz * dz) < 90;
                    d[y * 1024 + z * 32 + x] = solid ? uint8_t(200 + (seed % 50)) : uint8_t(0);
                }
            }
        }
        return d;
    }

} // namespace

class DensityPagerTest : public VoxelCodecTestBase {
protected:
    SvoManager   svo;
    DensityPager pager;
    CUstream     stream = nullptr;

    /// Two slots, so a third chunk always forces an eviction.
    void bringUp(uint32_t slots = 2, uint32_t debounce = 0) {
        ASSERT_TRUE(svo.initialize(cuda, 8, tinyWorld()));

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.encodeDebounceTicks = debounce;
        cfg.maxEncodesPerTick = 4;   // so a test can drain in one update()
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg));

        stream = cuda->getMainStream();
    }

    void TearDown() override {
        pager.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    /// Writes @p bytes straight into the page a chunk currently occupies, the
    /// way a CSG stamp would, and tells the pager it happened.
    void stamp(int32_t cx, int32_t cy, int32_t cz, const std::vector<uint8_t>& bytes) {
        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, page, stream);
        ASSERT_TRUE(st == ResidencyStatus::Decoded || st == ResidencyStatus::Cleared ||
                    st == ResidencyStatus::AlreadyResident)
            << "makeResident: " << toString(st);
        ASSERT_NE(page, UINT32_MAX);

        const CUdeviceptr dst = svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS;
        ASSERT_EQ(cuMemcpyHtoDAsync(dst, bytes.data(), bytes.size(), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        pager.markWritten(cx, cy, cz);
    }

    /// Drives update() until the pager has nothing left to encode.
    ///
    /// The encode is PIPELINED -- issue kernels, read the header back, then read
    /// that many payload bytes back -- with each hop gated on a cuEventQuery so
    /// the tick never blocks on the device. A single update() therefore only
    /// STARTS an encode, and a test that asserted on stats straight afterwards
    /// would be asserting on a half-finished one. This is the test-side price of
    /// not stalling the editor thread, and it is worth paying.
    ///
    /// The stream sync here is the test standing in for the frames that would
    /// otherwise pass between ticks.
    void pumpEncodes(uint32_t maxTicks = 64) {
        for (uint32_t i = 0; i < maxTicks; ++i) {
            pager.update(stream, /*underPressure*/ true);
            cuStreamSynchronize(stream);
            if (!pager.encodeInFlight() && pager.arena().stats().dirtySlots == 0) return;
        }
    }

    std::vector<uint8_t> readPage(uint32_t page) {
        std::vector<uint8_t> out(SVO_PAGE_VOXELS);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                     SVO_PAGE_VOXELS);
        return out;
    }

    uint32_t pageTableEntry(int32_t cx, int32_t cy, int32_t cz) const {
        const uint32_t macro = uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
        return svo.getHostPageTable()[macro];
    }

    /// Runs the mip kernels for one chunk exactly as the pager does, so a test
    /// can produce the reference answer without reimplementing the box filter.
    /// The fixture's stamp() writes LOD0 only, so nothing else generates them.
    void generateMipsFor(int32_t cx, int32_t cy, int32_t cz, uint32_t page) {
        const RockChunkParams params{
            static_cast<uint16_t>(cx), static_cast<uint16_t>(cy), static_cast<uint16_t>(cz),
            0u, page, 0u
        };
        CUdeviceptr dList = 0;
        ASSERT_EQ(cuMemAlloc(&dList, sizeof(RockChunkParams)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoD(dList, &params, sizeof(RockChunkParams)), CUDA_SUCCESS);

        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            1, 1, 1,  16, 8, 8,  stream,
            dList, 1u, svo.getVoxelPool(0), svo.getVoxelPool(1), 16u);
        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            1, 1, 1,  8, 8, 8,  stream,
            dList, 1u, svo.getVoxelPool(1), svo.getVoxelPool(2), 8u);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        cuMemFree(dList);
    }

    /// One LOD's page for a slot. `dim` is that LOD's edge length.
    std::vector<uint8_t> readPageLod(uint32_t page, uint32_t lod, uint32_t dim) {
        const size_t bytes = (size_t)dim * dim * dim;
        std::vector<uint8_t> out(bytes);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(lod) + (size_t)page * bytes, bytes);
        return out;
    }
};

// ===========================================================================
// THE HEADLINE TEST
// ===========================================================================

TEST_F(DensityPagerTest, DensitySurvivesBeingPagedOutAndBackIn) {
    bringUp(/*slots*/ 2);

    const std::vector<uint8_t> original = patternedChunk(1);
    stamp(0, 0, 0, original);

    // 1. Encode it. Under pressure so the debounce is skipped.
    pumpEncodes();
    ASSERT_EQ(pager.stats().encodes, 1u) << "The dirty chunk was never encoded.";
    ASSERT_TRUE(pager.store()->has(0)) << "...and nothing reached the store.";
    EXPECT_FALSE(pager.arena().isDirty(0)) << "A completed encode makes it clean.";

    // 2. Push it out by making two other chunks resident. The arena holds two
    //    slots, so the second of these must displace chunk 0.
    uint32_t p1 = 0, p2 = 0;
    ASSERT_EQ(pager.makeResident(1, 0, 0, p1, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(pager.makeResident(2, 0, 0, p2, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_FALSE(pager.arena().isResident(0)) << "Chunk 0 should have been evicted.";
    EXPECT_EQ(pager.stats().evictions, 1u);

    // 3. THE PAGE TABLE MUST SAY COMPRESSED, NOT EMPTY. EMPTY would tell every
    //    later pass there was never anything there, and nothing would ever ask
    //    for this chunk to be decoded back.
    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED)
        << "Evicted density must be marked away, not marked absent.";

    // 4. Bring it back.
    uint32_t back = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, back, stream), ResidencyStatus::Decoded);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(back, UINT32_MAX);

    EXPECT_TRUE(svoPageIsResident(pageTableEntry(0, 0, 0)))
        << "A decoded chunk's table entry is a page index again.";
    EXPECT_EQ(pageTableEntry(0, 0, 0), back);

    // 5. Byte for byte. Anything less is a corrupted save, not an artefact.
    expectVoxelsMatch(original, readPage(back), "Chunk 0 after a full page-out/page-in");
}

// The COARSE levels come back too, and they come back as this chunk's rather
// than as whatever last held the slot.
//
// The decoder reconstructs 32^3 only. A slot's LOD1/LOD2 pages therefore still
// describe the previous occupant until the mips are rebuilt, and the symptom is
// the nastiest kind: the chunk is correct up close and wrong at distance, so
// the near view it gets compared against confirms it is fine.
//
// Two chunks with DIFFERENT patterns, so a stale mip is a wrong answer and not
// merely an old one -- if both slots held similar density, a missing mip pass
// would produce something plausible and this would pass without meaning it.
TEST_F(DensityPagerTest, CoarseLodsAreRebuiltWhenAChunkIsPagedBackIn) {
    bringUp(/*slots*/ 2);

    const std::vector<uint8_t> chunk0 = patternedChunk(1);
    stamp(0, 0, 0, chunk0);
    pumpEncodes();
    ASSERT_TRUE(pager.store()->has(0));

    // The reference: what the mip kernel makes of chunk 0's LOD0 while it is
    // genuinely resident. Generated here because the fixture's stamp() writes
    // LOD0 only -- reading the pages without this would compare against the
    // zeros nothing has filled in yet, which is how this test first "passed"
    // in the wrong direction.
    ASSERT_TRUE(pager.arena().isResident(0));
    const uint32_t page0 = pageTableEntry(0, 0, 0);
    ASSERT_TRUE(svoPageIsResident(page0));
    generateMipsFor(0, 0, 0, page0);

    const std::vector<uint8_t> lod1Before = readPageLod(page0, 1, 16);
    const std::vector<uint8_t> lod2Before = readPageLod(page0, 2, 8);

    // A mip of real density is not all zeros; if it were, the comparison after
    // the round trip would hold for the wrong reason.
    ASSERT_NE(std::count(lod1Before.begin(), lod1Before.end(), uint8_t{0}), (ptrdiff_t)lod1Before.size())
        << "the reference LOD1 is empty, so this test cannot detect a stale one";

    // Push chunk 0 out, and put DIFFERENT density through the slots in the
    // meantime so anything left behind is visibly not chunk 0's.
    const std::vector<uint8_t> other = patternedChunk(7);
    stamp(1, 0, 0, other);
    stamp(2, 0, 0, other);
    pumpEncodes();
    ASSERT_FALSE(pager.arena().isResident(0)) << "chunk 0 should have been displaced";

    // Bring it back and check every level, not just the one the decoder writes.
    uint32_t back = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, back, stream), ResidencyStatus::Decoded);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    expectVoxelsMatch(chunk0, readPage(back), "LOD0 after page-in");
    expectVoxelsMatch(lod1Before, readPageLod(back, 1, 16), "LOD1 after page-in");
    expectVoxelsMatch(lod2Before, readPageLod(back, 2, 8), "LOD2 after page-in");
}

// ===========================================================================
// FORCED RESIDENCY -- the edit path's answer to a full arena
// ===========================================================================

// A synchronous edit cannot be told "come back later": a brush larger than the
// arena would be applied to some of its chunks and not others. Forced mode
// encodes dirty slots until there is room, and the density that was displaced
// is still recoverable afterwards -- which is the whole point of forcing the
// ENCODE rather than the eviction.
TEST_F(DensityPagerTest, ForcedResidencyEncodesRatherThanDiscarding) {
    bringUp(/*slots*/ 2, /*debounce*/ 1000);   // long debounce: nothing encodes on its own

    const std::vector<uint8_t> a = patternedChunk(11);
    const std::vector<uint8_t> b = patternedChunk(22);
    stamp(0, 0, 0, a);
    stamp(1, 0, 0, b);

    // Both slots are full and BOTH ARE DIRTY, so a non-blocking acquire has
    // nothing it is allowed to take.
    ASSERT_TRUE(pager.arena().isDirty(0));
    ASSERT_TRUE(pager.arena().isDirty(1));

    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::ArenaFull)
        << "a dirty arena must refuse a non-blocking acquire";

    // Forced: the same call, allowed to stall.
    ASSERT_NE(pager.makeResident(2, 0, 0, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull)
        << "forced residency must not give up while a dirty slot could be encoded";
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    EXPECT_GT(pager.stats().forcedEvictions, 0u);

    // THE CLAIM THAT MATTERS: whatever was pushed out is in the store, not gone.
    // Exactly one of the two was displaced -- the other is still resident.
    const bool aResident = pager.arena().isResident(0);
    const bool bResident = pager.arena().isResident(1);
    ASSERT_NE(aResident, bResident) << "one of the two should have been displaced";

    const uint32_t evicted = aResident ? 1u : 0u;
    EXPECT_TRUE(pager.store()->has(evicted))
        << "the displaced chunk's density was destroyed rather than encoded";

    // ...and it round-trips back byte for byte.
    const std::vector<uint8_t>& expected = aResident ? b : a;
    uint32_t back = UINT32_MAX;
    ASSERT_NE(pager.makeResident(evicted == 0 ? 0 : 1, 0, 0, back, stream,
                                 DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    expectVoxelsMatch(expected, readPage(back), "the chunk forced out and brought back");
}

// Forcing must never take a PINNED slot. A pin means something is reading that
// page right now, so this is a correctness invariant and not a policy the edit
// path is allowed to override -- however badly it wants the room.
TEST_F(DensityPagerTest, ForcedResidencyStillRefusesPinnedSlots) {
    bringUp(/*slots*/ 2, /*debounce*/ 1000);

    stamp(0, 0, 0, patternedChunk(3));
    stamp(1, 0, 0, patternedChunk(4));
    ASSERT_TRUE(pager.pin(0, 0, 0));
    ASSERT_TRUE(pager.pin(1, 0, 0));

    uint32_t page = UINT32_MAX;
    EXPECT_EQ(pager.makeResident(2, 0, 0, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull)
        << "a fully pinned arena must refuse even a forced acquire";

    // Both are still resident and neither was encoded out from under its reader.
    EXPECT_TRUE(pager.arena().isResident(0));
    EXPECT_TRUE(pager.arena().isResident(1));

    pager.unpin(0, 0, 0);
    pager.unpin(1, 0, 0);
}

// A chunk that has never been encoded has nothing to decode, and that is a
// normal state -- it is what authoring a chunk for the first time looks like.
// The page must arrive ZEROED rather than holding its predecessor's density.
TEST_F(DensityPagerTest, AFreshChunkArrivesClearedNotStale) {
    bringUp(/*slots*/ 1);

    const std::vector<uint8_t> first = patternedChunk(3);
    stamp(0, 0, 0, first);
    pumpEncodes();
    ASSERT_EQ(pager.stats().encodes, 1u);

    // One slot, so this displaces chunk 0 and inherits its page.
    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(1, 1, 1, page, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const std::vector<uint8_t> got = readPage(page);
    const std::vector<uint8_t> zeros(SVO_PAGE_VOXELS, 0);
    expectVoxelsMatch(zeros, got,
                      "A never-encoded chunk must arrive as air, not as whoever held the page");
}

// ===========================================================================
// THE SAFETY RULE, ON A REAL DEVICE
// ===========================================================================

TEST_F(DensityPagerTest, UnencodedDensityIsNeverEvicted) {
    bringUp(/*slots*/ 2);

    // Both slots hold dirty, never-encoded density: the only copy of it anywhere.
    stamp(0, 0, 0, patternedChunk(1));
    stamp(1, 0, 0, patternedChunk(2));

    uint32_t page = UINT32_MAX;
    EXPECT_EQ(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::ArenaFull)
        << "Evicting either of these would destroy work with no bitstream behind it.";

    // Both are untouched and still readable.
    EXPECT_TRUE(pager.arena().isResident(0));
    EXPECT_TRUE(pager.arena().isResident(1));
    EXPECT_TRUE(svoPageIsResident(pageTableEntry(0, 0, 0)));
    EXPECT_TRUE(svoPageIsResident(pageTableEntry(1, 0, 0)));

    // Draining the encodes is what makes room -- the arena's answer to pressure
    // is "encode first, ask again", never "spill the oldest".
    pumpEncodes();
    EXPECT_EQ(pager.stats().encodes, 2u);

    EXPECT_EQ(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::Cleared);
}

TEST_F(DensityPagerTest, FlushAllDirtyIsWhatMakesQuittingSafe) {
    bringUp(/*slots*/ 4, /*debounce*/ 1000);   // long debounce: nothing fires on its own

    stamp(0, 0, 0, patternedChunk(1));
    stamp(1, 0, 0, patternedChunk(2));
    stamp(2, 0, 0, patternedChunk(3));

    pager.update(stream, /*underPressure*/ false);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_EQ(pager.stats().encodes, 0u) << "The debounce should be holding these back.";

    // Quitting here would lose all three. With the bitstream as the save format
    // that is not a stale cache, it is the user's work.
    pager.flushAllDirty(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(pager.stats().encodes, 3u);
    for (uint32_t c = 0; c < 3; ++c) {
        EXPECT_TRUE(pager.store()->has(c)) << "Chunk " << c << " was not saved.";
        EXPECT_FALSE(pager.arena().isDirty(c));
    }
}

TEST_F(DensityPagerTest, APinnedChunkHoldsItsPageThroughPressure) {
    bringUp(/*slots*/ 2);

    stamp(0, 0, 0, patternedChunk(1));
    pumpEncodes();
    ASSERT_EQ(pager.stats().encodes, 1u);

    // Clean, so ordinarily the perfect eviction victim -- but pinned, which is
    // what a gizmo drag looks like from here.
    ASSERT_TRUE(pager.pin(0, 0, 0));
    const uint32_t pinnedPage = pageTableEntry(0, 0, 0);
    ASSERT_TRUE(svoPageIsResident(pinnedPage));

    // Sustained pressure through the one free slot: every newcomer displaces the
    // previous newcomer, and chunk 0 is passed over every single time. The other
    // slot's occupant is always clean and unpinned, so it is a legitimate victim
    // and the pin is the only thing separating the two.
    for (uint32_t newcomer = 1; newcomer <= 5; ++newcomer) {
        uint32_t p = 0;
        ASSERT_EQ(pager.makeResident(int32_t(newcomer % 4), int32_t(newcomer / 4), 1, p, stream),
                  ResidencyStatus::Cleared);
        ASSERT_TRUE(pager.arena().isResident(0)) << "Chunk 0 was evicted while pinned.";
        EXPECT_EQ(pageTableEntry(0, 0, 0), pinnedPage)
            << "A pinned chunk must keep the exact page a kernel may be writing.";
    }

    // Dropping the pin is what makes it an ordinary candidate again.
    ASSERT_TRUE(pager.unpin(0, 0, 0));
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    bool evictedEventually = false;
    for (uint32_t newcomer = 0; newcomer < 4 && !evictedEventually; ++newcomer) {
        uint32_t p = 0;
        pager.makeResident(int32_t(newcomer), 2, 2, p, stream);
        evictedEventually = !pager.arena().isResident(0);
    }
    EXPECT_TRUE(evictedEventually) << "Unpinned and clean, it should be evictable like any other.";
    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED);
}

// ===========================================================================
// THE BINDING BETWEEN SLOTS, PAGES AND THE TABLE
// ===========================================================================

// ===========================================================================
// NON-BLOCKING, ASSERTED FROM THE SIDE
//
// "Did the encode complete" and "did it complete without the caller waiting" are
// different claims, and only the second is hard. The waterfall suite proves its
// version by showing reads are STILL OUTSTANDING when the tick returns; this is
// the same trick.
//
// It matters because the failure it guards against is invisible: a
// cuStreamSynchronize inside update() produces correct results, correct stats and
// a frame-time regression that no test fails on. That is precisely what this path
// did before the readback was pipelined.
// ===========================================================================

TEST_F(DensityPagerTest, UpdateStartsAnEncodeWithoutWaitingForIt) {
    bringUp(/*slots*/ 2);
    stamp(0, 0, 0, patternedChunk(1));

    // One tick. It should ISSUE the encode and the header readback, record an
    // event, and return -- leaving the GPU work outstanding.
    pager.update(stream, /*underPressure*/ true);

    EXPECT_TRUE(pager.encodeInFlight())
        << "update() returned with the encode already finished, which means it "
           "waited for the device. That is the stall this path exists not to have.";
    EXPECT_EQ(pager.stats().encodes, 0u) << "Nothing can be stored before the payload lands.";

    // And it does finish, once ticked. Correctness and non-blocking are separate
    // claims and both are asserted.
    pumpEncodes();
    EXPECT_FALSE(pager.encodeInFlight());
    EXPECT_EQ(pager.stats().encodes, 1u);
    EXPECT_TRUE(pager.store()->has(0));
}

// Only one encode may be in flight: VoxelEncoder has a single bitstream buffer
// and a single scratch set, so a second concurrent encode would corrupt the
// first -- and the corruption surfaces as a decode failure in a DIFFERENT chunk,
// minutes later (design.md R4).
TEST_F(DensityPagerTest, OnlyOneEncodeIsEverInFlight) {
    bringUp(/*slots*/ 4);
    for (uint32_t c = 0; c < 4; ++c) stamp(int32_t(c), 0, 0, patternedChunk(c + 1));
    ASSERT_EQ(pager.arena().stats().dirtySlots, 4u);

    // Several ticks with four chunks all overdue. Each tick may advance a hop or
    // start the next encode; none may start a second one alongside.
    for (uint32_t i = 0; i < 12; ++i) {
        pager.update(stream, true);
        EXPECT_LE(pager.arena().stats().encodingSlots, 1u)
            << "two chunks were encoding at once at tick " << i;
        cuStreamSynchronize(stream);
    }

    pumpEncodes();
    EXPECT_EQ(pager.stats().encodes, 4u) << "all four should encode, one after another";
}

TEST_F(DensityPagerTest, SlotsOwnDistinctPagesForLife) {
    bringUp(/*slots*/ 3);

    std::vector<uint32_t> pages;
    for (uint32_t s = 0; s < 3; ++s) {
        const uint32_t p = pager.pageForSlot(s);
        EXPECT_NE(p, UINT32_MAX);
        EXPECT_TRUE(svoPageIsResident(p)) << "A slot's page must be a real index.";
        pages.push_back(p);
    }
    // Two slots sharing a page would have chunks silently overwriting each other.
    EXPECT_NE(pages[0], pages[1]);
    EXPECT_NE(pages[1], pages[2]);
    EXPECT_NE(pages[0], pages[2]);

    // Chunks move through slots; the pages do not move.
    uint32_t page = 0;
    ASSERT_EQ(pager.makeResident(0, 0, 0, page, stream), ResidencyStatus::Cleared);
    const uint32_t held = page;
    for (uint32_t s = 0; s < 3; ++s) {
        if (pager.pageForSlot(s) == held) {
            EXPECT_EQ(pageTableEntry(0, 0, 0), held)
                << "The table must name the page the slot owns.";
        }
    }
    for (uint32_t s = 0; s < 3; ++s) EXPECT_EQ(pager.pageForSlot(s), pages[s]);
}

TEST_F(DensityPagerTest, OutOfGridCoordinatesAreRefusedNotClamped) {
    bringUp();

    uint32_t page = 0;
    EXPECT_EQ(pager.makeResident(-1, 0, 0, page, stream), ResidencyStatus::Invalid);
    EXPECT_EQ(pager.makeResident(4, 0, 0, page, stream), ResidencyStatus::Invalid);
    EXPECT_EQ(pager.makeResident(0, 99, 0, page, stream), ResidencyStatus::Invalid);
    EXPECT_FALSE(pager.pin(-1, 0, 0));
    EXPECT_FALSE(pager.unpin(-1, 0, 0));
}

// setPageIndexForChunk() is the one place a sentinel could be written into the
// table as if it were a page index, which would send the sampler off to
// multiply 0xFFFFFFFC by the page stride.
TEST_F(DensityPagerTest, ThePageTableRefusesASentinelAsAPageIndex) {
    bringUp();

    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, SVO_PAGE_COMPRESSED));
    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, SVO_PAGE_EMPTY));
    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, 9999))  // past the pool
        << "An index beyond the pool resolves to memory that is not a page.";
    EXPECT_TRUE(svo.setPageIndexForChunk(0, 0, 0, 0));
}
