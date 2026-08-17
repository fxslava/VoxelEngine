/**
 * @file test_density_arena.cpp
 * @brief The transient density arena's residency policy.
 *
 * NO DEVICE. Every assertion here is about bookkeeping: which chunk holds which
 * slot, who may take it away, and when an encode fires. That is deliberate --
 * the policy is the provable half of the arena and its failures are the silent
 * ones, so it is separated from the CUDA that moves the bytes.
 *
 * ── WHAT THESE TESTS ARE ACTUALLY DEFENDING ──────────────────────────────────
 *
 * A freeform sculpt brush is planned, which makes the compressed bitstream the
 * SAVE FORMAT (docs/virtualVoxelPaging/design.md 6.3, answered). So a dirty
 * arena slot holds the only copy of whatever was last written to it, and
 * recycling one before its encode lands destroys user work with no error and
 * nothing to reconstruct from.
 *
 * That turns eviction from a ranking problem into an eligibility one, and it is
 * why so much of this file is about what the arena REFUSES to do. A policy that
 * silently never refuses is indistinguishable from one that is not there, so the
 * refusals are asserted directly and the counter behind them is asserted too.
 */

#include <gtest/gtest.h>

#include "compute/svo/densityArena.h"

#include <vector>

using namespace compute::svo;

namespace {

    /// A small arena, so filling it is cheap and the boundaries are legible.
    DensityArenaConfig smallArena(uint32_t slots = 4, uint32_t debounce = 15) {
        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.encodeDebounceTicks = debounce;
        cfg.maxEncodesPerTick = 1;
        return cfg;
    }

    /// acquire() with the out-params a test does not care about swallowed.
    AcquireStatus acquire(DensityArena& arena, uint32_t macro) {
        uint32_t slot = 0, evicted = 0;
        return arena.acquire(macro, slot, evicted);
    }

    void advance(DensityArena& arena, uint32_t ticks) {
        for (uint32_t i = 0; i < ticks; ++i) arena.tick();
    }

} // namespace

class DensityArenaTest : public ::testing::Test {
protected:
    DensityArena arena;
    void SetUp() override { arena.initialize(smallArena()); }
};

// ===========================================================================
// 1. RESIDENCY
// ===========================================================================

TEST_F(DensityArenaTest, AcquireMakesAChunkResidentAndIsIdempotent) {
    uint32_t slot = 0, evicted = 0;
    EXPECT_EQ(arena.acquire(100, slot, evicted), AcquireStatus::Acquired);
    EXPECT_EQ(evicted, UINT32_MAX) << "An empty arena evicts nothing.";
    EXPECT_TRUE(arena.isResident(100));

    const uint32_t first = slot;
    EXPECT_EQ(arena.acquire(100, slot, evicted), AcquireStatus::AlreadyResident);
    EXPECT_EQ(slot, first) << "A resident chunk must not move.";
    EXPECT_EQ(arena.stats().slotsInUse, 1u) << "...nor occupy a second slot.";
}

TEST_F(DensityArenaTest, SlotsAreDistinctAndTheArenaLayoutIsTheEncodersInputFormat) {
    uint32_t slotA = 0, slotB = 0, evicted = 0;
    ASSERT_EQ(arena.acquire(1, slotA, evicted), AcquireStatus::Acquired);
    ASSERT_EQ(arena.acquire(2, slotB, evicted), AcquireStatus::Acquired);
    EXPECT_NE(slotA, slotB);

    // The encoder consumes a batch as chunkCount * 32768 contiguous bytes, so
    // the arena has to be exactly that with no padding, or a run of slots cannot
    // be handed to it without a gather.
    EXPECT_EQ(kArenaSlotBytes, 32768u);
    EXPECT_EQ(DensityArena::slotOffsetBytes(0), 0u);
    EXPECT_EQ(DensityArena::slotOffsetBytes(1), 32768u);
    EXPECT_EQ(DensityArena::slotOffsetBytes(3), 3u * 32768u);
    EXPECT_EQ(arena.arenaBytes(), 4u * 32768u);
}

TEST_F(DensityArenaTest, EvictionNamesItsVictimSoTheCallerCanMarkItCompressed) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    ASSERT_EQ(arena.stats().freeSlots, 0u);

    uint32_t slot = 0, evicted = UINT32_MAX;
    ASSERT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired);

    // The caller has to mark the victim SVO_PAGE_COMPRESSED, not EMPTY. Without
    // knowing WHICH chunk left, it cannot, and the page table would go on
    // claiming a pool index that now belongs to someone else.
    EXPECT_LT(evicted, 4u) << "Eviction must report the chunk it displaced.";
    EXPECT_FALSE(arena.isResident(evicted));
    EXPECT_TRUE(arena.isResident(99));
    EXPECT_EQ(arena.stats().evictions, 1u);
}

TEST_F(DensityArenaTest, ARecycledSlotDoesNotInheritTheGenerationOfItsLastOccupant) {
    uint32_t slot = 0, evicted = 0;
    ASSERT_EQ(arena.acquire(7, slot, evicted), AcquireStatus::Acquired);
    arena.markWritten(7);
    ASSERT_TRUE(arena.isDirty(7));

    // Clean it so it becomes evictable, then displace it.
    uint64_t gen = 0;
    ASSERT_TRUE(arena.beginEncode(7, gen));
    arena.endEncode(7, gen, true);
    ASSERT_FALSE(arena.isDirty(7));

    for (uint32_t i = 10; i < 13; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 20), AcquireStatus::Acquired);

    // A slot carrying its predecessor's encodedGeneration would read as clean
    // when it holds freshly decoded density nobody has encoded -- and would then
    // be evictable the instant it was written and re-cleaned by accident.
    EXPECT_FALSE(arena.isDirty(20)) << "A fresh acquire starts clean...";
    arena.markWritten(20);
    EXPECT_TRUE(arena.isDirty(20)) << "...and one write must make it dirty.";
}

// ===========================================================================
// 2. THE ONE RULE: A DIRTY SLOT IS NEVER RECYCLED
//
// The tests this file exists for.
// ===========================================================================

TEST_F(DensityArenaTest, AFullArenaOfDirtyChunksRefusesToEvictAnything) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i);       // every slot now holds unencoded user data
    }
    ASSERT_EQ(arena.stats().dirtySlots, 4u);

    uint32_t slot = 0, evicted = UINT32_MAX;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Full)
        << "Evicting any of these would destroy the only copy of its density.";
    EXPECT_EQ(evicted, UINT32_MAX) << "A refused acquire must not have evicted anything.";
    EXPECT_FALSE(arena.isResident(99));

    // Everything that was resident still is. A partial eviction followed by a
    // refusal would be the worst of both.
    for (uint32_t i = 0; i < 4; ++i) EXPECT_TRUE(arena.isResident(i));

    EXPECT_EQ(arena.stats().acquireFailures, 1u);
    EXPECT_GT(arena.stats().dirtyEvictionsRefused, 0u)
        << "The safety rule has to be observable, or it cannot be distinguished "
           "from an arena that simply had no free slots.";
}

TEST_F(DensityArenaTest, EncodingAChunkIsWhatMakesRoomAgain) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i);
    }
    ASSERT_EQ(acquire(arena, 99), AcquireStatus::Full);

    // The arena's answer to pressure is "encode first, then ask again" -- never
    // "spill the oldest". Once chunk 2's density is safely in a bitstream, its
    // slot is an ordinary eviction candidate.
    uint64_t gen = 0;
    ASSERT_TRUE(arena.beginEncode(2, gen));
    EXPECT_EQ(acquire(arena, 99), AcquireStatus::Full)
        << "An encode IN FLIGHT is reading the slot; it is not free yet.";

    arena.endEncode(2, gen, true);
    EXPECT_FALSE(arena.isDirty(2));

    uint32_t slot = 0, evicted = UINT32_MAX;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired);
    EXPECT_EQ(evicted, 2u) << "The clean chunk is the only legal victim.";
}

TEST_F(DensityArenaTest, APinnedChunkIsNeverEvictedEvenWhenClean) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    for (uint32_t i = 0; i < 4; ++i) ASSERT_TRUE(arena.pin(i));
    ASSERT_EQ(arena.stats().pinnedSlots, 4u);

    EXPECT_EQ(acquire(arena, 99), AcquireStatus::Full)
        << "A pinned slot may be being written by a kernel right now.";

    ASSERT_TRUE(arena.unpin(1));
    uint32_t slot = 0, evicted = UINT32_MAX;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired);
    EXPECT_EQ(evicted, 1u);
}

TEST_F(DensityArenaTest, PinsAreRefcountedBecauseAnEditAndABakeCanBothHoldOne) {
    ASSERT_EQ(acquire(arena, 5), AcquireStatus::Acquired);
    ASSERT_TRUE(arena.pin(5));
    ASSERT_TRUE(arena.pin(5));
    EXPECT_EQ(arena.pinCount(5), 2u);

    EXPECT_TRUE(arena.unpin(5));
    EXPECT_EQ(arena.pinCount(5), 1u) << "One release must not drop the other holder's pin.";
    EXPECT_TRUE(arena.unpin(5));
    EXPECT_EQ(arena.pinCount(5), 0u);

    EXPECT_FALSE(arena.unpin(5)) << "Unpinning what holds no pin is a caller bug, not a no-op.";
}

// ===========================================================================
// 3. DIRTY IS A GENERATION COMPARISON
//
// The case a boolean flag gets wrong, and it is the case that loses a stroke.
// ===========================================================================

TEST_F(DensityArenaTest, AnEditDuringAnEncodeLeavesTheChunkDirtyAfterwards) {
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);

    uint64_t capturedGen = 0;
    ASSERT_TRUE(arena.beginEncode(3, capturedGen));

    // The brush moves while the encode is in flight. The encode is reading the
    // OLD density; whatever it produces cannot describe this write.
    arena.markWritten(3);

    arena.endEncode(3, capturedGen, true);

    EXPECT_TRUE(arena.isDirty(3))
        << "The encode captured an older generation, so the newer edit is still "
           "the only copy and the chunk must stay ineligible for eviction.";

    // ...and it is genuinely protected, not merely flagged. With the rest of the
    // arena also holding unencoded writes, chunk 3 is the difference between a
    // refusal and a silent loss: an arena that treated "already encoded once" as
    // clean would hand this slot straight out.
    for (uint32_t i = 10; i < 13; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i);
    }

    uint32_t slot = 0, evicted = UINT32_MAX;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Full);
    EXPECT_EQ(evicted, UINT32_MAX);
    EXPECT_TRUE(arena.isDirty(3));
    EXPECT_TRUE(arena.isResident(3)) << "The edit that landed mid-encode survived.";
}

TEST_F(DensityArenaTest, ASecondEncodeOfTheNewerGenerationFinallyCleansIt) {
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);

    uint64_t genA = 0;
    ASSERT_TRUE(arena.beginEncode(3, genA));
    arena.markWritten(3);
    arena.endEncode(3, genA, true);
    ASSERT_TRUE(arena.isDirty(3));

    uint64_t genB = 0;
    ASSERT_TRUE(arena.beginEncode(3, genB));
    EXPECT_GT(genB, genA) << "The second encode must capture the newer generation.";
    arena.endEncode(3, genB, true);

    EXPECT_FALSE(arena.isDirty(3));
}

TEST_F(DensityArenaTest, AFailedEncodeCleansNothing) {
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);

    uint64_t gen = 0;
    ASSERT_TRUE(arena.beginEncode(3, gen));
    arena.endEncode(3, gen, false);

    EXPECT_TRUE(arena.isDirty(3))
        << "A failed encode costs a retry; pretending it worked costs the data.";
    EXPECT_EQ(arena.stats().encodesFailed, 1u);
    EXPECT_EQ(arena.stats().encodesFinished, 0u);
}

TEST_F(DensityArenaTest, AChunkCannotBeEncodedTwiceConcurrently) {
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);

    uint64_t genA = 0, genB = 0;
    ASSERT_TRUE(arena.beginEncode(3, genA));
    EXPECT_FALSE(arena.beginEncode(3, genB))
        << "Two encodes of one chunk share the encoder's single bitstream buffer.";
}

// ===========================================================================
// 4. THE DEBOUNCE
// ===========================================================================

TEST_F(DensityArenaTest, ADirtyChunkIsNotEncodedUntilItsDebounceExpires) {
    ASSERT_EQ(acquire(arena, 8), AcquireStatus::Acquired);
    arena.markWritten(8);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(false, candidates);
    EXPECT_TRUE(candidates.empty()) << "A chunk written this instant is mid-gesture.";

    advance(arena, 14);
    arena.collectEncodeCandidates(false, candidates);
    EXPECT_TRUE(candidates.empty()) << "One tick short must not fire.";

    advance(arena, 1);
    arena.collectEncodeCandidates(false, candidates);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0], 8u);
}

TEST_F(DensityArenaTest, EveryWriteRestartsTheDebounceSoADragCostsOneEncode) {
    ASSERT_EQ(acquire(arena, 8), AcquireStatus::Acquired);

    // Two seconds of dragging at 60 Hz. Without the restart this would queue an
    // encode roughly every 15 frames -- eight of them, of the most expensive
    // stage in the chain, for one gesture.
    for (uint32_t frame = 0; frame < 120; ++frame) {
        arena.markWritten(8);
        arena.tick();

        std::vector<uint32_t> mid;
        arena.collectEncodeCandidates(false, mid);
        ASSERT_TRUE(mid.empty()) << "Fired mid-drag at frame " << frame;
    }

    advance(arena, 15);
    std::vector<uint32_t> after;
    arena.collectEncodeCandidates(false, after);
    EXPECT_EQ(after.size(), 1u) << "...and exactly one once the gesture ends.";
}

TEST_F(DensityArenaTest, PressureOverridesTheDebounceButNeverAPin) {
    ASSERT_EQ(acquire(arena, 8), AcquireStatus::Acquired);
    arena.markWritten(8);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(true, candidates);
    ASSERT_EQ(candidates.size(), 1u) << "Under pressure the debounce is skipped.";

    // A pin is the user holding a gizmo over this chunk. Encoding it now pays
    // the most expensive stage for a result that is stale before it lands, and
    // the arena would rather refuse the acquire.
    ASSERT_TRUE(arena.pin(8));
    arena.collectEncodeCandidates(true, candidates);
    EXPECT_TRUE(candidates.empty()) << "A pin outranks pressure.";

    ASSERT_TRUE(arena.unpin(8));
    arena.collectEncodeCandidates(true, candidates);
    EXPECT_EQ(candidates.size(), 1u);
}

TEST_F(DensityArenaTest, NoMoreThanMaxEncodesPerTickAreOffered) {
    // The cap is not throughput tuning: VoxelEncoder has one bitstream buffer
    // and one scratch set, so two concurrent encodes corrupt each other and the
    // corruption surfaces as a decode failure elsewhere, minutes later.
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i);
    }
    advance(arena, 20);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(false, candidates);
    EXPECT_EQ(candidates.size(), 1u) << "maxEncodesPerTick defaults to 1 for a reason.";

    DensityArena wider;
    DensityArenaConfig cfg = smallArena();
    cfg.maxEncodesPerTick = 3;
    wider.initialize(cfg);
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(wider, i), AcquireStatus::Acquired);
        wider.markWritten(i);
    }
    advance(wider, 20);
    wider.collectEncodeCandidates(false, candidates);
    EXPECT_EQ(candidates.size(), 3u);
}

TEST_F(DensityArenaTest, ACleanChunkIsNeverAnEncodeCandidate) {
    ASSERT_EQ(acquire(arena, 8), AcquireStatus::Acquired);
    advance(arena, 50);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(true, candidates);
    EXPECT_TRUE(candidates.empty())
        << "Freshly decoded density already matches its bitstream; re-encoding it "
           "is the most expensive no-op available.";
}

// ===========================================================================
// 5. LIFECYCLE
// ===========================================================================

TEST_F(DensityArenaTest, ResetDropsEverything) {
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i);
        ASSERT_TRUE(arena.pin(i));
    }
    ASSERT_EQ(arena.stats().slotsInUse, 3u);

    arena.reset();

    EXPECT_EQ(arena.stats().slotsInUse, 0u);
    EXPECT_EQ(arena.stats().freeSlots, 4u);
    EXPECT_EQ(arena.stats().dirtySlots, 0u);
    EXPECT_EQ(arena.stats().pinnedSlots, 0u);
    for (uint32_t i = 0; i < 3; ++i) EXPECT_FALSE(arena.isResident(i));
}

TEST_F(DensityArenaTest, OperationsOnANonResidentChunkAreRefusedNotIgnored) {
    EXPECT_EQ(arena.slotOf(42), kInvalidSlot);
    EXPECT_FALSE(arena.isResident(42));
    EXPECT_FALSE(arena.pin(42));
    EXPECT_FALSE(arena.unpin(42));
    EXPECT_EQ(arena.pinCount(42), 0u);
    EXPECT_FALSE(arena.isDirty(42));

    uint64_t gen = 0;
    EXPECT_FALSE(arena.beginEncode(42, gen));

    arena.markWritten(42);   // must not create residency as a side effect
    EXPECT_FALSE(arena.isResident(42));
    EXPECT_EQ(arena.stats().slotsInUse, 0u);
}

TEST_F(DensityArenaTest, ResidentListIsEveryOccupiedSlotSorted) {
    ASSERT_EQ(acquire(arena, 30), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 10), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 20), AcquireStatus::Acquired);

    std::vector<uint32_t> resident;
    arena.collectResident(resident);
    ASSERT_EQ(resident.size(), 3u);
    EXPECT_EQ(resident[0], 10u);
    EXPECT_EQ(resident[1], 20u);
    EXPECT_EQ(resident[2], 30u);
}

// ===========================================================================
// SOURCE TAGGING: PROCEDURAL DENSITY IS NOT USER DATA
//
// The arena's one rule protects the only copy of USER data. Until source
// tagging it had no way to tell user data from anything else, so it protected
// everything -- correct, and expensive in the one direction that matters most:
// nearly all of the world's density is the evaluated CSG stack, which the scene
// file already describes exactly.
//
// These tests pin the two claims that follow from splitting the axes:
//
//   * A dirty PROCEDURAL slot is evictable, and taking it is a DISCARD -- the
//     density is thrown away, no encode, no bytes in the save file.
//   * A dirty EDITED slot is exactly as untouchable as every dirty slot used to
//     be. Nothing about the safety rule was relaxed; it was narrowed to the set
//     it was always meant to cover.
//
// And one that is easy to get backwards: the tag is STICKY. A procedural write
// landing on a chunk that already holds a sculpt stroke does not hand the
// chunk back to the discard path -- the stroke is still in those voxels, mixed
// into the same bytes, with nothing left that could separate them.
// ===========================================================================

namespace {
    /// acquire(), reporting whether the displaced chunk's density was thrown
    /// away rather than left behind in a bitstream.
    AcquireStatus acquireReportingDiscard(DensityArena& arena, uint32_t macro,
                                          uint32_t& outEvicted, bool& outDiscarded) {
        uint32_t slot = 0;
        return arena.acquire(macro, slot, outEvicted, &outDiscarded);
    }
} // namespace

TEST_F(DensityArenaTest, ProceduralWritesDoNotMakeAChunkEdited) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);

    arena.markWritten(7, WriteSource::Procedural);
    EXPECT_TRUE(arena.isDirty(7))   << "a procedural write is still a write; the slot differs from its bitstream";
    EXPECT_FALSE(arena.isEdited(7)) << "nothing irreproducible was written";
    EXPECT_EQ(arena.stats().editedSlots, 0u);
}

TEST_F(DensityArenaTest, TheDefaultWriteSourceIsTheOneThatCannotLoseData) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);

    // No source argument at all. The default has to be UserEdit: a caller that
    // forgets then pays bytes it did not have to, and the opposite default
    // would silently discard a brush stroke.
    arena.markWritten(7);
    EXPECT_TRUE(arena.isEdited(7));
}

TEST_F(DensityArenaTest, AProceduralChunkIsNeverAnEncodeCandidate) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::Procedural);
    advance(arena, 60);   // long past any debounce

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(/*underPressure*/ false, candidates);
    EXPECT_TRUE(candidates.empty());

    // ...and pressure does not change it. Pressure overrides the DEBOUNCE; it
    // cannot make a chunk worth storing that is not.
    arena.collectEncodeCandidates(/*underPressure*/ true, candidates);
    EXPECT_TRUE(candidates.empty())
        << "an unedited chunk was offered to the encoder, which would spend the most "
           "expensive stage in the pipeline reproducing what the scene already says";
}

// ===========================================================================
// 5b. THE HYBRID RULE, AND THE THIRD KIND OF WRITE
//
// The test above is about the SAVE FILE and stays true: reproducible density must
// never be encoded on its way to the disk. Shift 21 added a flag that made it a
// banking candidate anyway, on the theory that a decode beats a CSG
// re-evaluation; §0.12.10 measured 7 decodes out of 7,669 recoveries and the flag
// is gone. What replaces it is not a cheaper version of the same idea -- it is a
// different POPULATION:
//
//   procedural  discarded, always. No codec, no L2, no bytes.
//   voxelized   banked, always. Its CSG primitives have been DESTROYED.
//
// So the question the arena asks stopped being "is this worth caching" and became
// "can anything rebuild this", which is the one it could always answer.
// ===========================================================================

TEST_F(DensityArenaTest, AProceduralChunkIsNeverOfferedToTheEncoderAtAll) {
    arena.initialize(smallArena());

    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::Procedural);
    advance(arena, 60);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(/*underPressure*/ true, candidates);
    EXPECT_TRUE(candidates.empty())
        << "live CSG density reached the encoder. §0.12.10 measured that costing the "
           "pipeline's most expensive stage and returning 0.09%";

    // ...and it is still discardable, which is what makes the discard cheap: the
    // scene describes it exactly.
    EXPECT_FALSE(arena.isIrreproducible(7));
    EXPECT_TRUE(arena.hasEvictableSlot());
    EXPECT_TRUE(arena.validateIndices());
}

TEST_F(DensityArenaTest, AVoxelizedChunkIsBankedAndIsNeverDiscarded) {
    arena.initialize(smallArena());

    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::Voxelized);
    advance(arena, 60);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(/*underPressure*/ false, candidates);
    ASSERT_EQ(candidates.size(), 1u)
        << "a voxelized chunk was not offered to the encoder, so it can never reach L2 -- "
           "and its CSG is gone, so it cannot be rebuilt either. That is density lost.";
    EXPECT_EQ(candidates[0], 7u);

    // ⚠️ THE HALF THAT IS ABOUT DATA. Voxelized is not a routing hint: nothing can
    // rebuild this chunk, so the ONE RULE has to cover it exactly as it covers a
    // brush stroke. If this ever reads false, an eviction throws the layer away.
    EXPECT_TRUE(arena.isIrreproducible(7));
    EXPECT_TRUE(arena.isVoxelized(7));

    // ...and it is NOT `edited`, which is what keeps a voxelized layer out of the
    // save file's per-chunk durable tier. Same bytes, different destination.
    EXPECT_FALSE(arena.isEdited(7));
    EXPECT_TRUE(arena.validateIndices());
}

TEST_F(DensityArenaTest, VoxelizedIsStickyAgainstALaterProceduralWrite) {
    arena.initialize(smallArena());

    ASSERT_EQ(acquire(arena, 4), AcquireStatus::Acquired);
    arena.markWritten(4, WriteSource::Voxelized);
    arena.markWritten(4, WriteSource::Procedural);

    // If the second write cleared the flag the chunk would become discardable --
    // and there is no CSG left to rebuild it from, so the discard would be final.
    EXPECT_TRUE(arena.isVoxelized(4));
    EXPECT_TRUE(arena.isIrreproducible(4));
    EXPECT_TRUE(arena.validateIndices());
}

// ⚠️ THE ORDER BETWEEN THE TWO IRREPRODUCIBLE KINDS IS A SAFETY PROPERTY.
//
// One encode may be in flight at a time (the encoder is not reentrant, design.md
// R4). A voxelize pass produces THOUSANDS of dirty voxelized chunks at once while
// a brush stroke produces a handful, so an unordered candidate set would leave the
// one chunk holding the only copy of the stroke queued behind an arbitrary number
// of bulk encodes. Same argument §0.12.7 made about procedural banking.
TEST_F(DensityArenaTest, AnEditedChunksEncodeOutranksTheVoxelizeBacklog) {
    DensityArenaConfig cfg = smallArena();
    cfg.maxEncodesPerTick = 1;
    arena.initialize(cfg);

    // Three voxelized chunks acquired and written FIRST, so the edited one is
    // last in every arrival order the index could have.
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::Voxelized);
    }
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);                       // the brush stroke
    ASSERT_TRUE(arena.isEdited(3));

    advance(arena, 60);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates(/*underPressure*/ true, candidates);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0], 3u)
        << "a voxelize bulk encode was offered ahead of the chunk holding the only copy "
           "of user data";

    // Once the stroke is clean, the backlog gets its turn -- deferral, not
    // exclusion. A deferral that never expires is an exclusion, and would mean a
    // voxelize pass could not finish in a world with anything sculpted in it.
    uint64_t generation = 0;
    ASSERT_TRUE(arena.beginEncode(3, generation));
    arena.endEncode(3, generation, true);
    ASSERT_FALSE(arena.isDirty(3));

    arena.collectEncodeCandidates(/*underPressure*/ true, candidates);
    ASSERT_EQ(candidates.size(), 1u) << "the voxelize backlog never became eligible";
    EXPECT_LT(candidates[0], 3u);
    EXPECT_TRUE(arena.validateIndices());
}

// ===========================================================================
// 5c. THE SECTOR BATCH -- §0.12.10's TWO ORDERS OF MAGNITUDE, AS ARITHMETIC
//
// maxEncodesPerTick is 1 and cannot be raised (design.md R4). What the batch
// raises is how much ONE encode carries, so the property under test is that a
// single collection returns a whole sector's worth rather than one chunk.
// ===========================================================================

namespace {
    /// A stand-in for the pager's real mapping: chunks 0..63 are sector 0, 64..127
    /// sector 1, and so on. Enough to test the grouping, which is all the arena
    /// does -- it is deliberately key-agnostic and never derives this itself.
    uint32_t fakeSectorOf(uint32_t macroIdx) { return macroIdx / kPagesPerSector; }
}

TEST_F(DensityArenaTest, OneCollectionReturnsAWholeSectorRatherThanOneChunk) {
    DensityArenaConfig cfg;
    cfg.slotCount = 200;
    cfg.encodeDebounceTicks = 1;
    arena.initialize(cfg);

    // Sector 1's chunks, interleaved with sector 0's so that neither a contiguous
    // arrival order nor the index's own order could produce the answer by luck.
    for (uint32_t i = 0; i < 8; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::Voxelized);

        const uint32_t sibling = kPagesPerSector + i;
        ASSERT_EQ(acquire(arena, sibling), AcquireStatus::Acquired);
        arena.markWritten(sibling, WriteSource::Voxelized);
    }
    advance(arena, 60);

    uint32_t sectorKey = kInvalidSector;
    WriteSource cls = WriteSource::UserEdit;
    std::vector<uint32_t> batch;
    arena.collectSectorEncodeCandidates(/*underPressure*/ false, fakeSectorOf,
                                        sectorKey, cls, batch);

    ASSERT_NE(sectorKey, kInvalidSector);
    EXPECT_EQ(cls, WriteSource::Voxelized);
    ASSERT_EQ(batch.size(), 8u)
        << "the batch did not gather the seed's whole sector, so one encode still carries "
           "a fraction of what the codec was built for";

    // ⚠️ EVERY MEMBER IN THE SEED'S SECTOR, AND ASCENDING. The codec pairs
    // container index i with the i-th SET BIT of the occupancy, so an unsorted or
    // mixed batch decodes real geometry into other chunks' cells.
    for (size_t i = 0; i < batch.size(); ++i) {
        EXPECT_EQ(fakeSectorOf(batch[i]), sectorKey);
        if (i) EXPECT_LT(batch[i - 1], batch[i]) << "the batch is not in slot order";
    }
    EXPECT_TRUE(arena.validateIndices());
}

TEST_F(DensityArenaTest, ABatchNeverMixesTheTwoClassesInOneSector) {
    DensityArenaConfig cfg;
    cfg.slotCount = 64;
    cfg.encodeDebounceTicks = 1;
    arena.initialize(cfg);

    // One sector holding both a brush stroke and voxelized bulk. Their bytes go to
    // different tiers, and one put() cannot file both -- so a mixed batch would
    // either store the stroke in the sector cache or the bulk in the save.
    for (uint32_t i = 0; i < 6; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, (i % 2) ? WriteSource::UserEdit : WriteSource::Voxelized);
    }
    advance(arena, 60);

    uint32_t sectorKey = kInvalidSector;
    WriteSource cls = WriteSource::Procedural;
    std::vector<uint32_t> batch;
    arena.collectSectorEncodeCandidates(/*underPressure*/ false, fakeSectorOf,
                                        sectorKey, cls, batch);

    ASSERT_FALSE(batch.empty());
    EXPECT_EQ(cls, WriteSource::UserEdit) << "the edited half must seed first";
    for (const uint32_t macroIdx : batch) {
        EXPECT_TRUE(arena.isEdited(macroIdx))
            << "chunk " << macroIdx << " is voxelized and joined an edited batch; its bytes "
               "would be written to the save file per chunk";
    }
    EXPECT_EQ(batch.size(), 3u);
    EXPECT_TRUE(arena.validateIndices());
}

TEST_F(DensityArenaTest, ADirtyProceduralChunkIsEvictedByBeingDiscarded) {
    // Fill the arena with dirty procedural chunks: under the old rule every one
    // of these was ineligible and the next acquire would have returned Full.
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::Procedural);
        ASSERT_TRUE(arena.isDirty(i));
    }
    EXPECT_TRUE(arena.hasEvictableSlot());

    uint32_t evicted = UINT32_MAX;
    bool discarded = false;
    ASSERT_EQ(acquireReportingDiscard(arena, 99, evicted, discarded), AcquireStatus::Acquired);

    EXPECT_NE(evicted, UINT32_MAX);
    EXPECT_TRUE(discarded) << "the victim was dirty, so its density was thrown away -- the caller "
                              "has to know that, because it means somebody must rebuild the chunk "
                              "rather than decode it";
    EXPECT_EQ(arena.stats().uneditedDiscards, 1u);
    EXPECT_EQ(arena.stats().dirtyEvictionsRefused, 0u);
}

TEST_F(DensityArenaTest, ADirtyEditedChunkIsStillNeverEvicted) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::UserEdit);
    }

    EXPECT_FALSE(arena.hasEvictableSlot());
    EXPECT_EQ(acquire(arena, 99), AcquireStatus::Full);
    EXPECT_GT(arena.stats().dirtyEvictionsRefused, 0u)
        << "the safety rule did not fire, which is indistinguishable from it not being there";
    EXPECT_EQ(arena.stats().uneditedDiscards, 0u);
}

// The order the victim search prefers, and it is not arbitrary. Discarding a
// procedural chunk costs a CSG re-evaluation next time somebody wants it;
// taking a clean chunk costs a decode of a bitstream that already exists. So a
// clean slot goes first even when a discardable one is nearer the cursor.
TEST_F(DensityArenaTest, CleanSlotsAreTakenBeforeProceduralOnesAreDiscarded) {
    // Slot 0 dirty-procedural, slots 1..3 clean. The eviction cursor starts at
    // 0, so a single-pass search would take the discardable one first.
    ASSERT_EQ(acquire(arena, 0), AcquireStatus::Acquired);
    arena.markWritten(0, WriteSource::Procedural);
    for (uint32_t i = 1; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    }

    uint32_t evicted = UINT32_MAX;
    bool discarded = true;
    ASSERT_EQ(acquireReportingDiscard(arena, 99, evicted, discarded), AcquireStatus::Acquired);

    EXPECT_FALSE(discarded) << "a rebuildable chunk was thrown away while a clean one sat next to it";
    EXPECT_NE(evicted, 0u)  << "the dirty procedural slot was taken first";
    EXPECT_EQ(arena.stats().uneditedDiscards, 0u);
}

TEST_F(DensityArenaTest, EditedIsStickyAcrossLaterProceduralWrites) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);

    arena.markWritten(7, WriteSource::UserEdit);
    ASSERT_TRUE(arena.isEdited(7));

    // A procedural pass over the same chunk -- restoreBaseField + a re-stamp,
    // say. The sculpt is still in those voxels.
    arena.markWritten(7, WriteSource::Procedural);
    EXPECT_TRUE(arena.isEdited(7))
        << "a procedural write cleared the edited tag, which hands somebody's stroke to the discard path";
}

TEST_F(DensityArenaTest, ARecycledSlotDoesNotInheritTheEditedTag) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::UserEdit);

    uint64_t gen = 0;
    ASSERT_TRUE(arena.beginEncode(7, gen));
    arena.endEncode(7, gen, /*ok*/ true);   // clean, and therefore evictable

    // Fill the rest, then force 7 out.
    for (uint32_t i = 1; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 99), AcquireStatus::Acquired);

    ASSERT_FALSE(arena.isResident(7));
    EXPECT_FALSE(arena.isEdited(99))
        << "the newcomer inherited the previous occupant's edited tag, so it would be encoded "
           "and saved for density it never had";
}

// ===========================================================================
// EVICTION BY HEAT, AND THE THREE THINGS IT MUST NOT BECOME
//
// The victim search ranks by lastSeenTick, which the screen-space PageID
// readback refreshes for whatever put a pixel on screen. Four claims, and the
// last two are the ones a plausible implementation gets wrong:
//
//   1. the coldest resident chunk is the one taken;
//   2. visibility keeps a chunk, however long it has been resident;
//   3. going cold does NOT cause an eviction -- capacity does;
//   4. with no visibility signal at all, victims still ROTATE.
// ===========================================================================

TEST_F(DensityArenaTest, TheColdestChunkIsEvictedFirst) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);

    // Chunk 2 is looked at long after the others were acquired. Everything else
    // keeps the tick it came in on.
    advance(arena, 10);
    arena.noteVisible(2);

    advance(arena, 1);
    ASSERT_EQ(acquire(arena, 99), AcquireStatus::Acquired);

    EXPECT_TRUE(arena.isResident(2))
        << "the chunk that was on screen most recently was evicted -- the heatmap is not "
           "reaching the victim search";
    EXPECT_EQ(arena.stats().visibleHits, 1u);
}

TEST_F(DensityArenaTest, ASeenChunkOutlivesEveryChunkAcquiredAfterIt) {
    ASSERT_EQ(acquire(arena, 0), AcquireStatus::Acquired);

    // Chunk 0 is the oldest occupant by a wide margin, and the only one anybody
    // is looking at. Under a pure age policy it would be the first out; under a
    // recency-of-USE policy it is the last.
    for (uint32_t round = 0; round < 3; ++round) {
        advance(arena, 5);
        arena.noteVisible(0);
        ASSERT_EQ(acquire(arena, 100 + round), AcquireStatus::Acquired);
    }

    advance(arena, 5);
    arena.noteVisible(0);
    ASSERT_EQ(acquire(arena, 200), AcquireStatus::Acquired);

    EXPECT_TRUE(arena.isResident(0))
        << "a chunk seen every round was evicted anyway: the policy is ranking by age, not use";
}

// ⚠️ THE ONE THAT SEPARATES THIS FROM FRUSTUM CULLING. A chunk nobody has looked
// at for a very long time stays resident for as long as its slot is not wanted.
// Anything that evicted on "went cold" would pass every other test in this file
// and would throw the world away behind the camera for nothing.
TEST_F(DensityArenaTest, GoingColdDoesNotEvictAnything) {
    ASSERT_EQ(acquire(arena, 0), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 1), AcquireStatus::Acquired);

    arena.noteVisible(0);
    arena.noteVisible(1);

    // Ten thousand ticks with nothing seen. There is room to spare, so nothing
    // may be taken -- there is no "expiry" and there must not be one.
    advance(arena, 10000);

    EXPECT_TRUE(arena.isResident(0));
    EXPECT_TRUE(arena.isResident(1));
    EXPECT_EQ(arena.stats().evictions, 0u)
        << "something was evicted with half the arena free -- eviction is being driven by "
           "coldness rather than by capacity";
}

// ⚠️ THE DEGENERATE CASE, WHICH IS ALSO THE HEADLESS ONE. With no readback
// running every slot carries the same heat, and a search that resolved that by
// taking the lowest-numbered candidate would recycle ONE slot forever while the
// rest sat untouched -- strictly worse than the round robin the heatmap
// replaced. This is not hypothetical: it is what the first version did, and
// RegeneratedEditTest.ADiscardedChunkIsRebuiltByteForByte is what caught it.
TEST_F(DensityArenaTest, WithNoVisibilitySignalVictimsStillRotate) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);

    // Four more acquires into a four-slot arena, and nothing is ever noteVisible.
    // Each must displace a DIFFERENT one of the original occupants.
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, 100 + i), AcquireStatus::Acquired);

    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_FALSE(arena.isResident(i))
            << "chunk " << i << " survived four evictions from a four-slot arena: the victim "
               "search is recycling one slot instead of rotating";
    }
    for (uint32_t i = 0; i < 4; ++i) EXPECT_TRUE(arena.isResident(100 + i));
}

TEST_F(DensityArenaTest, VisibilityForAChunkTheArenaDoesNotHoldIsCounted) {
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);

    arena.noteVisible(3);
    arena.noteVisible(4242);   // never paged in -- the overwhelmingly common case

    EXPECT_EQ(arena.stats().visibleHits, 1u);
    EXPECT_EQ(arena.stats().visibleMisses, 1u)
        << "a miss has to be counted separately, or 'the readback is running and nothing "
           "matches' is indistinguishable from 'the readback is not running'";
}

// ===========================================================================
// THE WORKING SET LOCK -- WHAT STOPS A CAMERA BIGGER THAN THE ARENA FROM
// THRASHING
//
// Heat RANKS candidates. When every resident chunk is on screen, ranking still
// picks one, evicts it, and the next frame asks for it straight back: a
// bake-evict loop that saturates the encoder and the mesher while making no
// progress. The lock turns that into a REFUSAL, which callers that can be
// deferred handle by drawing what they already have.
//
// Four claims, and the third and fourth are the ones that make the lock safe
// rather than merely present.
// ===========================================================================

TEST_F(DensityArenaTest, AVisibleChunkIsNotEvenACandidate) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);

    // Three of the four are on screen right now. Only chunk 3 is not, so it is
    // the only lawful victim however the ranking would otherwise order them.
    arena.noteVisible(0);
    arena.noteVisible(1);
    arena.noteVisible(2);

    ASSERT_EQ(acquire(arena, 99), AcquireStatus::Acquired);

    EXPECT_FALSE(arena.isResident(3)) << "the one unlocked chunk was not the one taken";
    EXPECT_TRUE(arena.isResident(0));
    EXPECT_TRUE(arena.isResident(1));
    EXPECT_TRUE(arena.isResident(2));
    EXPECT_EQ(arena.lockedSlots(), 3u);
}

// ⚠️ THE GRACEFUL DEGRADATION. Every slot on screen means the arena is smaller
// than what the camera can see, and the right answer is to say so rather than
// to evict something that is needed this frame. Full is what the bake and the
// streamer both already know how to handle -- defer, and draw what is cached.
TEST_F(DensityArenaTest, AnArenaFullOfVisibleChunksRefusesRatherThanThrashes) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.noteVisible(i);
    }
    ASSERT_EQ(arena.lockedSlots(), 4u);

    uint32_t slot = 0, evicted = 0;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Full)
        << "a chunk that is on screen this frame was evicted to make room for another; "
           "that is the bake-evict loop the lock exists to stop";

    EXPECT_EQ(arena.stats().evictions, 0u);
    EXPECT_EQ(arena.stats().workingSetRefusals, 1u)
        << "the refusal has to be attributable to the lock, or 'the arena is too small for "
           "the view' is indistinguishable from 'the encodes are not draining'";

    for (uint32_t i = 0; i < 4; ++i) EXPECT_TRUE(arena.isResident(i));
}

// ...and the lock EXPIRES. It is a short window around the last readback, not a
// pin: a chunk that leaves the screen has to become available again, or the
// first full frame would deadlock the arena for the rest of the session.
TEST_F(DensityArenaTest, TheLockExpiresOnceTheChunkStopsBeingSeen) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.noteVisible(i);
    }

    uint32_t slot = 0, evicted = 0;
    ASSERT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Full);

    // The camera turns away: no further noteVisible, and the window passes.
    advance(arena, arena.config().workingSetLockTicks);
    EXPECT_EQ(arena.lockedSlots(), 0u);

    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired)
        << "the lock never expired, so the arena is permanently full of chunks nobody is "
           "looking at any more";
}

// ⚠️ AND THE EDIT PATH GOES THROUGH IT. Refusing a bake costs a frame of coarse
// geometry; refusing an EDIT drops a chunk of a brush stroke, and per the
// arena's one rule the density is the only record of that. So the lock yields
// to the caller that cannot be deferred -- which is also what keeps an edit
// larger than the arena working, since its own passes would otherwise lock
// themselves out.
TEST_F(DensityArenaTest, TheEditPathMayTakeAVisibleChunk) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.noteVisible(i);
    }
    ASSERT_EQ(arena.lockedSlots(), 4u);

    uint32_t slot = 0, evicted = 0;
    EXPECT_EQ(arena.acquire(99, slot, evicted, nullptr, /*ignoreWorkingSetLock*/ true),
              AcquireStatus::Acquired)
        << "an edit was refused a slot because the chunk it would take is on screen; "
           "that drops user work to avoid a frame of re-paging";
    EXPECT_TRUE(arena.isResident(99));
}

// The lock is fed ONLY by visibility. Acquiring, pinning and writing all count
// as use for the ranking, and none of them may lock -- an edit larger than the
// arena writes one pass, unpins it, and needs those slots for the next pass
// within the SAME tick.
TEST_F(DensityArenaTest, AcquiringAndWritingDoNotLockASlot) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::Procedural);
        ASSERT_TRUE(arena.pin(i));
        ASSERT_TRUE(arena.unpin(i));
    }

    EXPECT_EQ(arena.lockedSlots(), 0u)
        << "acquiring or writing a chunk locked it. An edit whose footprint exceeds the "
           "arena would then lock itself out on its second pass and drop the rest of the "
           "brush stroke -- the exact failure the pass-wise edit exists to fix";

    uint32_t slot = 0, evicted = 0;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired);
}

// ===========================================================================
// THE INDICES -- WHAT REPLACED THE LINEAR SCANS, AND WHAT PROVES IT
//
// Shift 17 measured findEvictionVictim() at `8192 slots avg over 58,474
// searches` and left it alone. Shift 18 replaced it, together with the three
// other full passes hiding in the same class -- findFreeSlot(), the
// hasEvictableSlot() probe, and refreshCounters(), which ran on EVERY mutation
// and was quietly the largest of the four.
//
// Two claims have to be tested, and only the first is obvious:
//
//   1. the search is no longer O(slots);
//   2. the numbers it stopped deriving are still RIGHT.
//
// The second is where an index goes wrong. A missed adjustment does not crash
// or return a bad victim -- it makes a counter drift by one, forever, and the
// first symptom is a metrics panel that disagrees with itself some minutes into
// a session. validateIndices() is the brute-force oracle for exactly that.
// ===========================================================================

TEST_F(DensityArenaTest, TheVictimSearchWalksAFewNodesAndNotTheWholeArena) {
    DensityArena big;
    big.initialize(smallArena(/*slots*/ 4096));

    for (uint32_t i = 0; i < 4096; ++i) ASSERT_EQ(acquire(big, i), AcquireStatus::Acquired);
    ASSERT_EQ(big.stats().freeSlots, 0u);

    // Every one of these misses and therefore pays a victim search.
    const uint64_t searchesBefore = big.stats().evictionSearches;
    for (uint32_t i = 0; i < 512; ++i) ASSERT_EQ(acquire(big, 100000 + i), AcquireStatus::Acquired);

    const uint64_t searches = big.stats().evictionSearches - searchesBefore;
    ASSERT_EQ(searches, 512u) << "the searches are not being counted, so the figure below is empty";

    const double avgSteps = double(big.stats().evictionScanSteps) / double(searches);
    EXPECT_LT(avgSteps, 8.0)
        << "the victim search visited " << avgSteps << " slots on average out of 4096. "
           "That is the linear scan back, not an LRU walk -- and it is ~8M slot visits a "
           "second in the editor";
}

TEST_F(DensityArenaTest, AnArenaWithNothingEvictableRefusesWithoutTouchingTheLists) {
    DensityArena big;
    big.initialize(smallArena(/*slots*/ 1024));

    for (uint32_t i = 0; i < 1024; ++i) {
        ASSERT_EQ(acquire(big, i), AcquireStatus::Acquired);
        ASSERT_TRUE(big.pin(i));            // pinned slots are not in the list at all
    }
    EXPECT_FALSE(big.hasEvictableSlot());

    uint32_t slot = 0, evicted = 0;
    const uint64_t stepsBefore = big.stats().evictionScanSteps;
    EXPECT_EQ(big.acquire(9999, slot, evicted), AcquireStatus::Full);
    EXPECT_EQ(big.stats().evictionScanSteps - stepsBefore, 0u)
        << "a fully pinned arena was walked to discover it has no candidates; pinned slots "
           "are supposed to be OUT of the list rather than skipped inside it";
}

// The counters are maintained rather than derived now, so every mutation site
// has to reconcile them. This drives all of them in a shape no single-purpose
// test does -- interleaved, out of order, against a small arena so slots are
// recycled constantly -- and checks the brute-force recount after every step.
TEST_F(DensityArenaTest, EveryMutationKeepsTheCountersAndTheListsExact) {
    DensityArena a;
    a.initialize(smallArena(/*slots*/ 16));

    // A fixed sequence rather than a random one: a failure has to be
    // reproducible from the test name alone.
    uint32_t rng = 12345u;
    auto next = [&rng](uint32_t n) {
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 16) % n;
    };

    std::vector<uint32_t> resident;
    for (uint32_t step = 0; step < 4000; ++step) {
        const uint32_t op    = next(8);
        const uint32_t macro = next(40);

        switch (op) {
            case 0: case 1: case 2: {
                uint32_t slot = 0, evicted = UINT32_MAX;
                if (a.acquire(macro, slot, evicted, nullptr, next(2) == 0) != AcquireStatus::Full) {
                    resident.push_back(macro);
                }
                break;
            }
            case 3: a.markWritten(macro, next(2) ? WriteSource::Procedural : WriteSource::UserEdit); break;
            case 4: a.pin(macro); break;
            case 5: if (a.pinCount(macro) > 0) a.unpin(macro); break;
            case 6: {
                uint64_t gen = 0;
                if (a.beginEncode(macro, gen)) a.endEncode(macro, gen, next(4) != 0);
                break;
            }
            default:
                a.noteVisible(macro);
                if (next(3) == 0) a.tick();
                break;
        }

        ASSERT_TRUE(a.validateIndices())
            << "the indices drifted at step " << step << " (op " << op << ", chunk " << macro << ")";
    }

    // A vacuity guard: a sequence that never filled the arena would prove
    // nothing about the eviction paths this is meant to exercise.
    EXPECT_GT(a.stats().evictions, 100u) << "the workload never put the arena under pressure";
    EXPECT_GT(a.stats().encodesFinished, 0u) << "the encode lifecycle was never driven";
}

// initialize() and reset() rebuild the indices wholesale rather than adjusting
// them, so they are the one path that can leave a stale list behind: the slots
// are wiped but the head still names one of them.
TEST_F(DensityArenaTest, ResetLeavesNoStaleIndexBehind) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::UserEdit);
    }
    ASSERT_FALSE(arena.hasEvictableSlot());

    arena.reset();

    EXPECT_TRUE(arena.validateIndices());
    EXPECT_TRUE(arena.hasEvictableSlot());
    EXPECT_EQ(arena.stats().freeSlots, 4u);

    // ...and the free list really hands slots back out, in order.
    for (uint32_t i = 0; i < 4; ++i) {
        uint32_t slot = 0, evicted = 0;
        ASSERT_EQ(arena.acquire(50 + i, slot, evicted), AcquireStatus::Acquired);
        EXPECT_EQ(slot, i) << "the free list was not refilled in slot order after a reset";
    }
}
