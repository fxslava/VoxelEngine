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
