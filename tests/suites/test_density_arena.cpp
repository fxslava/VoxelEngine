#include <gtest/gtest.h>

#include "compute/svo/densityArena.h"

#include <vector>

using namespace compute::svo;

namespace {
    DensityArenaConfig smallArena(uint32_t slots = 4, uint32_t debounce = 15) {
        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.encodeDebounceTicks = debounce;
        cfg.maxEncodesPerTick = 1;
        return cfg;
    }

    AcquireStatus acquire(DensityArena& arena, uint32_t macro) {
        uint32_t slot = 0, evicted = 0;
        return arena.acquire(macro, slot, evicted);
    }

    void advance(DensityArena& arena, uint32_t ticks) {
        for (uint32_t i = 0; i < ticks; ++i) arena.tick();
    }

}

class DensityArenaTest : public ::testing::Test {
protected:
    DensityArena arena;
    void SetUp() override { arena.initialize(smallArena()); }
};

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

    uint64_t gen = 0;
    ASSERT_TRUE(arena.beginEncode(7, gen));
    arena.endEncode(7, gen, true);
    ASSERT_FALSE(arena.isDirty(7));

    for (uint32_t i = 10; i < 13; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 20), AcquireStatus::Acquired);

    EXPECT_FALSE(arena.isDirty(20)) << "A fresh acquire starts clean...";
    arena.markWritten(20);
    EXPECT_TRUE(arena.isDirty(20)) << "...and one write must make it dirty.";
}

TEST_F(DensityArenaTest, AFullArenaOfDirtyChunksRefusesToEvictAnything) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i);
    }
    ASSERT_EQ(arena.stats().dirtySlots, 4u);

    uint32_t slot = 0, evicted = UINT32_MAX;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Full)
        << "Evicting any of these would destroy the only copy of its density.";
    EXPECT_EQ(evicted, UINT32_MAX) << "A refused acquire must not have evicted anything.";
    EXPECT_FALSE(arena.isResident(99));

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

TEST_F(DensityArenaTest, AnEditDuringAnEncodeLeavesTheChunkDirtyAfterwards) {
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);

    uint64_t capturedGen = 0;
    ASSERT_TRUE(arena.beginEncode(3, capturedGen));

    arena.markWritten(3);

    arena.endEncode(3, capturedGen, true);

    EXPECT_TRUE(arena.isDirty(3))
        << "The encode captured an older generation, so the newer edit is still "
           "the only copy and the chunk must stay ineligible for eviction.";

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

    ASSERT_TRUE(arena.pin(8));
    arena.collectEncodeCandidates(true, candidates);
    EXPECT_TRUE(candidates.empty()) << "A pin outranks pressure.";

    ASSERT_TRUE(arena.unpin(8));
    arena.collectEncodeCandidates(true, candidates);
    EXPECT_EQ(candidates.size(), 1u);
}

TEST_F(DensityArenaTest, NoMoreThanMaxEncodesPerTickAreOffered) {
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

    arena.markWritten(42);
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

namespace {
    AcquireStatus acquireReportingDiscard(DensityArena& arena, uint32_t macro,
                                          uint32_t& outEvicted, bool& outDiscarded) {
        uint32_t slot = 0;
        return arena.acquire(macro, slot, outEvicted, &outDiscarded);
    }
}

TEST_F(DensityArenaTest, ProceduralWritesDoNotMakeAChunkEdited) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);

    arena.markWritten(7, WriteSource::Procedural);
    EXPECT_TRUE(arena.isDirty(7))   << "a procedural write is still a write; the slot differs from its bitstream";
    EXPECT_FALSE(arena.isEdited(7)) << "nothing irreproducible was written";
    EXPECT_EQ(arena.stats().editedSlots, 0u);
}

TEST_F(DensityArenaTest, TheDefaultWriteSourceIsTheOneThatCannotLoseData) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);

    arena.markWritten(7);
    EXPECT_TRUE(arena.isEdited(7));
}

TEST_F(DensityArenaTest, AProceduralChunkIsNeverAnEncodeCandidate) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::Procedural);
    advance(arena, 60);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates( false, candidates);
    EXPECT_TRUE(candidates.empty());

    arena.collectEncodeCandidates( true, candidates);
    EXPECT_TRUE(candidates.empty())
        << "an unedited chunk was offered to the encoder, which would spend the most "
           "expensive stage in the pipeline reproducing what the scene already says";
}

TEST_F(DensityArenaTest, AProceduralChunkIsNeverOfferedToTheEncoderAtAll) {
    arena.initialize(smallArena());

    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::Procedural);
    advance(arena, 60);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates( true, candidates);
    EXPECT_TRUE(candidates.empty())
        << "live CSG density reached the encoder. §0.12.10 measured that costing the "
           "pipeline's most expensive stage and returning 0.09%";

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
    arena.collectEncodeCandidates( false, candidates);
    ASSERT_EQ(candidates.size(), 1u)
        << "a voxelized chunk was not offered to the encoder, so it can never reach L2 -- "
           "and its CSG is gone, so it cannot be rebuilt either. That is density lost.";
    EXPECT_EQ(candidates[0], 7u);

    EXPECT_TRUE(arena.isIrreproducible(7));
    EXPECT_TRUE(arena.isVoxelized(7));

    EXPECT_FALSE(arena.isEdited(7));
    EXPECT_TRUE(arena.validateIndices());
}

TEST_F(DensityArenaTest, VoxelizedIsStickyAgainstALaterProceduralWrite) {
    arena.initialize(smallArena());

    ASSERT_EQ(acquire(arena, 4), AcquireStatus::Acquired);
    arena.markWritten(4, WriteSource::Voxelized);
    arena.markWritten(4, WriteSource::Procedural);

    EXPECT_TRUE(arena.isVoxelized(4));
    EXPECT_TRUE(arena.isIrreproducible(4));
    EXPECT_TRUE(arena.validateIndices());
}

TEST_F(DensityArenaTest, AnEditedChunksEncodeOutranksTheVoxelizeBacklog) {
    DensityArenaConfig cfg = smallArena();
    cfg.maxEncodesPerTick = 1;
    arena.initialize(cfg);

    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, WriteSource::Voxelized);
    }
    ASSERT_EQ(acquire(arena, 3), AcquireStatus::Acquired);
    arena.markWritten(3);
    ASSERT_TRUE(arena.isEdited(3));

    advance(arena, 60);

    std::vector<uint32_t> candidates;
    arena.collectEncodeCandidates( true, candidates);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0], 3u)
        << "a voxelize bulk encode was offered ahead of the chunk holding the only copy "
           "of user data";

    uint64_t generation = 0;
    ASSERT_TRUE(arena.beginEncode(3, generation));
    arena.endEncode(3, generation, true);
    ASSERT_FALSE(arena.isDirty(3));

    arena.collectEncodeCandidates( true, candidates);
    ASSERT_EQ(candidates.size(), 1u) << "the voxelize backlog never became eligible";
    EXPECT_LT(candidates[0], 3u);
    EXPECT_TRUE(arena.validateIndices());
}

namespace {
    uint32_t fakeSectorOf(uint32_t macroIdx) { return macroIdx / kPagesPerSector; }
}

TEST_F(DensityArenaTest, OneCollectionReturnsAWholeSectorRatherThanOneChunk) {
    DensityArenaConfig cfg;
    cfg.slotCount = 200;
    cfg.encodeDebounceTicks = 1;
    arena.initialize(cfg);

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
    arena.collectSectorEncodeCandidates( false, fakeSectorOf,
                                        sectorKey, cls, batch);

    ASSERT_NE(sectorKey, kInvalidSector);
    EXPECT_EQ(cls, WriteSource::Voxelized);
    ASSERT_EQ(batch.size(), 8u)
        << "the batch did not gather the seed's whole sector, so one encode still carries "
           "a fraction of what the codec was built for";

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

    for (uint32_t i = 0; i < 6; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.markWritten(i, (i % 2) ? WriteSource::UserEdit : WriteSource::Voxelized);
    }
    advance(arena, 60);

    uint32_t sectorKey = kInvalidSector;
    WriteSource cls = WriteSource::Procedural;
    std::vector<uint32_t> batch;
    arena.collectSectorEncodeCandidates( false, fakeSectorOf,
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

TEST_F(DensityArenaTest, CleanSlotsAreTakenBeforeProceduralOnesAreDiscarded) {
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

    arena.markWritten(7, WriteSource::Procedural);
    EXPECT_TRUE(arena.isEdited(7))
        << "a procedural write cleared the edited tag, which hands somebody's stroke to the discard path";
}

TEST_F(DensityArenaTest, ARecycledSlotDoesNotInheritTheEditedTag) {
    ASSERT_EQ(acquire(arena, 7), AcquireStatus::Acquired);
    arena.markWritten(7, WriteSource::UserEdit);

    uint64_t gen = 0;
    ASSERT_TRUE(arena.beginEncode(7, gen));
    arena.endEncode(7, gen,  true);

    for (uint32_t i = 1; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 99), AcquireStatus::Acquired);

    ASSERT_FALSE(arena.isResident(7));
    EXPECT_FALSE(arena.isEdited(99))
        << "the newcomer inherited the previous occupant's edited tag, so it would be encoded "
           "and saved for density it never had";
}

TEST_F(DensityArenaTest, TheColdestChunkIsEvictedFirst) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);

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

TEST_F(DensityArenaTest, GoingColdDoesNotEvictAnything) {
    ASSERT_EQ(acquire(arena, 0), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(arena, 1), AcquireStatus::Acquired);

    arena.noteVisible(0);
    arena.noteVisible(1);

    advance(arena, 10000);

    EXPECT_TRUE(arena.isResident(0));
    EXPECT_TRUE(arena.isResident(1));
    EXPECT_EQ(arena.stats().evictions, 0u)
        << "something was evicted with half the arena free -- eviction is being driven by "
           "coldness rather than by capacity";
}

TEST_F(DensityArenaTest, WithNoVisibilitySignalVictimsStillRotate) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);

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
    arena.noteVisible(4242);

    EXPECT_EQ(arena.stats().visibleHits, 1u);
    EXPECT_EQ(arena.stats().visibleMisses, 1u)
        << "a miss has to be counted separately, or 'the readback is running and nothing "
           "matches' is indistinguishable from 'the readback is not running'";
}

TEST_F(DensityArenaTest, AVisibleChunkIsNotEvenACandidate) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);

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

TEST_F(DensityArenaTest, TheLockExpiresOnceTheChunkStopsBeingSeen) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.noteVisible(i);
    }

    uint32_t slot = 0, evicted = 0;
    ASSERT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Full);

    advance(arena, arena.config().workingSetLockTicks);
    EXPECT_EQ(arena.lockedSlots(), 0u);

    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired)
        << "the lock never expired, so the arena is permanently full of chunks nobody is "
           "looking at any more";
}

TEST_F(DensityArenaTest, TheEditPathMayTakeAVisibleChunk) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        arena.noteVisible(i);
    }
    ASSERT_EQ(arena.lockedSlots(), 4u);

    uint32_t slot = 0, evicted = 0;
    EXPECT_EQ(arena.acquire(99, slot, evicted, nullptr,  true),
              AcquireStatus::Acquired)
        << "an edit was refused a slot because the chunk it would take is on screen; "
           "that drops user work to avoid a frame of re-paging";
    EXPECT_TRUE(arena.isResident(99));
}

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

TEST_F(DensityArenaTest, TheVictimSearchWalksAFewNodesAndNotTheWholeArena) {
    DensityArena big;
    big.initialize(smallArena( 4096));

    for (uint32_t i = 0; i < 4096; ++i) ASSERT_EQ(acquire(big, i), AcquireStatus::Acquired);
    ASSERT_EQ(big.stats().freeSlots, 0u);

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
    big.initialize(smallArena( 1024));

    for (uint32_t i = 0; i < 1024; ++i) {
        ASSERT_EQ(acquire(big, i), AcquireStatus::Acquired);
        ASSERT_TRUE(big.pin(i));
    }
    EXPECT_FALSE(big.hasEvictableSlot());

    uint32_t slot = 0, evicted = 0;
    const uint64_t stepsBefore = big.stats().evictionScanSteps;
    EXPECT_EQ(big.acquire(9999, slot, evicted), AcquireStatus::Full);
    EXPECT_EQ(big.stats().evictionScanSteps - stepsBefore, 0u)
        << "a fully pinned arena was walked to discover it has no candidates; pinned slots "
           "are supposed to be OUT of the list rather than skipped inside it";
}

TEST_F(DensityArenaTest, EveryMutationKeepsTheCountersAndTheListsExact) {
    DensityArena a;
    a.initialize(smallArena( 16));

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

    EXPECT_GT(a.stats().evictions, 100u) << "the workload never put the arena under pressure";
    EXPECT_GT(a.stats().encodesFinished, 0u) << "the encode lifecycle was never driven";
}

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

    for (uint32_t i = 0; i < 4; ++i) {
        uint32_t slot = 0, evicted = 0;
        ASSERT_EQ(arena.acquire(50 + i, slot, evicted), AcquireStatus::Acquired);
        EXPECT_EQ(slot, i) << "the free list was not refilled in slot order after a reset";
    }
}
