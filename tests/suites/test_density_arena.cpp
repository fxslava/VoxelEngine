#include <gtest/gtest.h>

#include "compute/svo/densityArena.h"

#include <vector>

using namespace compute::svo;

namespace {
    DensityArenaConfig smallArena(uint32_t slots = 4) {
        DensityArenaConfig cfg;
        cfg.slotCount = slots;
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

TEST_F(DensityArenaTest, ResetDropsEverything) {
    for (uint32_t i = 0; i < 3; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        ASSERT_TRUE(arena.pin(i));
    }
    ASSERT_EQ(arena.stats().slotsInUse, 3u);

    arena.reset();

    EXPECT_EQ(arena.stats().slotsInUse, 0u);
    EXPECT_EQ(arena.stats().freeSlots, 4u);
    EXPECT_EQ(arena.stats().pinnedSlots, 0u);
    for (uint32_t i = 0; i < 3; ++i) EXPECT_FALSE(arena.isResident(i));
}

TEST_F(DensityArenaTest, OperationsOnANonResidentChunkAreRefusedNotIgnored) {
    EXPECT_EQ(arena.slotOf(42), kInvalidSlot);
    EXPECT_FALSE(arena.isResident(42));
    EXPECT_FALSE(arena.pin(42));
    EXPECT_FALSE(arena.unpin(42));
    EXPECT_EQ(arena.pinCount(42), 0u);
    EXPECT_FALSE(arena.releaseSlotFor(42));
    EXPECT_EQ(arena.lastSeenTick(42), 0u);

    arena.noteVisible(42);
    EXPECT_EQ(arena.stats().visibleMisses, 1u)
        << "a visibility note for a chunk the arena does not hold was swallowed rather "
           "than counted";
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
    EXPECT_EQ(arena.acquire(99, slot, evicted,  true),
              AcquireStatus::Acquired)
        << "an edit was refused a slot because the chunk it would take is on screen; "
           "that drops user work to avoid a frame of re-paging";
    EXPECT_TRUE(arena.isResident(99));
}

TEST_F(DensityArenaTest, AcquiringAndPinningDoNotLockASlot) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        ASSERT_TRUE(arena.pin(i));
        ASSERT_TRUE(arena.unpin(i));
    }

    EXPECT_EQ(arena.lockedSlots(), 0u)
        << "acquiring or pinning a chunk locked it. An edit whose footprint exceeds the "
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
                if (a.acquire(macro, slot, evicted, next(2) == 0) != AcquireStatus::Full) {
                    resident.push_back(macro);
                }
                break;
            }
            case 3: a.releaseSlotFor(macro); break;
            case 4: a.pin(macro); break;
            case 5: if (a.pinCount(macro) > 0) a.unpin(macro); break;
            case 6: a.collectResident(resident); break;
            default:
                a.noteVisible(macro);
                if (next(3) == 0) a.tick();
                break;
        }

        ASSERT_TRUE(a.validateIndices())
            << "the indices drifted at step " << step << " (op " << op << ", chunk " << macro << ")";
    }

    EXPECT_GT(a.stats().evictions, 100u) << "the workload never put the arena under pressure";
}

TEST_F(DensityArenaTest, ResetLeavesNoStaleIndexBehind) {
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_EQ(acquire(arena, i), AcquireStatus::Acquired);
        ASSERT_TRUE(arena.pin(i));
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
