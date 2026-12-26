// The arena binds chunks to slots and counts pins. It does NOT choose a slot:
// that belongs to the residency policy, which in the engine is the global ledger
// and its planner. The free list, the LRU and the working-set lock are gone with
// the search that used them, and the order they encoded is asserted over the
// planner instead (test_page_residency_planner.cpp).
//
// The policy below is the smallest one that can stand in for the engine's: hand
// out a free slot while there is one, then the lowest slot the arena says is
// evictable. It is deliberately dumber than the real planner -- these tests are
// about what the arena does with the slot it is given.

#include <gtest/gtest.h>

#include "compute/svo/densityArena.h"
#include "compute/svo/coordinatorResidency.h"

#include <vector>

using namespace compute::svo;

namespace {
    DensityArenaConfig smallArena(uint32_t slots = 4) {
        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        return cfg;
    }

    class TestResidency final : public IArenaResidency {
    public:
        DensityArena* arena = nullptr;
        uint32_t      slots = 0;

        std::vector<uint32_t> bound;
        std::vector<uint32_t> unbound;

        uint32_t chooseSlot(uint32_t) override {
            if (!arena) return kInvalidSlot;

            for (uint32_t s = 0; s < slots; ++s) {
                if (!occupied[s]) return s;
            }
            for (uint32_t s = 0; s < slots; ++s) {
                if (arena->mayEvictSlot(s)) return s;
            }
            return kInvalidSlot;
        }

        void onBound(uint32_t macroIdx, uint32_t slot) override {
            occupied[slot] = 1;
            bound.push_back(macroIdx);
        }

        void onUnbound(uint32_t macroIdx, uint32_t slot) override {
            if (slot < occupied.size()) occupied[slot] = 0;
            unbound.push_back(macroIdx);
        }

        void resize(uint32_t n) { slots = n; occupied.assign(n, 0); }

    private:
        std::vector<uint8_t> occupied;
    };
}

class DensityArenaTest : public ::testing::Test {
protected:
    DensityArena  arena;
    TestResidency policy;

    void SetUp() override {
        arena.setResidencyPolicy(&policy);
        policy.arena = &arena;
        policy.resize(4);
        arena.initialize(smallArena());
    }

    AcquireStatus acquire(uint32_t macro) {
        uint32_t slot = 0, evicted = 0;
        return arena.acquire(macro, slot, evicted);
    }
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

TEST_F(DensityArenaTest, ASlotNamesItsTenantSoAPolicyCanSeeItIsAboutToDisplaceOne) {
    uint32_t slot = 0, evicted = 0;
    ASSERT_EQ(arena.acquire(100, slot, evicted), AcquireStatus::Acquired);

    EXPECT_EQ(arena.macroAt(slot), 100u);
    for (uint32_t s = 0; s < 4; ++s) {
        if (s != slot) EXPECT_EQ(arena.macroAt(s), UINT32_MAX) << "slot " << s << " is free";
    }
    EXPECT_EQ(arena.macroAt(4), UINT32_MAX) << "out of range must read as free, not as slot 0";

    ASSERT_TRUE(arena.releaseSlotFor(100));
    EXPECT_EQ(arena.macroAt(slot), UINT32_MAX)
        << "a released slot still names its last tenant, so a policy would read a page the "
           "ledger has already handed on as one it must not touch";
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
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(i), AcquireStatus::Acquired);
    ASSERT_EQ(arena.stats().freeSlots, 0u);

    uint32_t slot = 0, evicted = UINT32_MAX;
    ASSERT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired);

    EXPECT_LT(evicted, 4u) << "Eviction must report the chunk it displaced.";
    EXPECT_FALSE(arena.isResident(evicted));
    EXPECT_TRUE(arena.isResident(99));
    EXPECT_EQ(arena.stats().evictions, 1u);
}

TEST_F(DensityArenaTest, APinnedChunkIsNeverEvictedEvenWhenClean) {
    for (uint32_t i = 0; i < 4; ++i) ASSERT_EQ(acquire(i), AcquireStatus::Acquired);
    for (uint32_t i = 0; i < 4; ++i) ASSERT_TRUE(arena.pin(i));
    ASSERT_EQ(arena.stats().pinnedSlots, 4u);

    EXPECT_EQ(acquire(99), AcquireStatus::Full)
        << "A pinned slot may be being written by a kernel right now.";

    ASSERT_TRUE(arena.unpin(1));
    uint32_t slot = 0, evicted = UINT32_MAX;
    EXPECT_EQ(arena.acquire(99, slot, evicted), AcquireStatus::Acquired);
    EXPECT_EQ(evicted, 1u);
}

TEST_F(DensityArenaTest, PinsAreRefcountedBecauseAnEditAndABakeCanBothHoldOne) {
    ASSERT_EQ(acquire(5), AcquireStatus::Acquired);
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
        ASSERT_EQ(acquire(i), AcquireStatus::Acquired);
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
    ASSERT_EQ(acquire(30), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(10), AcquireStatus::Acquired);
    ASSERT_EQ(acquire(20), AcquireStatus::Acquired);

    std::vector<uint32_t> resident;
    arena.collectResident(resident);
    ASSERT_EQ(resident.size(), 3u);
    EXPECT_EQ(resident[0], 10u);
    EXPECT_EQ(resident[1], 20u);
    EXPECT_EQ(resident[2], 30u);
}

TEST_F(DensityArenaTest, VisibilityForAChunkTheArenaDoesNotHoldIsCounted) {
    ASSERT_EQ(acquire(3), AcquireStatus::Acquired);

    arena.noteVisible(3);
    arena.noteVisible(4242);

    EXPECT_EQ(arena.stats().visibleHits, 1u);
    EXPECT_EQ(arena.stats().visibleMisses, 1u)
        << "a miss has to be counted separately, or 'the readback is running and nothing "
           "matches' is indistinguishable from 'the readback is not running'";
}

TEST_F(DensityArenaTest, EveryMutationKeepsTheCountersAndTheListsExact) {
    DensityArena  a;
    TestResidency churnPolicy;
    a.setResidencyPolicy(&churnPolicy);
    churnPolicy.arena = &a;
    churnPolicy.resize(16);
    a.initialize(smallArena(16));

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
                if (a.acquire(macro, slot, evicted) != AcquireStatus::Full) {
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
        ASSERT_EQ(acquire(i), AcquireStatus::Acquired);
        ASSERT_TRUE(arena.pin(i));
    }
    ASSERT_FALSE(arena.hasEvictableResident());

    arena.reset();
    policy.resize(4);

    EXPECT_TRUE(arena.validateIndices());
    EXPECT_EQ(arena.stats().freeSlots, 4u);
    EXPECT_EQ(arena.stats().pinnedSlots, 0u);

    for (uint32_t i = 0; i < 4; ++i) {
        uint32_t slot = 0, evicted = 0;
        ASSERT_EQ(arena.acquire(50 + i, slot, evicted), AcquireStatus::Acquired)
            << "a reset arena refused a chunk, so a stale binding outlived the reset";
        EXPECT_FALSE(arena.isResident(i)) << "chunk " << i << " survived the reset";
    }
}

TEST_F(DensityArenaTest, CoordinatorRefusesConflictingTenantBeforeMutation) {
    // Simulate a missed revoke by binding the arena under a separate policy.
    ASSERT_EQ(acquire(3), AcquireStatus::Acquired);
    ASSERT_EQ(arena.macroAt(0), 3u);
    compute::memory::UnifiedPagePool pool;
    pool.adopt(0, 1);
    SvoManager svo;
    GlobalPageManager pages;
    ASSERT_TRUE(pages.initialize(&svo, &pool, {1}));
    CoordinatorResidency coordinator;
    ASSERT_TRUE(coordinator.initialize(&arena, &pages, 4, 1, 1));
    std::vector<PageOperation> ops;
    ASSERT_EQ(pages.planResidency({makePageKey(1,0,0,0)}, 1, ops), 1u);
    arena.setResidencyPolicy(&coordinator);
    EXPECT_EQ(acquire(1), AcquireStatus::Full);
    EXPECT_EQ(coordinator.stats().desyncs, 1u);
    EXPECT_EQ(coordinator.stats().refusals, 1u);
    EXPECT_EQ(coordinator.stats().grants, 0u);
    EXPECT_EQ(coordinator.stats().planned, 0u);
    EXPECT_EQ(arena.macroAt(0), 3u);
    EXPECT_EQ(arena.slotOf(1), kInvalidSlot);
    EXPECT_EQ(arena.stats().evictions, 0u);
    arena.setResidencyPolicy(&policy);
    pages.destroy();
    pool.destroy();
}
