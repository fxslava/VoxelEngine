#include <gtest/gtest.h>

#include "compute/memory/meshBudget.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

using compute::memory::MeshBudgetCandidate;
using compute::memory::MeshBudgetCeiling;
using compute::memory::MeshBudgetPlan;
using compute::memory::planMeshBudget;
using compute::svo::SVO_MAX_LODS;

namespace {
MeshBudgetCandidate makeChunk(uint32_t macroIdx, float distance,
                              bool lod0 = true, bool lod1 = true, bool lod2 = true) {
    MeshBudgetCandidate candidate;
    candidate.macroIdx = macroIdx;
    candidate.distance = distance;
    candidate.lodVertices[0] = lod0 ? 7700u : 0u;
    candidate.lodVertices[1] = lod1 ? 1900u : 0u;
    candidate.lodVertices[2] = lod2 ?  480u : 0u;
    return candidate;
}

uint64_t totalVertices(const std::vector<MeshBudgetCandidate>& chunks) {
    uint64_t total = 0;
    for (const auto& chunk : chunks) {
        for (const uint32_t vertices : chunk.lodVertices) total += vertices;
    }
    return total;
}

bool dropped(const MeshBudgetPlan& plan, uint32_t macroIdx, uint32_t lod) {
    return std::any_of(plan.drops.begin(), plan.drops.end(),
                       [&](const compute::memory::MeshBudgetDrop& drop) {
                           return drop.macroIdx == macroIdx && drop.lod == lod;
                       });
}

size_t dropIndex(const MeshBudgetPlan& plan, uint32_t macroIdx, uint32_t lod) {
    for (size_t i = 0; i < plan.drops.size(); ++i) {
        if (plan.drops[i].macroIdx == macroIdx && plan.drops[i].lod == lod) return i;
    }
    return SIZE_MAX;
}

MeshBudgetCeiling ceilingOf(uint64_t budgetVertices) {
    MeshBudgetCeiling ceiling;
    ceiling.budgetVertices = budgetVertices;
    return ceiling;
}

}

// =======================================================================================
// THE RULING. Capacity alone decides what is deleted. Distance decided it for a while --
// a ring table per cascade, and any run whose unit had fallen outside its ring was taken
// on the spot -- and the cost was a treadmill: L1 (32,2,28) published nine times and
// demoted nine times across one 1300-frame trace, in a pool that was never full. These
// four are the tests that make that unconstructible rather than merely switched off.
// =======================================================================================

TEST(MeshBudgetCapacity, DistanceAloneDeletesNothing) {
    // Every one of these is absurdly far away by any band table anyone would write, and
    // the ceiling is unlimited. Under the ring form all but the coarsest block of each
    // went straight in the bin.
    std::vector<MeshBudgetCandidate> chunks = {
        makeChunk(1,     100.0f),
        makeChunk(2,   40000.0f),
        makeChunk(3, 1000000.0f),
    };

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(0));

    EXPECT_TRUE(plan.drops.empty())
        << "something was released with no ceiling to meet, which can only be a distance "
           "rule -- and there is not supposed to be one";
    EXPECT_EQ(plan.verticesAfter, plan.verticesBefore);
    EXPECT_TRUE(plan.withinBudget);
}

TEST(MeshBudgetCapacity, RoomToSpareKeepsEveryCascadeOfADistantChunk) {
    MeshBudgetCandidate distant;
    distant.macroIdx = 9;
    distant.distance = 250000.0f;
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) distant.lodVertices[lod] = 1000u;

    const std::vector<MeshBudgetCandidate> chunks{ distant };

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(1000u * SVO_MAX_LODS));

    EXPECT_TRUE(plan.drops.empty()) << "a full mip chain inside the ceiling was pruned";
    EXPECT_EQ(plan.verticesAfter, 1000ull * SVO_MAX_LODS);
}

TEST(MeshBudgetCapacity, TheCeilingIsExactlyWhereReleasingBegins) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 10; ++i) chunks.push_back(makeChunk(i, 9000.0f));

    const uint64_t held = totalVertices(chunks);

    EXPECT_TRUE(planMeshBudget(chunks, ceilingOf(held)).drops.empty())
        << "sitting exactly on the ceiling is inside it";

    const MeshBudgetPlan over = planMeshBudget(chunks, ceilingOf(held - 1));
    EXPECT_FALSE(over.drops.empty()) << "one vertex over the ceiling freed nothing";
    EXPECT_LE(over.verticesAfter, held - 1);
}

TEST(MeshBudgetCapacity, MovingTheCameraCannotChangeThePlanWhileThereIsRoom) {
    std::vector<MeshBudgetCandidate> nearby;
    std::vector<MeshBudgetCandidate> distant;
    for (uint32_t i = 0; i < 30; ++i) {
        nearby.push_back(makeChunk(i, 10.0f + static_cast<float>(i)));
        distant.push_back(makeChunk(i, 90000.0f + static_cast<float>(i)));
    }

    const uint64_t roomy = totalVertices(nearby) * 2;

    const MeshBudgetPlan a = planMeshBudget(nearby,  ceilingOf(roomy));
    const MeshBudgetPlan b = planMeshBudget(distant, ceilingOf(roomy));

    EXPECT_TRUE(a.drops.empty());
    EXPECT_TRUE(b.drops.empty());
    EXPECT_EQ(a.verticesAfter, b.verticesAfter)
        << "the same cache under the same ceiling planned differently because the camera "
           "was somewhere else";
}


// =======================================================================================
// LRU. Which record pays when the pool really is full.
// =======================================================================================

TEST(MeshBudgetLru, TheColdestRecordPaysFirst) {
    std::vector<MeshBudgetCandidate> chunks;

    // Same distance, same visibility: the epoch is the only thing separating them.
    for (uint32_t i = 0; i < 4; ++i) {
        MeshBudgetCandidate chunk = makeChunk(i, 500.0f);
        chunk.lastUsedTick = 100u + i;
        chunks.push_back(chunk);
    }

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(totalVertices(chunks) / 2));
    ASSERT_FALSE(plan.drops.empty());

    EXPECT_TRUE(dropped(plan, 0, 0)) << "the least recently drawn record kept its LOD0";
    EXPECT_FALSE(dropped(plan, 3, 0))
        << "the most recently drawn record was swept while colder ones held geometry";

    EXPECT_LT(dropIndex(plan, 0, 0), dropIndex(plan, 1, 0));
}

TEST(MeshBudgetLru, ARecordNeverDrawnIsColderThanOneDrawnLongAgo) {
    MeshBudgetCandidate neverDrawn = makeChunk(1, 10.0f);
    neverDrawn.lastUsedTick = 0;

    MeshBudgetCandidate drawnOnce = makeChunk(2, 90000.0f);
    drawnOnce.lastUsedTick = 1;

    const std::vector<MeshBudgetCandidate> chunks{ neverDrawn, drawnOnce };

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(totalVertices(chunks) - 1000));

    EXPECT_TRUE(dropped(plan, 1, 0));
    EXPECT_FALSE(dropped(plan, 2, 0))
        << "a record 90 km away that HAS been drawn paid before one under the camera that "
           "never has -- distance is not supposed to be the key any more";
}

TEST(MeshBudgetLru, DistanceOnlySeparatesRecordsDrawnOnTheSameFrame) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        MeshBudgetCandidate chunk = makeChunk(i, static_cast<float>(i) * 10.0f);
        chunk.lastUsedTick = 77u;
        chunks.push_back(chunk);
    }

    const uint64_t budget = totalVertices(chunks) * 3 / 4;
    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(budget));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_TRUE(dropped(plan, 19, 0));
    EXPECT_FALSE(dropped(plan, 0, 0)) << "the nearest chunk paid before the furthest";
}


// =======================================================================================
// The sweep's own shape: finest cascade first, invisible before visible, and an accurate
// ledger. None of this changed -- it is what capacity pressure has always done.
// =======================================================================================

TEST(MeshBudgetCeilingSweep, MeetsTheBudgetOrSaysItCannot) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 100; ++i) chunks.push_back(makeChunk(i, static_cast<float>(i)));

    const uint64_t before = totalVertices(chunks);
    const uint64_t budget = before / 4;

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(budget));

    EXPECT_EQ(plan.verticesBefore, before);
    EXPECT_LE(plan.verticesAfter, budget) << "the sweep stopped while still over budget";
    EXPECT_TRUE(plan.withinBudget);
}

TEST(MeshBudgetCeilingSweep, SurrendersDistantLod0BeforeAnythingCoarser) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 10.0f));
    }

    const uint64_t budget = totalVertices(chunks) * 3 / 4;
    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(budget));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_LE(plan.verticesAfter, budget);

    for (const auto& drop : plan.drops) {
        EXPECT_EQ(drop.lod, 0u) << "something coarser than LOD0 was taken while LOD0 remained";
        EXPECT_FALSE(drop.evictsChunk);
    }
}

TEST(MeshBudgetCeilingSweep, EvictsWholeChunksOnlyAsALastResort) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 10.0f));
    }

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(3000));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_LE(plan.verticesAfter, 3000u);
    EXPECT_GT(plan.evictions, 0u);

    std::unordered_set<uint32_t> evicted;
    for (const auto& drop : plan.drops) {
        if (drop.evictsChunk) evicted.insert(drop.macroIdx);
    }
    ASSERT_FALSE(evicted.empty());

    uint32_t nearestEvicted = UINT32_MAX;
    for (const uint32_t macroIdx : evicted) nearestEvicted = std::min(nearestEvicted, macroIdx);

    for (uint32_t i = 0; i < nearestEvicted; ++i) {
        EXPECT_EQ(evicted.count(i), 0u) << "chunk " << i << " is nearer than " << nearestEvicted
                                        << " and was evicted anyway";
    }
}

TEST(MeshBudgetCeilingSweep, NoBlockIsDroppedTwice) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 40; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 30.0f));
    }

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(2000));

    std::unordered_set<uint64_t> seen;
    uint64_t freed = 0;

    for (const auto& drop : plan.drops) {
        const uint64_t id = (static_cast<uint64_t>(drop.macroIdx) << 8) | drop.lod;
        EXPECT_TRUE(seen.insert(id).second)
            << "chunk " << drop.macroIdx << " LOD " << drop.lod << " was dropped twice";

        freed += chunks[drop.macroIdx].lodVertices[drop.lod];
    }

    EXPECT_EQ(plan.verticesFreed, freed);
    EXPECT_EQ(plan.verticesBefore, plan.verticesAfter + plan.verticesFreed);
}

TEST(MeshBudgetCeilingSweep, EvictsChunkFlagMarksExactlyTheLastBlock) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 10; ++i) chunks.push_back(makeChunk(i, 1000.0f));

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(1000));
    ASSERT_TRUE(plan.withinBudget);

    std::unordered_map<uint32_t, size_t> lastIndex;
    std::unordered_map<uint32_t, size_t> flaggedIndex;

    for (size_t i = 0; i < plan.drops.size(); ++i) {
        const auto& drop = plan.drops[i];
        lastIndex[drop.macroIdx] = i;

        if (drop.evictsChunk) {
            EXPECT_EQ(flaggedIndex.count(drop.macroIdx), 0u)
                << "chunk " << drop.macroIdx << " was flagged for eviction twice";
            flaggedIndex[drop.macroIdx] = i;
        }
    }

    for (const auto& [macroIdx, index] : flaggedIndex) {
        EXPECT_EQ(index, lastIndex[macroIdx])
            << "chunk " << macroIdx << " was erased before its last block was released";
    }
}

TEST(MeshBudgetCeilingSweep, ReportsFailureRatherThanLoopingOnAnImpossibleBudget) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 5; ++i) chunks.push_back(makeChunk(i, 10.0f));

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(1));

    EXPECT_EQ(plan.verticesAfter, 0u);
    EXPECT_TRUE(plan.withinBudget);
    EXPECT_EQ(plan.drops.size(), 5u * 3u);
}

TEST(MeshBudgetCeilingSweep, AlreadyUnderBudgetDoesNothing) {
    const std::vector<MeshBudgetCandidate> chunks = { makeChunk(1, 10.0f), makeChunk(2, 20.0f) };

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(1000000));

    EXPECT_TRUE(plan.drops.empty());
    EXPECT_EQ(plan.verticesFreed, 0u);
    EXPECT_EQ(plan.verticesAfter, plan.verticesBefore);
}

TEST(MeshBudgetCeilingSweep, PartiallyPopulatedChunksAreCostedAsTheyAre) {
    const std::vector<MeshBudgetCandidate> chunks = {
        makeChunk(1, 10.0f,  false,  true,   true),
        makeChunk(2, 20.0f,  false,  false,  true),
    };

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(0));

    EXPECT_EQ(plan.verticesBefore, 1900ull + 480ull + 480ull);
    EXPECT_TRUE(plan.drops.empty()) << "a block that was never there was dropped";
}

TEST(MeshBudgetCeilingSweep, EmptyInputIsNotACrash) {
    const MeshBudgetPlan plan = planMeshBudget({}, ceilingOf(100));

    EXPECT_TRUE(plan.drops.empty());
    EXPECT_EQ(plan.verticesBefore, 0u);
    EXPECT_TRUE(plan.withinBudget);
}

TEST(MeshBudgetCeilingSweep, TiesBreakDeterministically) {
    std::vector<MeshBudgetCandidate> ascending;
    for (uint32_t i = 0; i < 12; ++i) ascending.push_back(makeChunk(i, 100.0f));

    std::vector<MeshBudgetCandidate> descending(ascending.rbegin(), ascending.rend());

    const MeshBudgetPlan a = planMeshBudget(ascending,  ceilingOf(4000));
    const MeshBudgetPlan b = planMeshBudget(descending, ceilingOf(4000));

    ASSERT_EQ(a.drops.size(), b.drops.size());
    for (size_t i = 0; i < a.drops.size(); ++i) {
        EXPECT_EQ(a.drops[i].macroIdx, b.drops[i].macroIdx) << "drop " << i;
        EXPECT_EQ(a.drops[i].lod,      b.drops[i].lod)      << "drop " << i;
    }
}

namespace {
MeshBudgetCandidate makeSeenChunk(uint32_t macroIdx, float distance, bool visible) {
    MeshBudgetCandidate candidate = makeChunk(macroIdx, distance);
    candidate.visible = visible;
    return candidate;
}

}

TEST(MeshBudgetVisibility, InvisibleChunksAreSurrenderedFirst) {
    std::vector<MeshBudgetCandidate> chunks;

    chunks.push_back(makeSeenChunk(1, 100.0f,  false));
    chunks.push_back(makeSeenChunk(2, 400.0f,  true));

    const MeshBudgetPlan plan =
        planMeshBudget(chunks, ceilingOf(totalVertices(chunks) - 1000u));

    EXPECT_TRUE(dropped(plan, 1, 0))
        << "the invisible chunk kept its LOD0 block while the budget was over";
    EXPECT_FALSE(dropped(plan, 2, 0))
        << "a VISIBLE chunk was evicted while an invisible one still held geometry, which "
           "is Rule B inverted -- and it is what makes the chunk under the camera pop";

    EXPECT_EQ(plan.visibleEvictions, 0u);
    EXPECT_GT(plan.invisibleEvictions, 0u);
}

TEST(MeshBudgetVisibility, InvisibleBlocksGoFinestFirstAcrossAllChunks) {
    std::vector<MeshBudgetCandidate> chunks;
    chunks.push_back(makeSeenChunk(1, 500.0f,  false));
    chunks.push_back(makeSeenChunk(2, 100.0f,  false));

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(1000u));

    const size_t lod0Far  = dropIndex(plan, 1, 0);
    const size_t lod0Near = dropIndex(plan, 2, 0);
    const size_t lod1Far  = dropIndex(plan, 1, 1);
    const size_t lod1Near = dropIndex(plan, 2, 1);

    ASSERT_NE(lod0Far,  SIZE_MAX);
    ASSERT_NE(lod0Near, SIZE_MAX);
    ASSERT_NE(lod1Far,  SIZE_MAX);
    ASSERT_NE(lod1Near, SIZE_MAX);

    EXPECT_LT(lod0Near, lod1Far)
        << "the far chunk's LOD1 block was taken before the near chunk's LOD0. That is "
           "furthest-first over whole chunks, not Rule C -- it sheds the coarse fallback "
           "that keeps the horizon while a 7,700-vertex block nobody can see survives";
    EXPECT_LT(lod0Far, lod1Near);
    EXPECT_LT(lod0Far, lod1Far);
}

TEST(MeshBudgetVisibility, EveryCascadeIsReachableByTheCheapPass) {
    ASSERT_GT(SVO_MAX_LODS, 3u) << "this test assumes a deep chain";

    MeshBudgetCandidate deep;
    deep.macroIdx = 9;
    deep.distance = 50.0f;
    deep.visible  = false;
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) deep.lodVertices[lod] = 1000u;

    const std::vector<MeshBudgetCandidate> chunks{ deep };

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(1000u));

    for (uint32_t lod = 0; lod + 1 < SVO_MAX_LODS; ++lod) {
        EXPECT_TRUE(dropped(plan, 9, lod))
            << "LOD" << lod << " was never surrendered, so the sweep does not reach it";
    }

    uint32_t previous = 0;
    for (const compute::memory::MeshBudgetDrop& drop : plan.drops) {
        EXPECT_GE(drop.lod, previous) << "the sweep went back to a finer cascade";
        previous = drop.lod;
    }
}

TEST(MeshBudgetVisibility, TheVisibleSetIsReachedIntoOnlyWhenNothingElseIsLeftAtThatCascade) {
    std::vector<MeshBudgetCandidate> chunks;
    chunks.push_back(makeSeenChunk(1, 100.0f,  false));
    chunks.push_back(makeSeenChunk(2, 200.0f,  true));

    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(500u));

    EXPECT_GT(plan.invisibleEvictions, 0u);
    EXPECT_GT(plan.visibleEvictions, 0u)
        << "the budget could not be met without touching the visible set, and the plan "
           "reports having touched none of it";

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        size_t lastInvisible = SIZE_MAX;
        size_t firstVisible  = SIZE_MAX;
        for (size_t i = 0; i < plan.drops.size(); ++i) {
            if (plan.drops[i].lod != lod) continue;
            if (plan.drops[i].macroIdx == 1) lastInvisible = i;
            if (plan.drops[i].macroIdx == 2 && firstVisible == SIZE_MAX) firstVisible = i;
        }
        if (lastInvisible == SIZE_MAX || firstVisible == SIZE_MAX) continue;

        EXPECT_LT(lastInvisible, firstVisible)
            << "cascade " << lod << ": a visible block was taken before the invisible "
               "population at that cascade was exhausted";
    }

    uint32_t previous = 0;
    for (const compute::memory::MeshBudgetDrop& drop : plan.drops) {
        EXPECT_GE(drop.lod, previous) << "the sweep went back to a finer cascade";
        previous = drop.lod;
    }
}

TEST(MeshBudgetVisibility, NoVisibilitySignalStillMeetsTheBudget) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 8; ++i) chunks.push_back(makeChunk(i, 100.0f + float(i)));

    const uint64_t budget = totalVertices(chunks) / 4;
    const MeshBudgetPlan plan = planMeshBudget(chunks, ceilingOf(budget));

    EXPECT_TRUE(plan.withinBudget)
        << "with no visibility signal the planner freed nothing and left the cache over "
           "budget, which is an acquire() that returns invalid and a visible hole";
    EXPECT_LE(plan.verticesAfter, budget);
    EXPECT_EQ(plan.visibleEvictions, 0u) << "nothing was marked visible, so nothing can be";
}

TEST(MeshBudgetCapacity, AdaptiveUsesCameraDemandCoverTemperatureAndBytes) {
    auto hot = makeChunk(1,100.f,true,false,false);
    auto cold = makeChunk(2,100.f,true,false,false);
    hot.demanded = cold.demanded = 1;
    hot.lastUsedTick=100;
    cold.lastUsedTick=2;
    hot.covered=1;
    auto ceiling=ceilingOf(7700);
    ceiling.adaptive=true;
    auto droppedFirst=[&] {
        const auto plan=planMeshBudget({cold,hot},ceiling);
        EXPECT_TRUE(plan.withinBudget);
        return plan.drops.at(0).macroIdx;
    };
    EXPECT_EQ(droppedFirst(),1u); // last cover outranks even recent use
    cold.covered=1;
    EXPECT_EQ(droppedFirst(),2u);
    cold.lastUsedTick=100;
    cold.distance=120.f;
    EXPECT_EQ(droppedFirst(),2u);
    hot.lodVertices[0]=15400;
    EXPECT_EQ(droppedFirst(),1u);
    cold.demanded=0;
    EXPECT_EQ(droppedFirst(),2u);
}

TEST(MeshBudgetCapacity, SameCeilingAdaptiveReclaimsOneCostlyRunInsteadOfTwo) {
    auto expensive = makeChunk(1,90.f,true,false,false);
    auto cheapA = makeChunk(2,100.f,true,false,false);
    auto cheapB = makeChunk(3,110.f,true,false,false);
    expensive.lodVertices[0]=15400;
    auto cap=ceilingOf(15400);
    auto before=planMeshBudget({cheapA,cheapB,expensive},cap);
    cap.adaptive=true;
    auto after=planMeshBudget({cheapA,cheapB,expensive},cap);
    EXPECT_EQ(before.verticesFreed,after.verticesFreed);
    EXPECT_EQ(before.drops.size(),2u);
    EXPECT_EQ(after.drops.size(),1u);
    EXPECT_EQ(after.drops.at(0).macroIdx,1u);
    EXPECT_LT(1.f/90.f,1.f/100.f+1.f/110.f);
}
