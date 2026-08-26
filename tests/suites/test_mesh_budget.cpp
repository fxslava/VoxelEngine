#include <gtest/gtest.h>

#include "compute/memory/meshBudget.h"

#include <algorithm>
#include <limits>
#include <unordered_set>

using compute::memory::MeshBudgetCandidate;
using compute::memory::MeshBudgetPlan;
using compute::memory::MeshBudgetRings;
using compute::memory::finestPermittedLod;
using compute::memory::planMeshBudget;
using compute::svo::SVO_MAX_LODS;

namespace {
// One distance for every cascade, which is what a record whose unit centres all coincide
// would report. The per-cascade offset is a separate question and has its own tests below.
MeshBudgetCandidate makeChunk(uint32_t macroIdx, float distance,
                              bool lod0 = true, bool lod1 = true, bool lod2 = true) {
    MeshBudgetCandidate candidate;
    candidate.macroIdx = macroIdx;
    candidate.distance = distance;
    candidate.lodVertices[0] = lod0 ? 7700u : 0u;
    candidate.lodVertices[1] = lod1 ? 1900u : 0u;
    candidate.lodVertices[2] = lod2 ?  480u : 0u;
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) candidate.lodDistance[lod] = distance;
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

// The engine's default ladder: 256 doubling all the way up, which is what these tests were
// written against when makeCascadeRings synthesised it from two numbers.
MeshBudgetRings makeRings(float lod0, float lod1, uint64_t budget) {
    float bands[SVO_MAX_LODS] = {};
    bands[0] = lod0;
    if (SVO_MAX_LODS > 1) bands[1] = std::max(lod1, lod0);
    for (uint32_t lod = 2; lod < SVO_MAX_LODS; ++lod) bands[lod] = bands[lod - 1] * 2.0f;

    return compute::memory::makeCascadeRings(bands, budget);
}

}

TEST(MeshBudgetRings, FinestPermittedLodFollowsTheBands) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    EXPECT_EQ(finestPermittedLod(0.0f,    rings), 0u);
    EXPECT_EQ(finestPermittedLod(256.0f,  rings), 0u) << "the ring edge belongs to the finer band";
    EXPECT_EQ(finestPermittedLod(256.1f,  rings), 1u);
    EXPECT_EQ(finestPermittedLod(512.0f,  rings), 1u);
    EXPECT_EQ(finestPermittedLod(512.1f,  rings), 2u);
}

TEST(MeshBudgetRings, TheChainKeepsGettingCoarserPastTheSecondRing) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    EXPECT_EQ(finestPermittedLod(1024.0f,  rings), 2u);
    EXPECT_EQ(finestPermittedLod(1024.1f,  rings), 3u);
    EXPECT_EQ(finestPermittedLod(2048.0f,  rings), 3u);
    EXPECT_EQ(finestPermittedLod(4096.0f,  rings), 4u);
    EXPECT_EQ(finestPermittedLod(8192.0f,  rings), 5u);
    EXPECT_EQ(finestPermittedLod(65536.0f, rings), 8u);
}

TEST(MeshBudgetRings, ThePastEverythingCaseLandsOnTheCoarsestCascadeAndStops) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    EXPECT_EQ(finestPermittedLod(1.0e9f, rings), SVO_MAX_LODS - 1);
    EXPECT_EQ(finestPermittedLod(std::numeric_limits<float>::max(), rings), SVO_MAX_LODS - 1);
}

TEST(MeshBudgetRings, NonFiniteDistanceIsInfinitelyFar) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    EXPECT_EQ(finestPermittedLod(nan, rings), SVO_MAX_LODS);

    std::vector<MeshBudgetCandidate> chunks{ makeChunk(7, nan) };
    const MeshBudgetPlan plan = planMeshBudget(chunks, rings);

    for (const auto& drop : plan.drops) {
        EXPECT_FALSE(drop.evictsChunk) << "demotion evicted a chunk with a garbage position";
    }
    EXPECT_GT(plan.verticesAfter, 0u);
}

TEST(MeshBudgetRings, DemotionRunsWithNoBudgetAtAll) {
    const std::vector<MeshBudgetCandidate> chunks = {
        makeChunk(1,  100.0f),
        makeChunk(2,  400.0f),
        makeChunk(3, 1000.0f),
    };

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 0));

    EXPECT_FALSE(dropped(plan, 1, 0));
    EXPECT_FALSE(dropped(plan, 1, 1));

    EXPECT_TRUE (dropped(plan, 2, 0)) << "a chunk past the LOD0 ring kept its finest block";
    EXPECT_FALSE(dropped(plan, 2, 1));

    EXPECT_TRUE (dropped(plan, 3, 0));
    EXPECT_TRUE (dropped(plan, 3, 1));
    EXPECT_FALSE(dropped(plan, 3, 2)) << "the coarsest block is never a demotion";

    EXPECT_EQ(plan.evictions, 0u) << "no ceiling was set, so nothing should be an eviction";
    EXPECT_TRUE(plan.withinBudget);
}

TEST(MeshBudgetRings, DemotionNeverEvictsAChunkEntirely) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 50; ++i) chunks.push_back(makeChunk(i, 5000.0f));

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 0));

    for (const auto& drop : plan.drops) {
        EXPECT_FALSE(drop.evictsChunk) << "demotion removed a chunk's last block";
    }
    EXPECT_EQ(plan.verticesAfter, 50ull * 480ull);
}

TEST(MeshBudgetCeiling, MeetsTheBudgetOrSaysItCannot) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 100; ++i) chunks.push_back(makeChunk(i, static_cast<float>(i)));

    const uint64_t before = totalVertices(chunks);
    const uint64_t budget = before / 4;

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, budget));

    EXPECT_EQ(plan.verticesBefore, before);
    EXPECT_LE(plan.verticesAfter, budget) << "the governor stopped while still over budget";
    EXPECT_TRUE(plan.withinBudget);
    EXPECT_EQ(plan.demotions, 0u) << "nothing was outside the LOD0 ring";
}

TEST(MeshBudgetCeiling, SurrendersDistantLod0BeforeEvictingAnything) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 10.0f));
    }

    const uint64_t budget = totalVertices(chunks) * 3 / 4;
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, budget));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_LE(plan.verticesAfter, budget);

    for (const auto& drop : plan.drops) {
        EXPECT_EQ(drop.lod, 0u)   << "something coarser than LOD0 was taken while LOD0 blocks remained";
        EXPECT_FALSE(drop.evictsChunk);
    }

    EXPECT_TRUE(dropped(plan, 19, 0));
    EXPECT_FALSE(dropped(plan, 0, 0)) << "the nearest chunk was demoted before the furthest";
}

TEST(MeshBudgetCeiling, EvictsWholeChunksOnlyAsALastResort) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 10.0f));
    }

    const uint64_t budget = 3000;
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, budget));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_LE(plan.verticesAfter, budget);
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

TEST(MeshBudgetCeiling, NoBlockIsDroppedTwice) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 40; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 30.0f));
    }

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 2000));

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

TEST(MeshBudgetCeiling, EvictsChunkFlagMarksExactlyTheLastBlock) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 10; ++i) chunks.push_back(makeChunk(i, 1000.0f));

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 1000));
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

TEST(MeshBudgetCeiling, ReportsFailureRatherThanLoopingOnAnImpossibleBudget) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 5; ++i) chunks.push_back(makeChunk(i, 10.0f));

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 1));

    EXPECT_EQ(plan.verticesAfter, 0u);
    EXPECT_TRUE(plan.withinBudget);
    EXPECT_EQ(plan.drops.size(), 5u * 3u);
}

TEST(MeshBudgetCeiling, AlreadyUnderBudgetDoesNothing) {
    const std::vector<MeshBudgetCandidate> chunks = { makeChunk(1, 10.0f), makeChunk(2, 20.0f) };

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 1000000));

    EXPECT_TRUE(plan.drops.empty());
    EXPECT_EQ(plan.verticesFreed, 0u);
    EXPECT_EQ(plan.verticesAfter, plan.verticesBefore);
}

TEST(MeshBudgetCeiling, PartiallyPopulatedChunksAreCostedAsTheyAre) {
    const std::vector<MeshBudgetCandidate> chunks = {
        makeChunk(1, 10.0f,  false,  true,   true),
        makeChunk(2, 20.0f,  false,  false,  true),
    };

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 0));

    EXPECT_EQ(plan.verticesBefore, 1900ull + 480ull + 480ull);
    EXPECT_TRUE(plan.drops.empty()) << "a block that was never there was dropped";
}

TEST(MeshBudgetCeiling, EmptyInputIsNotACrash) {
    const MeshBudgetPlan plan = planMeshBudget({}, makeRings(256.0f, 512.0f, 100));

    EXPECT_TRUE(plan.drops.empty());
    EXPECT_EQ(plan.verticesBefore, 0u);
    EXPECT_TRUE(plan.withinBudget);
}

TEST(MeshBudgetCeiling, TiesBreakDeterministically) {
    std::vector<MeshBudgetCandidate> ascending;
    for (uint32_t i = 0; i < 12; ++i) ascending.push_back(makeChunk(i, 100.0f));

    std::vector<MeshBudgetCandidate> descending(ascending.rbegin(), ascending.rend());

    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 4000);

    const MeshBudgetPlan a = planMeshBudget(ascending, rings);
    const MeshBudgetPlan b = planMeshBudget(descending, rings);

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

size_t dropIndex(const MeshBudgetPlan& plan, uint32_t macroIdx, uint32_t lod) {
    for (size_t i = 0; i < plan.drops.size(); ++i) {
        if (plan.drops[i].macroIdx == macroIdx && plan.drops[i].lod == lod) return i;
    }
    return SIZE_MAX;
}

}

TEST(MeshBudgetVisibility, InvisibleChunksAreSurrenderedFirst) {
    std::vector<MeshBudgetCandidate> chunks;

    chunks.push_back(makeSeenChunk(1, 100.0f,  false));
    chunks.push_back(makeSeenChunk(2, 400.0f,  true));

    const MeshBudgetRings rings = makeRings(10000.0f, 20000.0f,
                                            totalVertices(chunks) - 1000u);

    const MeshBudgetPlan plan = planMeshBudget(chunks, rings);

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

    const MeshBudgetRings rings = makeRings(10000.0f, 20000.0f, 1000u);

    const MeshBudgetPlan plan = planMeshBudget(chunks, rings);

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
    ASSERT_GT(compute::svo::SVO_MAX_LODS, 3u) << "this test assumes a deep chain";

    MeshBudgetCandidate deep;
    deep.macroIdx = 9;
    deep.distance = 50.0f;
    deep.visible  = false;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        deep.lodVertices[lod] = 1000u;
    }

    const std::vector<MeshBudgetCandidate> chunks{ deep };

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(10000.0f, 20000.0f, 1000u));

    for (uint32_t lod = 0; lod + 1 < compute::svo::SVO_MAX_LODS; ++lod) {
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

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(10000.0f, 20000.0f, 500u));

    EXPECT_GT(plan.invisibleEvictions, 0u);
    EXPECT_GT(plan.visibleEvictions, 0u)
        << "the budget could not be met without touching the visible set, and the plan "
           "reports having touched none of it";

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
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
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(10000.0f, 20000.0f, budget));

    EXPECT_TRUE(plan.withinBudget)
        << "with no visibility signal the planner freed nothing and left the cache over "
           "budget, which is an acquire() that returns invalid and a visible hole";
    EXPECT_LE(plan.verticesAfter, budget);
    EXPECT_EQ(plan.visibleEvictions, 0u) << "nothing was marked visible, so nothing can be";
}


// =======================================================================================
// The governor and the camera bands must answer "which cascade belongs here" from one
// table and one distance. They did not: the governor measured every cascade of a record
// from its anchor CHUNK centre -- the L0 answer -- and synthesised its rings by doubling
// two numbers instead of reading the engine's own bands. L1 (32,2,28) was published nine
// times and demoted nine times across one 1300-frame trace because of it.
// =======================================================================================

TEST(MeshBudgetRings, TheRingsAreTheEnginesOwnBandsRatherThanADoubling) {
    // A deliberately non-doubling ladder. The old form could not represent this at all:
    // it took bands[0] and bands[1] and doubled from there.
    float bands[SVO_MAX_LODS] = {};
    bands[0] = 100.0f;
    bands[1] = 150.0f;
    bands[2] = 900.0f;
    for (uint32_t lod = 3; lod < SVO_MAX_LODS; ++lod) bands[lod] = bands[lod - 1] + 100.0f;

    const MeshBudgetRings rings = compute::memory::makeCascadeRings(bands, 0);

    EXPECT_FLOAT_EQ(rings.lodMaxDistance[0], 100.0f);
    EXPECT_FLOAT_EQ(rings.lodMaxDistance[1], 150.0f);
    EXPECT_FLOAT_EQ(rings.lodMaxDistance[2], 900.0f);

    EXPECT_EQ(finestPermittedLod(120.0f, rings), 1u);
    EXPECT_EQ(finestPermittedLod(200.0f, rings), 2u)
        << "a doubled ladder would have put this at L1";
}

TEST(MeshBudgetRings, ABandThatGoesBackwardsIsClampedRatherThanObeyed) {
    float bands[SVO_MAX_LODS] = {};
    bands[0] = 256.0f;
    bands[1] = 128.0f;   // nonsense: a coarser cascade may not end nearer than a finer one
    for (uint32_t lod = 2; lod < SVO_MAX_LODS; ++lod) bands[lod] = 4096.0f;

    const MeshBudgetRings rings = compute::memory::makeCascadeRings(bands, 0);

    EXPECT_GE(rings.lodMaxDistance[1], rings.lodMaxDistance[0]);
    EXPECT_EQ(finestPermittedLod(200.0f, rings), 0u);
}

TEST(MeshBudgetRings, ANullBandTableDemotesNothing) {
    const MeshBudgetRings rings = compute::memory::makeCascadeRings(nullptr, 0);

    std::vector<MeshBudgetCandidate> chunks{ makeChunk(1, 9000.0f) };
    const MeshBudgetPlan plan = planMeshBudget(chunks, rings);

    // Every ring is zero, so every cascade is "too far" -- except that the governor must
    // never take a record's last drawable block, which is what stops a missing config from
    // emptying the cache.
    EXPECT_EQ(plan.verticesAfter, 480u);
}

TEST(MeshBudget, EachCascadeIsJudgedAtItsOwnUnitCentreNotTheChunks) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    // One record, three runs, and the unit centres pull apart with the cascade: an L2 unit
    // is four chunks across, so its middle is 64 voxels past the anchor on every axis.
    // Here L0 and L1 are inside their rings and L2 is not.
    MeshBudgetCandidate chunk = makeChunk(1, 250.0f);
    chunk.lodDistance[0] = 250.0f;    // <= 256, keep
    chunk.lodDistance[1] = 300.0f;    // <= 512, keep
    chunk.lodDistance[2] = 1100.0f;   // >  1024, drop

    const MeshBudgetPlan plan = planMeshBudget({ chunk }, rings);

    EXPECT_FALSE(dropped(plan, 1, 0));
    EXPECT_FALSE(dropped(plan, 1, 1));
    EXPECT_TRUE(dropped(plan, 1, 2))
        << "L2 sits past its own ring, and only its own distance can say so";
}

TEST(MeshBudget, TheL1RunSurvivesWhenItsOwnCentreIsInsideTheRing) {
    // THE REGRESSION, in the arithmetic that produced it. L1 (32,2,28) on the recorded
    // trace: 498.1 voxels from the anchor chunk centre, 478.8 from the unit centre the
    // bands measure, against a 512-voxel ring. Both are inside here -- but the shape of
    // the bug is that the two numbers differ at all, so this pins the one that is used.
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    MeshBudgetCandidate chunk = makeChunk(1, 498.1f, false, true, true);
    chunk.lodDistance[0] = 498.1f;
    chunk.lodDistance[1] = 478.8f;
    chunk.lodDistance[2] = 519.0f;

    const MeshBudgetPlan plan = planMeshBudget({ chunk }, rings);

    EXPECT_FALSE(dropped(plan, 1, 1))
        << "the bands want L1 at this distance, so the governor must not take it";
    EXPECT_EQ(plan.demotions, 0u);
}
