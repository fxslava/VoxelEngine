/**
 * @file test_mesh_budget.cpp
 * @brief The mesh cache's eviction policy: LOD rings, then the hard ceiling.
 *
 * Device-free. planMeshBudget() is deliberately a pure function over plain
 * numbers so that the DECISION -- which is where all the behaviour is -- can be
 * exercised exhaustively without a GPU, leaving MeshResolution::enforceBudget()
 * as a loop that carries out a plan.
 *
 * The invariants under everything here:
 *
 *   1. The rings run unconditionally. A distant chunk loses its LOD0 block
 *      whether or not there is room, because those vertices buy nothing.
 *   2. The ceiling is met. A governor that stops while still over budget makes
 *      acquire() fail, which is a chunk that bakes nothing and a hole on screen.
 *   3. Nothing is freed twice. Two stages charging for the same block is how a
 *      governor comes to believe it has freed more than it has.
 */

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

/// Roughly the measured shape of a surface chunk: ~7,700 vertices at LOD0 and
/// 1.31x that across all three, so LOD1 and LOD2 are the remaining 31% split
/// four to one. The exact numbers do not matter to the policy; their ORDER of
/// magnitude relative to each other does, because "a LOD0 block is worth thirty
/// LOD2 blocks" is the argument stage 2a rests on.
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

/// The two authored edges, with the rest of the chain derived by doubling --
/// exactly what the engine builds. Kept as a helper so every test below states
/// the two numbers a scene actually authors and nothing else.
MeshBudgetRings makeRings(float lod0, float lod1, uint64_t budget) {
    return compute::memory::makeCascadeRings(lod0, lod1, budget);
}

} // namespace

// ============================================================================
// THE RINGS
// ============================================================================
TEST(MeshBudgetRings, FinestPermittedLodFollowsTheBands) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    EXPECT_EQ(finestPermittedLod(0.0f,    rings), 0u);
    EXPECT_EQ(finestPermittedLod(256.0f,  rings), 0u) << "the ring edge belongs to the finer band";
    EXPECT_EQ(finestPermittedLod(256.1f,  rings), 1u);
    EXPECT_EQ(finestPermittedLod(512.0f,  rings), 1u);
    EXPECT_EQ(finestPermittedLod(512.1f,  rings), 2u);
}

// ⚠️ THE CLAIM THE DEEP CHAIN IS FOR, AS AN ASSERTION. Before it, EVERY
// distance past the second ring answered "cascade 2" -- which is why a mountain
// two kilometres away was still being kept at a resolution nothing on screen
// could resolve, and why `Big.scene` exhausted the geometry pool
// (`allocFail 2102`) and the density arena (`2048/2048 slots`) at once.
//
// Each ring is twice the last because a cascade's voxel is twice the last one's.
// The numbers below are the doubling written out, so a change to the derivation
// has to be made here too rather than passing silently.
TEST(MeshBudgetRings, TheChainKeepsGettingCoarserPastTheSecondRing) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    EXPECT_EQ(finestPermittedLod(1024.0f,  rings), 2u);
    EXPECT_EQ(finestPermittedLod(1024.1f,  rings), 3u);
    EXPECT_EQ(finestPermittedLod(2048.0f,  rings), 3u);
    EXPECT_EQ(finestPermittedLod(4096.0f,  rings), 4u);
    EXPECT_EQ(finestPermittedLod(8192.0f,  rings), 5u);
    EXPECT_EQ(finestPermittedLod(65536.0f, rings), 8u);
}

// The coarsest cascade is the world's FALLBACK and has no outer ring: a chunk
// past every edge keeps it, because the alternative to a few hundred vertices
// out there is a hole in the horizon. Distinct from the non-finite case below,
// which is a chunk whose position is garbage rather than one that is far away.
TEST(MeshBudgetRings, ThePastEverythingCaseLandsOnTheCoarsestCascadeAndStops) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);

    EXPECT_EQ(finestPermittedLod(1.0e9f, rings), SVO_MAX_LODS - 1);
    EXPECT_EQ(finestPermittedLod(std::numeric_limits<float>::max(), rings), SVO_MAX_LODS - 1);
}

// A chunk whose position is garbage must not be treated as sitting on the
// camera. "Too coarse" is a blurry chunk; "too fine" is a pool that never
// converges, and only one of those is recoverable.
TEST(MeshBudgetRings, NonFiniteDistanceIsInfinitelyFar) {
    const MeshBudgetRings rings = makeRings(256.0f, 512.0f, 0);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // SVO_MAX_LODS, not SVO_MAX_LODS - 1: "past every ring" is a real place and
    // keeps the coarsest cascade; "no position at all" is not, and permits
    // nothing.
    EXPECT_EQ(finestPermittedLod(nan, rings), SVO_MAX_LODS);

    // ...and even then demotion stops one short of a hole, because that is the
    // stage's invariant and not a property of the distance. Evicting the chunk
    // is the CEILING's job, and only once it has run out of demotions.
    std::vector<MeshBudgetCandidate> chunks{ makeChunk(7, nan) };
    const MeshBudgetPlan plan = planMeshBudget(chunks, rings);

    for (const auto& drop : plan.drops) {
        EXPECT_FALSE(drop.evictsChunk) << "demotion evicted a chunk with a garbage position";
    }
    EXPECT_GT(plan.verticesAfter, 0u);
}

TEST(MeshBudgetRings, DemotionRunsWithNoBudgetAtAll) {
    const std::vector<MeshBudgetCandidate> chunks = {
        makeChunk(1,  100.0f),   // inside LOD0
        makeChunk(2,  400.0f),   // LOD1 band
        makeChunk(3, 1000.0f),   // LOD2 band
    };

    // budgetVertices = 0 means "no ceiling". The rings still run: they are a
    // quality policy, not a memory one.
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
    // Every chunk far away and holding blocks at cascades 0..2 only. At 5,000
    // units the rings permit cascade 5, which none of these chunks has -- the
    // region out there is drawn from its GROUP's block, which belongs to the
    // group's anchor chunk and not to any of these.
    //
    // ⚠️ SO THE LOOP WOULD WALK PAST EVERY BLOCK THEY OWN. Demotion should take
    // LOD0 and LOD1 and stop at the last one standing: a ring must never produce
    // a hole, however far the chunk is and however deep the chain gets. This is
    // the case that made that guard explicit -- with three cascades the deepest
    // ring could only ever demand cascade 2, which every chunk here holds.
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 50; ++i) chunks.push_back(makeChunk(i, 5000.0f));

    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 0));

    for (const auto& drop : plan.drops) {
        EXPECT_FALSE(drop.evictsChunk) << "demotion removed a chunk's last block";
    }
    EXPECT_EQ(plan.verticesAfter, 50ull * 480ull);
}

// ============================================================================
// THE CEILING
// ============================================================================
TEST(MeshBudgetCeiling, MeetsTheBudgetOrSaysItCannot) {
    // Everything inside the LOD0 ring, so demotion has nothing to do and the
    // ceiling is the only thing acting.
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

// The order stage 2 goes in is the whole of its design: surrendering a distant
// chunk's LOD0 costs a refinement nobody can see, while evicting its LOD2 costs
// a hole on the horizon. A governor that evicted whole chunks first would free
// the same bytes and look far worse.
TEST(MeshBudgetCeiling, SurrendersDistantLod0BeforeEvictingAnything) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 10.0f));
    }

    // Trim about a quarter -- comfortably inside what the LOD0 blocks alone can
    // give back, so no chunk should have to go.
    const uint64_t budget = totalVertices(chunks) * 3 / 4;
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, budget));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_LE(plan.verticesAfter, budget);

    for (const auto& drop : plan.drops) {
        EXPECT_EQ(drop.lod, 0u)   << "something coarser than LOD0 was taken while LOD0 blocks remained";
        EXPECT_FALSE(drop.evictsChunk);
    }

    // ...and it took them from the far end. Chunk 19 is furthest.
    EXPECT_TRUE(dropped(plan, 19, 0));
    EXPECT_FALSE(dropped(plan, 0, 0)) << "the nearest chunk was demoted before the furthest";
}

TEST(MeshBudgetCeiling, EvictsWholeChunksOnlyAsALastResort) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 20; ++i) {
        chunks.push_back(makeChunk(i, static_cast<float>(i) * 10.0f));
    }

    // Far below what demoting everything to LOD2 would leave (20 * 480 = 9,600),
    // so whole-chunk eviction is forced.
    const uint64_t budget = 3000;
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, budget));

    ASSERT_TRUE(plan.withinBudget);
    EXPECT_LE(plan.verticesAfter, budget);
    EXPECT_GT(plan.evictions, 0u);

    // Whatever survived has to be the NEAREST chunks. Anything else means the
    // sort went the wrong way, which would evict the world from under the
    // camera and leave the horizon intact.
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

// Two stages both charging for the same block is how a governor comes to
// believe it has freed more than it has -- and then stops, still over budget,
// with acquire() failing for the rest of the session.
TEST(MeshBudgetCeiling, NoBlockIsDroppedTwice) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 40; ++i) {
        // Spread across all three rings, so demotion and eviction both act.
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

    // ...and the plan's own arithmetic has to agree with the drops it emitted.
    EXPECT_EQ(plan.verticesFreed, freed);
    EXPECT_EQ(plan.verticesBefore, plan.verticesAfter + plan.verticesFreed);
}

TEST(MeshBudgetCeiling, EvictsChunkFlagMarksExactlyTheLastBlock) {
    std::vector<MeshBudgetCandidate> chunks;
    for (uint32_t i = 0; i < 10; ++i) chunks.push_back(makeChunk(i, 1000.0f));

    // Small enough to force whole-chunk eviction of most of them.
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(256.0f, 512.0f, 1000));
    ASSERT_TRUE(plan.withinBudget);

    // For every chunk, at most one drop may carry the flag, and it must be the
    // last one emitted for that chunk. Carrying it out otherwise erases a record
    // that still owns blocks -- which leaks them, because the deferred queue is
    // fed from the record.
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

    // One vertex. Even evicting everything leaves nothing to give back, and the
    // resident set is already zero -- so the honest answer is "met", not a loop.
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

// A chunk that has already been demoted has holes in its LOD array. Charging it
// for blocks it no longer holds would make the plan's arithmetic drift from the
// cache's actual occupancy, one frame at a time.
TEST(MeshBudgetCeiling, PartiallyPopulatedChunksAreCostedAsTheyAre) {
    const std::vector<MeshBudgetCandidate> chunks = {
        makeChunk(1, 10.0f, /*lod0*/ false, /*lod1*/ true,  /*lod2*/ true),
        makeChunk(2, 20.0f, /*lod0*/ false, /*lod1*/ false, /*lod2*/ true),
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

// The candidate list is built by walking an unordered_map, so without an
// explicit tie-break two chunks at the same distance would be evicted in
// whichever order the hash table happened to be in -- and the same camera path
// would degrade differently between two runs.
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

// ============================================================================
// THE VISIBILITY HIERARCHY -- RULES A, B AND C
//
// Rule A  a chunk absent from the frame's PageID request buffer is INVISIBLE.
// Rule B  invisible chunks are surrendered before any visible one is touched.
// Rule C  within the invisible population the order is strictly by resolution:
//         every invisible LOD0 block before any invisible LOD1 block, and so on.
//
// These are ordering rules, so every test below asserts on the ORDER or on the
// membership of the drop list rather than on the total freed -- a plan can free
// exactly the right number of vertices from exactly the wrong blocks.
// ============================================================================

namespace {

/// Same shape as makeChunk, with the visibility flag Rule A keys on.
MeshBudgetCandidate makeSeenChunk(uint32_t macroIdx, float distance, bool visible) {
    MeshBudgetCandidate candidate = makeChunk(macroIdx, distance);
    candidate.visible = visible;
    return candidate;
}

/// Position of the first drop naming @p macroIdx at @p lod, or SIZE_MAX.
size_t dropIndex(const MeshBudgetPlan& plan, uint32_t macroIdx, uint32_t lod) {
    for (size_t i = 0; i < plan.drops.size(); ++i) {
        if (plan.drops[i].macroIdx == macroIdx && plan.drops[i].lod == lod) return i;
    }
    return SIZE_MAX;
}

} // namespace

// ---------------------------------------------------------------------------
// RULE B. A visible chunk under the camera keeps its geometry while anything
// invisible still has some to give -- even when the invisible chunk is NEARER,
// which is the case furthest-first alone gets wrong.
// ---------------------------------------------------------------------------
TEST(MeshBudgetVisibility, InvisibleChunksAreSurrenderedFirst) {
    std::vector<MeshBudgetCandidate> chunks;

    // The invisible one is CLOSER. Under the old furthest-first rule it would
    // have been the last thing touched.
    chunks.push_back(makeSeenChunk(1, 100.0f, /*visible*/ false));
    chunks.push_back(makeSeenChunk(2, 400.0f, /*visible*/ true));

    // Rings wide enough that stage 1 demotes nothing: this test is about the
    // ceiling, and a demotion would free blocks before the hierarchy ran.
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

// ---------------------------------------------------------------------------
// RULE C. Strictly by resolution across the whole invisible population -- NOT
// chunk by chunk. Every invisible LOD0 goes before any invisible LOD1, so a
// second invisible chunk's LOD0 is taken before the first one's LOD1.
// ---------------------------------------------------------------------------
TEST(MeshBudgetVisibility, InvisibleBlocksGoFinestFirstAcrossAllChunks) {
    std::vector<MeshBudgetCandidate> chunks;
    chunks.push_back(makeSeenChunk(1, 500.0f, /*visible*/ false));
    chunks.push_back(makeSeenChunk(2, 100.0f, /*visible*/ false));

    // Tight enough to reach past the LOD0 blocks and into the LOD1s.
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

// ---------------------------------------------------------------------------
// ...AND THE DEEP CASCADES ARE IN THE SWEEP.
//
// The stages this replaced surrendered LOD0 and LOD1 by name and then evicted
// whole chunks, so on an eleven-deep chain every block from LOD2 outward could
// only be freed by the pass that makes holes.
// ---------------------------------------------------------------------------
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

    // Room for one block only, so the sweep has to walk the entire chain.
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(10000.0f, 20000.0f, 1000u));

    for (uint32_t lod = 0; lod + 1 < compute::svo::SVO_MAX_LODS; ++lod) {
        EXPECT_TRUE(dropped(plan, 9, lod))
            << "LOD" << lod << " was never surrendered, so the sweep does not reach it";
    }

    // The drops are in ascending cascade order, which is Rule C stated directly.
    uint32_t previous = 0;
    for (const compute::memory::MeshBudgetDrop& drop : plan.drops) {
        EXPECT_GE(drop.lod, previous) << "the sweep went back to a finer cascade";
        previous = drop.lod;
    }
}

// ---------------------------------------------------------------------------
// RULE B's LAST RESORT, RESTATED UNDER HARD LOD PRIORITY.
//
// ⚠️ THIS TEST INVERTED RATHER THAN BECOMING IRRELEVANT, AND THE INVERSION IS
// THE POINT. It used to assert that EVERY invisible block goes before ANY
// visible one -- visibility as the outer key. The cascade is the outer key now:
// visible LOD0 detail is surrendered before invisible LOD1 coverage, because a
// group run is the horizon under many chunks and a LOD0 run is one close-up a
// coarser cascade still covers. See test_mesh_eviction_governor.cpp.
//
// What survives unchanged is RULE B INSIDE a cascade: at any one cascade the
// invisible chunks go first, and reaching into the visible set is still the
// condition worth reporting.
// ---------------------------------------------------------------------------
TEST(MeshBudgetVisibility, TheVisibleSetIsReachedIntoOnlyWhenNothingElseIsLeftAtThatCascade) {
    std::vector<MeshBudgetCandidate> chunks;
    chunks.push_back(makeSeenChunk(1, 100.0f, /*visible*/ false));
    chunks.push_back(makeSeenChunk(2, 200.0f, /*visible*/ true));

    // Below one chunk's worth, so everything invisible goes and it is still over.
    const MeshBudgetPlan plan = planMeshBudget(chunks, makeRings(10000.0f, 20000.0f, 500u));

    EXPECT_GT(plan.invisibleEvictions, 0u);
    EXPECT_GT(plan.visibleEvictions, 0u)
        << "the budget could not be met without touching the visible set, and the plan "
           "reports having touched none of it";

    // Within each cascade, every invisible drop precedes every visible one.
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

    // ...and the cascade order still holds across the whole plan.
    uint32_t previous = 0;
    for (const compute::memory::MeshBudgetDrop& drop : plan.drops) {
        EXPECT_GE(drop.lod, previous) << "the sweep went back to a finer cascade";
        previous = drop.lod;
    }
}

// ---------------------------------------------------------------------------
// RULE A's DEFAULT. A caller that supplies no visibility -- the readback not
// running, or a test -- must not have the whole cache treated as on screen,
// which would make Rule B refuse every eviction and the budget unenforceable.
// ---------------------------------------------------------------------------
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
