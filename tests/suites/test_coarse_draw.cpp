/**
 * @file test_coarse_draw.cpp
 * @brief The draw side of the uniform-page migration: one block covering many
 *        chunks, drawn exactly once and over exactly the right volume.
 *
 * ══ WHAT THESE TESTS ARE FOR ════════════════════════════════════════════════
 *
 * Under the migration a LOD1 block covers a 2x2x2 chunk group and a LOD2 block
 * a 4x4x4 one, and it lives on the group's ANCHOR chunk's record. The per-chunk
 * rule buildDrawLists() used before -- every record picks one cascade by its own
 * distance and draws its own block -- then breaks in two directions at once, and
 * BOTH are invisible to every other test in the suite:
 *
 *   HOLES     an anchor near enough to want LOD0 draws its LOD0 block, so its
 *             group's LOD1 block is never issued -- and the other seven chunks
 *             have no LOD1 block of their own to fall back to. Seven eighths of
 *             a group drawing nothing.
 *
 *   DOUBLES   an anchor far enough to want LOD1 draws the group block over all
 *             eight chunks, while a nearer chunk of the same group draws its own
 *             LOD0 block on top. Two Marching Cubes runs over one volume at two
 *             scales, which is z-fighting across every surface in the overlap.
 *
 * Neither fails an assert, neither is a refusal, and neither is visible in a
 * vertex count. So each is reproduced here against a hand-built record table.
 *
 * DEVICE-FREE. MeshResolution is the draw-resolution layer with no storage
 * behind it at all -- publish() and buildDrawLists() touch only the host record
 * map -- which is what lets this be a plain ctest entry rather than a GPU one,
 * and is why the runs below are constructed by hand rather than reserved.
 */

#include <gtest/gtest.h>

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/meshResolution.h"

#include <algorithm>
#include <cstdint>
#include <vector>

using compute::render::MeshResolution;
using compute::render::PendingResolution;
using compute::render::MeshRun;
using compute::svo::SVO_MAX_LODS;

namespace {

    // The world every case below uses. 8x4x8 chunks, so LOD1 is 4x2x4 groups and
    // LOD2 is 2x1x2 -- small enough to reason about by hand and, on Y, NOT a
    // multiple of 4, which is what keeps the ceil division honest.
    constexpr uint32_t kGridX = 8, kGridY = 4, kGridZ = 8;

    MeshResolution::CoarseDrawGrid migratedGrid() {
        MeshResolution::CoarseDrawGrid grid;
        grid.gridX = kGridX; grid.gridY = kGridY; grid.gridZ = kGridZ;
        grid.coarse[0] = false;
        grid.coarse[1] = true;
        grid.coarse[2] = true;
        return grid;
    }

    uint32_t macroOf(uint32_t cx, uint32_t cy, uint32_t cz) {
        return cy * kGridX * kGridZ + cz * kGridX + cx;
    }

    /// A run that is distinguishable from every other one: firstVertex is the
    /// identity, so a draw list can be checked against WHICH run was issued
    /// rather than merely against how many were.
    MeshRun blockAt(uint32_t firstVertex, uint32_t vertexCount = 300) {
        MeshRun run;
        run.firstVertex = firstVertex;
        run.vertexCount = vertexCount;
        run.capacity    = vertexCount;
        return run;
    }

    /// Publishes one cascade's run for a chunk. The lodMask is what keeps a
    /// later publication from blanking an earlier cascade -- the same discipline
    /// VoxelBakePipeline uses.
    ///
    /// No run source is installed, so a record's own firstVertex is what the
    /// draw side reads. That is the identity case of resolveRun() and is what
    /// makes these expectations readable as literal offsets.
    void publishAt(MeshResolution& cache, uint32_t cx, uint32_t cy, uint32_t cz,
                   uint32_t lod, const MeshRun& block) {
        PendingResolution pending;
        pending.macroIdx = macroOf(cx, cy, cz);
        pending.cx = cx; pending.cy = cy; pending.cz = cz;
        pending.generation = 1;
        pending.lodMask = static_cast<uint16_t>(1u << lod);
        pending.lod[lod] = block;

        std::vector<compute::render::ReleasedRun> released;
        cache.publish(pending, released);
    }

    /// Every mesh item issued this frame, across all cascades, by firstVertex.
    std::vector<uint32_t> issuedBlocks(const MeshResolution& cache) {
        std::vector<uint32_t> out;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (const auto& item : cache.drawList(lod)) out.push_back(item.firstVertex);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    // Bands wide enough to place chunks deliberately. A chunk centre is at
    // (c * 32 + 16) LOD0 voxels, so with the camera at the origin chunk 0 sits
    // at ~27 voxels and chunk 7 at ~244.
    constexpr float kLodMin[SVO_MAX_LODS] = {   0.0f, 100.0f, 200.0f };
    constexpr float kLodMax[SVO_MAX_LODS] = { 100.0f, 200.0f, 1.0e9f };

} // namespace

// ===========================================================================
// THE HOLE
// ===========================================================================

// THE CASE THE PER-CHUNK RULE LOSES SEVEN EIGHTHS OF A GROUP ON.
//
// Every chunk of LOD1 group (0,0,0) is far enough to want LOD1, and the group's
// block is published on its anchor (0,0,0). Only the anchor has a record with a
// LOD1 block; the other seven have nothing at all. The old rule would have
// emitted the anchor's block once and left the other seven drawing nothing --
// which is correct only by accident, because the anchor's block COVERS them.
//
// So what this actually pins is the coverage claim: one item, and it is the
// group's, and the seven members did not each contribute one of their own.
TEST(CoarseDrawTest, AGroupBlockIsIssuedOnceForTheWholeGroup) {
    MeshResolution cache;

    // All eight chunks of LOD1 group (0,0,0) have geometry at LOD1 -- but the
    // block lives only on the anchor, which is where the bake publishes it.
    publishAt(cache, 0, 0, 0, 1, blockAt(1000));

    // ...and every member of the group is a record, because each has its own
    // LOD0 block from an earlier pass. Without these the group would have one
    // record and the deduplication would be untested.
    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                publishAt(cache, dx, dy, dz, 0, blockAt(2000 + dz * 4 + dy * 2 + dx));
            }
        }
    }

    // Bands that put every one of those eight chunks in cascade 1. Their centres
    // are all within ~55 voxels of the origin, so the LOD1 band has to start
    // below that.
    const float lodMin[SVO_MAX_LODS] = { 0.0f,  0.0f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    // Exactly one item in the whole frame, and it is the group's block.
    EXPECT_EQ(cache.drawList(1).size(), 1u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
    EXPECT_EQ(cache.drawList(2).size(), 0u);
    ASSERT_FALSE(cache.drawList(1).empty());
    EXPECT_EQ(cache.drawList(1)[0].firstVertex, 1000u);

    // ⚠️ AND THE COUNTER AGREES. drawnVertices is what the statistics readout
    // and the treemap believe; emitting once and counting eight times would look
    // right on screen and wrong in every number.
    EXPECT_EQ(cache.drawnVertices(1), 300u);
}

// ...and the same claim stated as the failure it prevents: 64 records resolving
// to ONE LOD2 block must not issue 64 draws. That is the migration's entire
// prize (64x fewer LOD2 draws) given back on the draw side, and it would look
// perfectly correct on screen.
TEST(CoarseDrawTest, SixtyFourChunksSharingALod2BlockIssueOneDraw) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 2, blockAt(5000));

    // Every chunk of LOD2 group (0,0,0) that exists. The grid's Y is 4, so the
    // group is complete on Y as well and this really is 64 records.
    uint32_t members = 0;
    for (uint32_t cz = 0; cz < 4; ++cz) {
        for (uint32_t cy = 0; cy < 4; ++cy) {
            for (uint32_t cx = 0; cx < 4; ++cx) {
                if (cx || cy || cz) publishAt(cache, cx, cy, cz, 0, blockAt(6000 + members));
                ++members;
            }
        }
    }
    ASSERT_EQ(members, 64u);

    // Everything in cascade 2.
    const float lodMin[SVO_MAX_LODS] = { 0.0f, 0.0f,   0.0f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 0.0f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
    EXPECT_EQ(cache.drawList(1).size(), 0u);
    EXPECT_EQ(cache.drawnVertices(2), 300u);
}

// ===========================================================================
// THE DOUBLE
// ===========================================================================

// THE OTHER DIRECTION, AND THE ONE THAT LOOKS LIKE A MESHER BUG.
//
// One chunk of a group is near enough to want LOD0 and HAS a LOD0 block. The
// group must therefore be subdivided: drawing the group's LOD1 block as well
// would put coarse geometry over the top of that chunk's fine geometry, which is
// two runs of Marching Cubes over one volume and z-fights across every surface.
//
// So the LOD1 block must NOT be issued, and every member must fall back to its
// own LOD0 block.
TEST(CoarseDrawTest, AGroupWithAFinerMemberIsSubdividedRatherThanOverdrawn) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));       // the group block
    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                publishAt(cache, dx, dy, dz, 0, blockAt(2000 + dz * 4 + dy * 2 + dx));
            }
        }
    }

    // Bands that put every member in cascade 0 -- so each wants finer than the
    // group, and each can be drawn there.
    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    // The group block is not issued at all...
    EXPECT_EQ(cache.drawList(1).size(), 0u);

    // ...and all eight members drew their own.
    EXPECT_EQ(cache.drawList(0).size(), 8u);

    const std::vector<uint32_t> issued = issuedBlocks(cache);
    ASSERT_EQ(issued.size(), 8u);
    for (uint32_t i = 0; i < 8; ++i) EXPECT_EQ(issued[i], 2000u + i);
}

// ⚠️ THE HALF OF THE SUBDIVISION TEST THAT IS EASY TO GET WRONG.
//
// A member whose band asks for LOD0 but which holds NO LOD0 block cannot be
// drawn finer. It must not force its group to subdivide -- subdividing for it
// would leave it drawing nothing while ALSO withdrawing the coarse block that
// was covering it, turning a chunk that was merely coarse into a hole.
//
// This is the "coarsen until something is cached" fallback of the per-chunk
// rule, restated as a property of the region. A descent that tested only "wants
// finer" and not "can be drawn finer" passes every other test in this file.
TEST(CoarseDrawTest, AMemberThatWantsFinerButHasNoFineBlockDoesNotSubdivide) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));       // the group block, only

    // Seven of the eight members exist as records that cannot be drawn at any
    // cascade this case descends. A record holding NOTHING is erased by
    // publish(), so "no fine block" is expressed as a block at the COARSEST
    // cascade -- past every cascade migratedGrid() marks coarse, so
    // `canBeFiner` is false for all of them.
    //
    // That is stronger than the empty record it replaces: an empty one is
    // rejected by pass 2's `finestMesh >= SVO_MAX_LODS` early-out, which a
    // descent testing only "wants finer" would also pass. This one reaches the
    // `canBeFiner` term and fails there, which is the half being pinned.
    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                if (!dx && !dy && !dz) continue;
                publishAt(cache, dx, dy, dz, SVO_MAX_LODS - 1,
                          blockAt(9000 + dz * 4 + dy * 2 + dx));
            }
        }
    }

    // Every member's band says LOD0 -- but none of them can be drawn there.
    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    // The group still draws, because nothing inside it can do better. The
    // alternative -- an empty frame -- is the hole this test exists to refuse.
    //
    // Note the anchor's own band also says LOD0 and it too has no LOD0 block, so
    // "the anchor is special" cannot be what makes this pass.
    EXPECT_EQ(cache.drawList(1).size(), 1u);
    ASSERT_FALSE(cache.drawList(1).empty());
    EXPECT_EQ(cache.drawList(1)[0].firstVertex, 1000u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
}

// ===========================================================================
// THE BANDS GOVERN THROUGH AVAILABILITY, NOT THROUGH A DISTANCE TEST
// ===========================================================================

// ⚠️ THE CATCH-22 OF §0.7.1, AND THE TEST THAT KEEPS IT SHUT.
//
// The obvious safety check in the descent is "only let cascade l cover a record
// whose band asks for l" -- it reads like the missing guard against drawing the
// far field's geometry under the camera. It is the catch-22 reopening, and this
// is the case that shows it.
//
// Coarse-first baking means the LOD2 shell lands BEFORE anything else. So for
// the first seconds of every scene each near chunk is exactly this: it wants
// LOD0, it has nothing but its group's LOD2 block, and a band test would refuse
// to draw that block. The chunk then draws no pixel, reports no PageID sample,
// and is ranked the coldest thing the arena holds -- which is the loop
// coarse-first ordering exists to break, arriving on the draw side instead.
//
// So the coarse block DOES draw here, and the bands govern through
// m_groupNeedsFiner instead: see AGroupWithAFinerMemberIsSubdividedRatherThan-
// Overdrawn for the same world once the fine blocks exist.
TEST(CoarseDrawTest, ANearRegionDrawsItsCoarseBlockUntilAFinerOneExists) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 2, blockAt(5000));

    // A second member of the same LOD2 group with nothing finer than the
    // coarsest cascade -- it has not been baked yet either, and it must not
    // force the group to subdivide into geometry that does not exist.
    publishAt(cache, 1, 0, 0, SVO_MAX_LODS - 1, blockAt(9001));

    // Both chunks are deep inside cascade 0's band: their bands ask for the
    // finest detail and the coarsest block is all there is.
    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e6f, 1.0e8f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e5f, 1.0e7f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    ASSERT_FALSE(cache.drawList(2).empty());
    EXPECT_EQ(cache.drawList(2)[0].firstVertex, 5000u);

    // ...and once anything in the group can be drawn finer, the group gives way
    // rather than being drawn over. Same records, one LOD0 block added.
    publishAt(cache, 1, 0, 0, 0, blockAt(3001));
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 0u);
    EXPECT_EQ(cache.drawList(0).size(), 1u);
    ASSERT_FALSE(cache.drawList(0).empty());
    EXPECT_EQ(cache.drawList(0)[0].firstVertex, 3001u);
}

// ===========================================================================
// THE DORMANT PATH IS UNCHANGED
// ===========================================================================

// ⚠️ THE TEST THAT MAKES THE MIGRATION LANDABLE A PIECE AT A TIME. With no
// coarse cascades the descent must not run at all and the lists must be exactly
// what the per-chunk rule produced -- otherwise "the coarse pager is off" is not
// a way to rule the migration out of a bug hunt.
TEST(CoarseDrawTest, WithNoCoarseCascadesEveryChunkStillPicksItsOwnBlock) {
    MeshResolution cache;

    // Two chunks of one would-be LOD1 group, each with its own LOD1 block --
    // which is what the pre-migration bake produces, one per chunk.
    publishAt(cache, 0, 0, 0, 1, blockAt(1000));
    publishAt(cache, 1, 0, 0, 1, blockAt(1001));

    const float lodMin[SVO_MAX_LODS] = { 0.0f,  0.0f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };

    // Default CoarseDrawGrid: every cascade per chunk.
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax);

    EXPECT_EQ(cache.drawList(1).size(), 2u);
    EXPECT_EQ(cache.drawnVertices(1), 600u);

    const std::vector<uint32_t> issued = issuedBlocks(cache);
    ASSERT_EQ(issued.size(), 2u);
    EXPECT_EQ(issued[0], 1000u);
    EXPECT_EQ(issued[1], 1001u);
}

// ===========================================================================
// THE ANCHOR IS WHERE THE BLOCK IS LOOKED FOR
// ===========================================================================

// A group whose block was published on a NON-anchor member must not be found.
// This is not a hypothetical: "publish the coarse block on the chunk that was
// scheduled" rather than "on the group's anchor" is the obvious mistake, it
// produces geometry that is drawn most of the time, and the chunks it goes
// missing for depend on which member the scheduler happened to pick.
TEST(CoarseDrawTest, ACoarseBlockIsOnlyHonouredOnTheGroupAnchor) {
    MeshResolution cache;

    // Chunk (1,0,0) is in LOD1 group (0,0,0) and is NOT its anchor.
    publishAt(cache, 1, 0, 0, 1, blockAt(1000));

    const float lodMin[SVO_MAX_LODS] = { 0.0f,  0.0f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    // Nothing, because the group's anchor (0,0,0) holds no LOD1 block. The
    // block on (1,0,0) is unreachable -- which is what makes publishing it there
    // a bug the draw side cannot paper over.
    EXPECT_EQ(cache.drawList(1).size(), 0u);
}

// ===========================================================================
// THE CEIL DIVISION REACHES THE MAXIMUM CORNER
// ===========================================================================

// A world whose axis is not a multiple of the group span has a final group
// covering fewer chunks than the others. Flooring anywhere in the descent folds
// those chunks into the previous group, and what is lost is a strip of world at
// the grid's maximum corner -- the failure coarseGridFor()'s own test guards on
// the addressing side, checked here on the DRAW side, where it arrives as
// geometry that is never issued.
TEST(CoarseDrawTest, TheFinalPartialGroupStillDraws) {
    // 5 chunks on X: LOD2 groups are {0..3} and {4}, so group 1 covers one chunk.
    constexpr uint32_t gx = 5, gy = 1, gz = 1;

    MeshResolution::CoarseDrawGrid grid;
    grid.gridX = gx; grid.gridY = gy; grid.gridZ = gz;
    grid.coarse[1] = true;
    grid.coarse[2] = true;

    ASSERT_EQ(compute::svo::coarseGridFor(gx, gy, gz, 2).x, 2u);

    MeshResolution cache;

    // The partial group's anchor is chunk 4, and its group index is 1.
    const compute::svo::GroupRef ref = compute::svo::coarseGroupOf(4, 0, 0, 2, gx, gy, gz);
    ASSERT_TRUE(ref.valid);
    ASSERT_EQ(ref.index, 1u);

    publishAt(cache, 4, 0, 0, 2, blockAt(7000));   // gy = gz = 1, so macro index is cx

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 0.0f,   0.0f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 0.0f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, grid);

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    ASSERT_FALSE(cache.drawList(2).empty());
    EXPECT_EQ(cache.drawList(2)[0].firstVertex, 7000u);
}

// ===========================================================================
// RULE 5: THE LABEL RUNS ARE A PARTITION, AND THE DRAW PASS INDEXES BY THEM
// ===========================================================================

// ⚠️ THESE COUNTS BECOME BYTE OFFSETS INTO A COMMAND BUFFER. The draw pass
// issues the solid group as three ExecuteIndirects at
// [0, procedural), [procedural, +layer), [procedural+layer, +fallback) -- so a
// sum that overshoots drawSolidCount() reads commands belonging to the FADING
// groups, which are drawn with a different pipeline and a push constant that
// makes them clip. The symptom would be geometry vanishing in the debug view
// only, which is the hardest kind of wrong to attribute.
//
// ⚠️ AND THE PARTITION MUST NOT CHANGE WHAT IS DRAWN. It is a reordering
// inside one group: the same commands, in a different order, so the picture is
// identical with the view on and off. That is the property the reverted
// draw-side fallback did NOT have, and the reason this partition was allowed to
// stay when that was removed.
TEST(CoarseDrawTest, TheSolidGroupsLabelRunsPartitionItExactly) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));       // the group block
    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                publishAt(cache, dx, dy, dz, 0, blockAt(2000 + dz * 4 + dy * 2 + dx));
            }
        }
    }

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const uint32_t sum = cache.drawProceduralCount(lod)
                           + cache.drawLayerCount(lod)
                           + cache.drawFallbackCount(lod);
        EXPECT_EQ(sum, cache.drawSolidCount(lod)) << "cascade " << lod;

        // ...and the solid group plus the two fades is the whole list, so no
        // command is unreachable and none is reachable twice.
        const uint32_t total = cache.drawSolidCount(lod)
                             + cache.drawFadeOutCount(lod)
                             + cache.drawFadeInCount(lod);
        EXPECT_EQ(total, cache.drawList(lod).size()) << "cascade " << lod;
    }

    // With no layer registry attached every draw is labelled procedural, which
    // is the truth for a world with no layers and is what a build that never
    // opens the debug view sees.
    EXPECT_EQ(cache.drawProceduralCount(0), 8u);
    EXPECT_EQ(cache.drawLayerCount(0), 0u);
    EXPECT_EQ(cache.drawFallbackCount(0), 0u);
}

// ⚠️ A PLUG IS LABELLED FROM THE RECORD, NOT FROM THE DRAW. The mesher
// decided it, at bake time, and wrote it into the publication; the draw side
// only reads it. Which is why a plugged chunk is drawn at its OWN cascade like
// any other -- the substitution already happened, inside its own cells.
TEST(CoarseDrawTest, APluggedChunkIsLabelledAsOneAndStillDrawsItself) {
    MeshResolution cache;

    PendingResolution pending;
    pending.macroIdx = macroOf(0, 0, 0);
    pending.cx = 0; pending.cy = 0; pending.cz = 0;
    pending.lodMask = 0x1;
    pending.lod[0] = blockAt(4000);
    pending.fallbackMask = 0x1;              // cascade 0 was meshed from a parent

    std::vector<compute::render::ReleasedRun> released;
    cache.publish(pending, released);

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawFallbackCount(0), 1u);
    EXPECT_EQ(cache.drawProceduralCount(0), 0u);
    EXPECT_EQ(cache.drawSolidCount(0), 1u);

    // Its own block, at its own cascade. The plug is in the vertices, not in
    // which block was chosen.
    ASSERT_EQ(cache.drawList(0).size(), 1u);
    EXPECT_EQ(cache.drawList(0)[0].firstVertex, 4000u);

    EXPECT_EQ(cache.drawResolution().plugUnits, 1u);
    EXPECT_EQ(cache.drawResolution().holeUnits, 0u);
}

// ⚠️ AND A RE-PUBLICATION AT THE SAME CASCADE CLEARS THE LABEL. A chunk
// whose density has since arrived is meshed from its own bytes, and a flag left
// standing would keep reporting it as a plug for the rest of the session -- a
// debug view that says the world never recovers.
TEST(CoarseDrawTest, ArrivingDensityClearsThePlugLabel) {
    MeshResolution cache;

    std::vector<compute::render::ReleasedRun> released;

    PendingResolution plugged;
    plugged.macroIdx = macroOf(0, 0, 0);
    plugged.cx = 0; plugged.cy = 0; plugged.cz = 0;
    plugged.lodMask = 0x1;
    plugged.lod[0] = blockAt(4000);
    plugged.fallbackMask = 0x1;
    cache.publish(plugged, released);

    PendingResolution real = plugged;
    real.lod[0] = blockAt(4100);
    real.fallbackMask = 0;                   // its own density this time
    cache.publish(real, released);

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawFallbackCount(0), 0u);
    EXPECT_EQ(cache.drawProceduralCount(0), 1u);
    EXPECT_EQ(cache.drawResolution().plugUnits, 0u);
}
