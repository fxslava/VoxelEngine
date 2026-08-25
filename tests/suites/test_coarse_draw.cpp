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

    MeshRun blockAt(uint32_t firstVertex, uint32_t vertexCount = 300) {
        MeshRun run;
        run.firstVertex = firstVertex;
        run.vertexCount = vertexCount;
        run.capacity    = vertexCount;
        return run;
    }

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

    std::vector<uint32_t> issuedBlocks(const MeshResolution& cache) {
        std::vector<uint32_t> out;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (const auto& item : cache.drawList(lod)) out.push_back(item.firstVertex);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    constexpr float kLodMin[SVO_MAX_LODS] = {   0.0f, 100.0f, 200.0f };
    constexpr float kLodMax[SVO_MAX_LODS] = { 100.0f, 200.0f, 1.0e9f };

}

TEST(CoarseDrawTest, AGroupBlockIsIssuedOnceForTheWholeGroup) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));

    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                publishAt(cache, dx, dy, dz, 0, blockAt(2000 + dz * 4 + dy * 2 + dx));
            }
        }
    }

    const float lodMin[SVO_MAX_LODS] = { 0.0f,  0.0f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(1).size(), 1u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
    EXPECT_EQ(cache.drawList(2).size(), 0u);
    ASSERT_FALSE(cache.drawList(1).empty());
    EXPECT_EQ(cache.drawList(1)[0].firstVertex, 1000u);

    EXPECT_EQ(cache.drawnVertices(1), 300u);
}

TEST(CoarseDrawTest, SixtyFourChunksSharingALod2BlockIssueOneDraw) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 2, blockAt(5000));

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

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 0.0f,   0.0f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 0.0f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
    EXPECT_EQ(cache.drawList(1).size(), 0u);
    EXPECT_EQ(cache.drawnVertices(2), 300u);
}

TEST(CoarseDrawTest, AGroupWithAFinerMemberIsSubdividedRatherThanOverdrawn) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));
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

    EXPECT_EQ(cache.drawList(1).size(), 0u);

    EXPECT_EQ(cache.drawList(0).size(), 8u);

    const std::vector<uint32_t> issued = issuedBlocks(cache);
    ASSERT_EQ(issued.size(), 8u);
    for (uint32_t i = 0; i < 8; ++i) EXPECT_EQ(issued[i], 2000u + i);
}

TEST(CoarseDrawTest, AMemberThatWantsFinerButHasNoFineBlockDoesNotSubdivide) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));

    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                if (!dx && !dy && !dz) continue;
                publishAt(cache, dx, dy, dz, SVO_MAX_LODS - 1,
                          blockAt(9000 + dz * 4 + dy * 2 + dx));
            }
        }
    }

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(1).size(), 1u);
    ASSERT_FALSE(cache.drawList(1).empty());
    EXPECT_EQ(cache.drawList(1)[0].firstVertex, 1000u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
}

// A group block covers the WHOLE group volume, so the split is all or nothing. It may
// only be given up once every member of the group has something finer to draw; one member
// arriving finer is not enough, and acting on it strands the members that have not.
TEST(CoarseDrawTest, ANearRegionDrawsItsCoarseBlockUntilEveryMemberHasAFinerOne) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 2, blockAt(5000));
    publishAt(cache, 1, 0, 0, SVO_MAX_LODS - 1, blockAt(9001));

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e6f, 1.0e8f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e5f, 1.0e7f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    ASSERT_FALSE(cache.drawList(2).empty());
    EXPECT_EQ(cache.drawList(2)[0].firstVertex, 5000u);
    EXPECT_EQ(cache.drawResolution().holeUnits, 0u);

    // One member goes finer. (0,0,0) still has nothing below L2, so the group holds.
    publishAt(cache, 1, 0, 0, 0, blockAt(3001));
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    ASSERT_FALSE(cache.drawList(2).empty());
    EXPECT_EQ(cache.drawList(2)[0].firstVertex, 5000u);
    EXPECT_EQ(cache.drawList(0).size(), 0u);
    EXPECT_EQ(cache.drawResolution().holeUnits, 0u);

    // Now the other one does too, and the group can be given up without leaving a gap.
    publishAt(cache, 0, 0, 0, 0, blockAt(3000));
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(2).size(), 0u);
    EXPECT_EQ(cache.drawList(0).size(), 2u);
    EXPECT_EQ(issuedBlocks(cache), (std::vector<uint32_t>{3000u, 3001u}));
    EXPECT_EQ(cache.drawResolution().holeUnits, 0u);
}

// The regression this cost nine holes on `Big.scene` and three on `Untitled.scene`: the
// sibling that only ever had the group block was refused the group draw AND could not
// reach it on its own, because the own-run fallback skips every grouped cascade.
TEST(CoarseDrawTest, ASiblingGoingFinerNeverStrandsOneThatOnlyHasTheGroupBlock) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 2, blockAt(5000));
    publishAt(cache, 1, 0, 0, 0, blockAt(3001));

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e6f, 1.0e8f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e5f, 1.0e7f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawResolution().holeUnits, 0u)
        << "the group anchor holds a resolvable L2 run and must not be left undrawn";
    EXPECT_FALSE(issuedBlocks(cache).empty());
}

// A record whose run the pool has already recycled must not be trusted as a finer mesh:
// it can neither draw itself nor be covered by splitting, so believing it would veto its
// group's coarse block and leave the whole group with nothing.
TEST(CoarseDrawTest, AStaleRunNeverCountsAsTheFinerMeshThatSplitsAGroup) {
    class DeadPool final : public compute::render::IMeshRunSource {
    public:
        uint32_t deadFirstVertex = 0;

        MeshRun resolveRun(const MeshRun& stored) const override {
            if (!stored.valid())                          return MeshRun{};
            if (stored.firstVertex == deadFirstVertex)     return MeshRun{};
            return stored;
        }
    };

    MeshResolution cache;
    DeadPool pool;
    pool.deadFirstVertex = 3001u;
    cache.setRunSource(&pool);

    publishAt(cache, 0, 0, 0, 2, blockAt(5000));
    publishAt(cache, 1, 0, 0, 0, blockAt(3001));

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e6f, 1.0e8f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e5f, 1.0e7f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(0).size(), 0u) << "a dead block must never be issued";
    EXPECT_EQ(cache.drawList(2).size(), 1u);
    ASSERT_FALSE(cache.drawList(2).empty());
    EXPECT_EQ(cache.drawList(2)[0].firstVertex, 5000u);
    EXPECT_EQ(cache.drawResolution().holeUnits, 0u);
}

TEST(CoarseDrawTest, WithNoCoarseCascadesEveryChunkStillPicksItsOwnBlock) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));
    publishAt(cache, 1, 0, 0, 1, blockAt(1001));

    const float lodMin[SVO_MAX_LODS] = { 0.0f,  0.0f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax);

    EXPECT_EQ(cache.drawList(1).size(), 2u);
    EXPECT_EQ(cache.drawnVertices(1), 600u);

    const std::vector<uint32_t> issued = issuedBlocks(cache);
    ASSERT_EQ(issued.size(), 2u);
    EXPECT_EQ(issued[0], 1000u);
    EXPECT_EQ(issued[1], 1001u);
}

TEST(CoarseDrawTest, ACoarseBlockIsOnlyHonouredOnTheGroupAnchor) {
    MeshResolution cache;

    publishAt(cache, 1, 0, 0, 1, blockAt(1000));

    const float lodMin[SVO_MAX_LODS] = { 0.0f,  0.0f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawList(1).size(), 0u);
}

TEST(CoarseDrawTest, TheFinalPartialGroupStillDraws) {
    constexpr uint32_t gx = 5, gy = 1, gz = 1;

    MeshResolution::CoarseDrawGrid grid;
    grid.gridX = gx; grid.gridY = gy; grid.gridZ = gz;
    grid.coarse[1] = true;
    grid.coarse[2] = true;

    ASSERT_EQ(compute::svo::coarseGridFor(gx, gy, gz, 2).x, 2u);

    MeshResolution cache;

    const compute::svo::GroupRef ref = compute::svo::coarseGroupOf(4, 0, 0, 2, gx, gy, gz);
    ASSERT_TRUE(ref.valid);
    ASSERT_EQ(ref.index, 1u);

    publishAt(cache, 4, 0, 0, 2, blockAt(7000));

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 0.0f,   0.0f };
    const float lodMax[SVO_MAX_LODS] = { 0.0f, 0.0f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, grid);

    EXPECT_EQ(cache.drawList(2).size(), 1u);
    ASSERT_FALSE(cache.drawList(2).empty());
    EXPECT_EQ(cache.drawList(2)[0].firstVertex, 7000u);
}

TEST(CoarseDrawTest, TheSolidGroupsLabelRunsPartitionItExactly) {
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(1000));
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

        const uint32_t total = cache.drawSolidCount(lod)
                             + cache.drawFadeOutCount(lod)
                             + cache.drawFadeInCount(lod);
        EXPECT_EQ(total, cache.drawList(lod).size()) << "cascade " << lod;
    }

    EXPECT_EQ(cache.drawProceduralCount(0), 8u);
    EXPECT_EQ(cache.drawLayerCount(0), 0u);
    EXPECT_EQ(cache.drawFallbackCount(0), 0u);
}

TEST(CoarseDrawTest, APluggedChunkIsLabelledAsOneAndStillDrawsItself) {
    MeshResolution cache;

    PendingResolution pending;
    pending.macroIdx = macroOf(0, 0, 0);
    pending.cx = 0; pending.cy = 0; pending.cz = 0;
    pending.lodMask = 0x1;
    pending.lod[0] = blockAt(4000);
    pending.fallbackMask = 0x1;

    std::vector<compute::render::ReleasedRun> released;
    cache.publish(pending, released);

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };

    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawFallbackCount(0), 1u);
    EXPECT_EQ(cache.drawProceduralCount(0), 0u);
    EXPECT_EQ(cache.drawSolidCount(0), 1u);

    ASSERT_EQ(cache.drawList(0).size(), 1u);
    EXPECT_EQ(cache.drawList(0)[0].firstVertex, 4000u);

    EXPECT_EQ(cache.drawResolution().plugUnits, 1u);
    EXPECT_EQ(cache.drawResolution().holeUnits, 0u);
}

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
    real.fallbackMask = 0;
    cache.publish(real, released);

    const float lodMin[SVO_MAX_LODS] = { 0.0f, 1.0e8f, 1.0e9f };
    const float lodMax[SVO_MAX_LODS] = { 1.0e7f, 1.0e8f, 1.0e9f };
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, 0.0f, migratedGrid());

    EXPECT_EQ(cache.drawFallbackCount(0), 0u);
    EXPECT_EQ(cache.drawProceduralCount(0), 1u);
    EXPECT_EQ(cache.drawResolution().plugUnits, 0u);
}
