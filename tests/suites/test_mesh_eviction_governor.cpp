#include <gtest/gtest.h>

#include "compute/memory/meshBudget.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/cascadeBudgetCoordinator.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

using compute::render::MeshResolution;
using compute::render::MeshRun;
using compute::render::PendingResolution;
using compute::render::ReleasedRun;
using compute::svo::SVO_MAX_LODS;

namespace {
    constexpr uint32_t kGridX = 16, kGridY = 1, kGridZ = 16;

    uint32_t macroOf(uint32_t cx, uint32_t cz) { return cz * kGridX + cx; }

    MeshRun runOf(uint32_t vertices) {
        MeshRun run;
        run.firstVertex = 0;
        run.vertexCount = vertices;
        run.capacity    = vertices;
        return run;
    }

    void publish(MeshResolution& resolution, uint32_t cx, uint32_t cz,
                 uint32_t lod, uint32_t vertices) {
        PendingResolution pending;
        pending.macroIdx = macroOf(cx, cz);
        pending.cx = cx; pending.cy = 0; pending.cz = cz;
        pending.generation = 1;
        pending.lodMask = static_cast<uint16_t>(1u << lod);
        pending.lod[lod] = runOf(vertices);

        std::vector<ReleasedRun> released;
        resolution.publish(pending, released);
    }

    struct Held {
        uint64_t byLod[SVO_MAX_LODS] = {0};
        uint32_t chunksByLod[SVO_MAX_LODS] = {0};

        uint64_t total() const {
            uint64_t sum = 0;
            for (uint64_t v : byLod) sum += v;
            return sum;
        }
    };

    Held heldBy(const MeshResolution& resolution) {
        Held held;
        for (const auto& [macroIdx, record] : resolution.records()) {
            (void)macroIdx;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (!record.lod[lod].valid()) continue;
                held.byLod[lod] += record.lod[lod].vertexCount;
                ++held.chunksByLod[lod];
            }
        }
        return held;
    }

    constexpr uint32_t kLod0Vertices = 20000;
    constexpr uint32_t kLod1Vertices = 6000;
    constexpr uint32_t kLod2Vertices = 2000;

    void buildWorld(MeshResolution& resolution) {
        for (uint32_t cz = 0; cz < kGridZ; ++cz) {
            for (uint32_t cx = 0; cx < kGridX; ++cx) {
                publish(resolution, cx, cz, 0, kLod0Vertices);

                if ((cx % 2) == 0 && (cz % 2) == 0) publish(resolution, cx, cz, 1, kLod1Vertices);
                if ((cx % 4) == 0 && (cz % 4) == 0) publish(resolution, cx, cz, 2, kLod2Vertices);
            }
        }
    }

    // There is no other kind. The rings this used to have to neutralise -- one outer
    // distance per cascade, set to 1e9 so the demotion pass would not fire and hide what
    // these tests are about -- do not exist any more.
    compute::memory::MeshBudgetCeiling ceilingOnly(uint64_t budgetVertices) {
        compute::memory::MeshBudgetCeiling ceiling;
        ceiling.budgetVertices = budgetVertices;
        return ceiling;
    }

}

TEST(MeshEvictionGovernorTest, CoverageSurvivesAnyPressureThatDetailCanAbsorb) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);
    ASSERT_GT(before.byLod[0], 0u);
    ASSERT_GT(before.byLod[1], 0u);
    ASSERT_GT(before.byLod[2], 0u);

    const uint64_t ceiling = before.byLod[1] + before.byLod[2] + (before.byLod[0] / 4);
    ASSERT_LT(ceiling, before.total());

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released);

    const Held after = heldBy(resolution);

    EXPECT_EQ(after.byLod[1], before.byLod[1])
        << "LOD1 coverage was surrendered while LOD0 detail was still resident";
    EXPECT_EQ(after.byLod[2], before.byLod[2])
        << "LOD2 coverage was surrendered while LOD0 detail was still resident";
    EXPECT_LT(after.byLod[0], before.byLod[0]) << "the ceiling freed nothing at all";
    EXPECT_LE(after.total(), ceiling) << "the ceiling was not met";
}

TEST(MeshEvictionGovernorTest, NoCoarseRunIsTakenWhileAnyDetailRemains) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);

    const uint64_t ceiling = before.byLod[2] / 2;

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released);

    uint32_t lod0Remaining = before.chunksByLod[0];
    for (const ReleasedRun& run : released) {
        if (run.lod == 0) {
            ASSERT_GT(lod0Remaining, 0u) << "more LOD0 runs released than were ever held";
            --lod0Remaining;
            continue;
        }

        EXPECT_EQ(lod0Remaining, 0u)
            << "a LOD" << run.lod << " run was released with " << lod0Remaining
            << " LOD0 runs still resident -- coverage surrendered to keep detail";
    }
}

TEST(MeshEvictionGovernorTest, TheCoarsestCascadeIsTheLastThingSurrendered) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);
    const uint64_t ceiling = before.byLod[2] / 2;

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released);

    uint32_t lod1Remaining = before.chunksByLod[1];
    for (const ReleasedRun& run : released) {
        if (run.lod == 1) {
            ASSERT_GT(lod1Remaining, 0u);
            --lod1Remaining;
            continue;
        }
        if (run.lod < 2) continue;

        EXPECT_EQ(lod1Remaining, 0u)
            << "a LOD" << run.lod << " run was released with " << lod1Remaining
            << " LOD1 runs still resident";
    }
}

TEST(MeshEvictionGovernorTest, FarFieldDetailIsSurrenderedBeforeNearFieldDetail) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);

    const uint64_t ceiling = before.byLod[1] + before.byLod[2] + (before.byLod[0] / 2);

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released);
    ASSERT_FALSE(released.empty());

    const auto distanceOf = [](uint32_t macroIdx) {
        const uint32_t cx = macroIdx % kGridX;
        const uint32_t cz = macroIdx / kGridX;
        return static_cast<double>(cx) * cx + static_cast<double>(cz) * cz;
    };

    double releasedMean = 0.0;
    uint32_t releasedCount = 0;
    for (const ReleasedRun& run : released) {
        if (run.lod != 0) continue;
        releasedMean += distanceOf(run.macroIdx);
        ++releasedCount;
    }
    ASSERT_GT(releasedCount, 0u);
    releasedMean /= releasedCount;

    double keptMean = 0.0;
    uint32_t keptCount = 0;
    for (const auto& [macroIdx, record] : resolution.records()) {
        if (!record.lod[0].valid()) continue;
        keptMean += distanceOf(macroIdx);
        ++keptCount;
    }
    ASSERT_GT(keptCount, 0u);
    keptMean /= keptCount;

    EXPECT_GT(releasedMean, keptMean)
        << "the governor surrendered NEAR detail and kept FAR detail";
}

TEST(MeshEvictionGovernorTest, VisibleDetailIsSurrenderedBeforeInvisibleCoverage) {
    MeshResolution resolution;
    buildWorld(resolution);

    std::vector<uint32_t> visible;
    for (uint32_t cz = 0; cz < kGridZ; ++cz) {
        for (uint32_t cx = 0; cx < kGridX / 2; ++cx) visible.push_back(macroOf(cx, cz));
    }
    resolution.setVisibleChunks(visible.data(), static_cast<uint32_t>(visible.size()));

    const Held before = heldBy(resolution);

    const uint64_t ceiling = before.byLod[1] + before.byLod[2];
    ASSERT_LT(ceiling, before.total());

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released);

    const Held after = heldBy(resolution);

    EXPECT_EQ(after.byLod[1], before.byLod[1])
        << "an INVISIBLE LOD1 group run was surrendered while VISIBLE LOD0 detail "
           "was still resident -- coverage traded for a close-up";
    EXPECT_EQ(after.byLod[2], before.byLod[2])
        << "an INVISIBLE LOD2 group run was surrendered while VISIBLE LOD0 detail "
           "was still resident";

    for (const ReleasedRun& run : released) {
        EXPECT_EQ(run.lod, 0u)
            << "cascade " << run.lod << " was surrendered while LOD0 detail remained";
    }
}

TEST(MeshEvictionGovernorTest, WithinACascadeTheInvisibleChunksGoFirst) {
    MeshResolution resolution;
    buildWorld(resolution);

    std::vector<uint32_t> visible;
    for (uint32_t cz = 0; cz < kGridZ / 2; ++cz) {
        for (uint32_t cx = 0; cx < kGridX / 2; ++cx) visible.push_back(macroOf(cx, cz));
    }
    resolution.setVisibleChunks(visible.data(), static_cast<uint32_t>(visible.size()));
    ASSERT_EQ(resolution.visibleChunkCount(), visible.size());

    const std::set<uint32_t> onScreen(visible.begin(), visible.end());
    const Held before = heldBy(resolution);

    const uint64_t ceiling = before.total() - (kLod0Vertices * 8);

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released);
    ASSERT_FALSE(released.empty());

    for (const ReleasedRun& run : released) {
        EXPECT_EQ(run.lod, 0u) << "coverage was taken when invisible detail would have paid";
        EXPECT_EQ(onScreen.count(run.macroIdx), 0u)
            << "chunk " << run.macroIdx << " is on screen and was taken while "
               "invisible detail was still resident";
    }
}

TEST(MeshEvictionGovernorTest, AdaptiveHonoursRealAncestorAtDifferentAnchor) {
    MeshResolution resolution;
    publish(resolution,1,0,0,100);
    publish(resolution,0,0,1,40);
    publish(resolution,5,0,0,100);
    const auto visible = macroOf(1,0);
    resolution.setVisibleChunks(&visible,1);
    auto cap=ceilingOnly(140);
    cap.adaptive=true;
    std::unordered_set<uint64_t> demand{
        compute::svo::makePageKey(1,0,0,0),compute::svo::makePageKey(5,0,0,0)};
    std::vector<ReleasedRun> released;
    auto plan=resolution.enforceBudget(0,0,0,cap,released,&demand);
    ASSERT_EQ(plan.drops.size(),1u);
    EXPECT_EQ(plan.drops[0].macroIdx,visible);
    EXPECT_TRUE(resolution.find(macroOf(5,0))->lod[0].valid());
    EXPECT_TRUE(resolution.find(macroOf(0,0))->lod[1].valid());
}

TEST(MeshEvictionGovernorTest, AdaptiveNeverSurrendersChildAndLastAncestorInOneSweep) {
    MeshResolution resolution;
    publish(resolution,1,0,0,100);
    publish(resolution,0,0,1,40);
    auto cap=ceilingOnly(30);
    cap.adaptive=true;
    std::unordered_set<uint64_t> demand{compute::svo::makePageKey(1,0,0,0)};
    std::vector<ReleasedRun> released;
    auto plan=resolution.enforceBudget(0,0,0,cap,released,&demand);
    EXPECT_FALSE(plan.withinBudget);
    ASSERT_EQ(plan.drops.size(),1u);
    EXPECT_EQ(plan.verticesAfter,40u);
    ASSERT_NE(resolution.find(macroOf(0,0)),nullptr);
    EXPECT_TRUE(resolution.find(macroOf(0,0))->lod[1].valid());
}
