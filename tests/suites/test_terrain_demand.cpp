#include "physics/terrainDemand.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
    using namespace physics;
    constexpr DemandGrid mountain{{-1000,-50,-1000}, {1000,250,1000}, 2000.0 / 4096};
    using Status = TerrainDemand::Status;

    bool contains(const TerrainDemand& demand, ChunkKey key) {
        return std::any_of(demand.pages.begin(), demand.pages.end(),
                           [&](const DemandPage& p) { return p.key == key; });
    }

    TEST(TerrainDemand, QuadraticRingsIncludeInnerBoundary) {
        EXPECT_EQ(terrainDemandLod(0), 4u);
        for (unsigned level = 4; level < 10; ++level) {
            const double radius = 200 * std::sqrt(double(1u << (level - 4)));
            EXPECT_EQ(terrainDemandLod(radius), level);
            EXPECT_EQ(terrainDemandLod(radius + 0.001), level + 1);
        }
        EXPECT_EQ(terrainDemandLod(1e9), 10u);
    }

    TEST(TerrainDemand, MountainPitchAndClippedTopPage) {
        Double3 low{}, high{};
        ASSERT_TRUE(terrainPageBounds(mountain, {7,1,7,4}, low, high));
        EXPECT_DOUBLE_EQ(low.x, 750);
        EXPECT_DOUBLE_EQ(low.y, 200);
        EXPECT_DOUBLE_EQ(high.y, 250);
        EXPECT_DOUBLE_EQ((high.z - low.z) / 32, 7.8125);
        EXPECT_FALSE(terrainPageBounds(mountain, {8,1,7,4}, low, high));
        EXPECT_FALSE(terrainPageBounds(mountain, {0,2,0,4}, low, high));
        EXPECT_FALSE(terrainPageBounds(mountain, {-1,0,0,4}, low, high));
    }

    TEST(TerrainDemand, SharedCornerIncludesEightNeighborsOnceAcrossBodies) {
        DemandPolicy policy;
        policy.reach = 0;
        const DemandBody atCorner{{0,200,0},{},{}};
        auto plan = planTerrainDemand(mountain, {atCorner, atCorner}, policy);
        ASSERT_EQ(plan.status, Status::Complete);
        EXPECT_EQ(plan.pages.size(), 8u);
        for (int i = 0; i < 8; ++i)
            EXPECT_TRUE(contains(plan, {3+(i&1), (i>>1)&1, 3+(i>>2), 4}));
    }

    TEST(TerrainDemand, SweepsAheadAtMeasuredLatencyAndIncludesDistantBody) {
        DemandPolicy policy;
        policy.readySeconds = 0.9;
        policy.marginSeconds = 0.1;
        policy.reach = 0;
        DemandBody camera{{-280,100,10}, {150,0,0}, {0.4,1,0.4}};
        const DemandBody farBody{{900,100,-900},{},{5,5,5}};
        auto slow = planTerrainDemand(mountain, {camera, farBody}, policy);
        ASSERT_EQ(slow.status, Status::Complete);
        EXPECT_TRUE(contains(slow, {2,0,4,4}));
        EXPECT_TRUE(contains(slow, {3,0,4,4}));
        EXPECT_FALSE(contains(slow, {4,0,4,4}));
        EXPECT_TRUE(contains(slow, {7,0,0,4}));
        camera.velocity.x = 300;
        const auto fast = planTerrainDemand(mountain, {camera, farBody}, policy);
        ASSERT_EQ(fast.status, Status::Complete);
        EXPECT_TRUE(contains(fast, {4,0,4,4}));
    }

    TEST(TerrainDemand, FinerContactReplacesParentAndPreservesSelectableBaseline) {
        const DemandBody camera{{10,100,10},{},{}};
        const auto baseline = planTerrainDemand(mountain, {camera});
        ASSERT_EQ(baseline.status, Status::Complete);
        EXPECT_TRUE(contains(baseline, {4,0,4,4}));
        DemandPolicy policy;
        policy.contactLod = 2;
        const auto fine = planTerrainDemand(mountain, {camera}, policy);
        ASSERT_EQ(fine.status, Status::Complete);
        EXPECT_TRUE(contains(fine, {16,2,16,2}));
        EXPECT_FALSE(contains(fine, {4,0,4,4}));
        EXPECT_FALSE(contains(fine, {8,1,8,3}));
    }

    TEST(TerrainDemand, HugeGridAndLongSweepStayBoundedWithoutDroppingCurrentContact) {
        DemandGrid large{{0,0,0},{5e8,5e8,5e8},0.01};
        DemandPolicy policy;
        policy.maxPages = 8;
        const DemandBody body{{1,1,1},{1e8,1e8,1e8},{}};
        const auto plan = planTerrainDemand(large, {body}, policy);
        EXPECT_EQ(plan.status, Status::Exhausted);
        EXPECT_TRUE(contains(plan, {0,0,0,4}));
        EXPECT_LE(plan.pages.size(), policy.maxPages);
        EXPECT_LE(plan.nodesTested, 1 + 8 * (32 + policy.maxPages));
        policy.maxPages = 0;
        EXPECT_EQ(planTerrainDemand(large, {body}, policy).status, Status::Exhausted);
    }

    TEST(TerrainDemand, InvalidInputCannotProveEmptyCoverage) {
        DemandBody invalid{};
        invalid.velocity.x = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(planTerrainDemand(mountain, {invalid}).status, Status::Invalid);
        EXPECT_EQ(planTerrainDemand(mountain, {}).status, Status::Complete);
    }
}
