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
        DemandPolicy baseline;
        baseline.nested = false;
        EXPECT_EQ(terrainDemandLod(0, baseline), 4u);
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
        policy.nested = false;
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
        policy.nested = false;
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
        DemandPolicy baselinePolicy;
        baselinePolicy.nested = false;
        baselinePolicy.refine = {{4,0,4,4}};
        const auto baseline = planTerrainDemand(mountain, {camera}, baselinePolicy);
        ASSERT_EQ(baseline.status, Status::Complete);
        EXPECT_TRUE(contains(baseline, {4,0,4,4}));
        const auto fine = planTerrainDemand(mountain, {camera});
        ASSERT_EQ(fine.status, Status::Complete);
        EXPECT_TRUE(contains(fine, {64,9,64,0}));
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
        EXPECT_TRUE(contains(plan, {3,3,3,0}));
        EXPECT_LE(plan.pages.size(), policy.maxPages);
        EXPECT_LE(plan.nodesTested, 1 + 8 * (32 + policy.maxPages));
        policy.maxPages = 0;
        EXPECT_EQ(planTerrainDemand(large, {body}, policy).status, Status::Exhausted);
    }

    TEST(TerrainDemand, NestedRadiiAreConfigurableAndInclusive) {
        const double defaults[] = {5, 10, 20, 40};
        DemandPolicy custom;
        custom.radii = {2, 4, 8, 16};
        for (unsigned lod = 0; lod < 4; ++lod) {
            EXPECT_EQ(terrainDemandLod(defaults[lod]), lod);
            EXPECT_EQ(terrainDemandLod(defaults[lod] + 0.001), lod + 1);
            EXPECT_EQ(terrainDemandLod(custom.radii[lod], custom), lod);
            EXPECT_EQ(terrainDemandLod(custom.radii[lod] + 0.001, custom), lod + 1);
        }
        custom.radii = {2, 1, 8, 16};
        EXPECT_EQ(planTerrainDemand(mountain, {}, custom).status, Status::Invalid);
        custom.radii = {2, 4, 8, 201};
        EXPECT_EQ(planTerrainDemand(mountain, {}, custom).status, Status::Invalid);
    }

    TEST(TerrainDemand, OneTopologyHintReplacesExactlyOneInteriorLeafWithEightChildren) {
        const DemandBody eye{{10,100,10},{},{}};
        auto plan = planTerrainDemand(mountain, {eye});
        ASSERT_EQ(plan.status, Status::Complete);
        auto interior = std::find_if(plan.pages.begin(), plan.pages.end(), [](const DemandPage& p) {
            return p.key.lod == 1 && p.key.y < 9;
        });
        ASSERT_NE(interior, plan.pages.end());
        const auto k = interior->key;
        DemandPolicy policy;
        policy.refine = {k, k};
        auto fine = planTerrainDemand(mountain, {eye}, policy);
        ASSERT_EQ(fine.status, Status::Complete);
        EXPECT_FALSE(contains(fine, k));
        EXPECT_EQ(fine.pages.size(), plan.pages.size() + 7);
        for (int i = 0; i < 8; ++i)
            EXPECT_TRUE(contains(fine, {2*k.x+(i&1), 2*k.y+((i>>1)&1), 2*k.z+(i>>2), 0}));
        for (const auto& page : plan.pages)
            if (page.key != k) EXPECT_TRUE(contains(fine, page.key));
        policy.refine.resize(513);
        EXPECT_EQ(planTerrainDemand(mountain, {eye}, policy).status, Status::Invalid);
    }

    TEST(TerrainDemand, CompleteNestedPlanTilesClippedMountainWithoutOverlaps) {
        const auto plan = planTerrainDemand(mountain, {{{10,100,10},{},{}}});
        ASSERT_EQ(plan.status, Status::Complete);
        double total = 0;
        for (size_t i = 0; i < plan.pages.size(); ++i) {
            Double3 a, b;
            ASSERT_TRUE(terrainPageBounds(mountain, plan.pages[i].key, a, b));
            total += (b.x-a.x)*(b.y-a.y)*(b.z-a.z);
            EXPECT_LE(plan.pages[i].key.lod, terrainDemandLod(plan.pages[i].distance));
            for (size_t j = 0; j < i; ++j) {
                Double3 c, d;
                ASSERT_TRUE(terrainPageBounds(mountain, plan.pages[j].key, c, d));
                EXPECT_TRUE(b.x <= c.x || d.x <= a.x || b.y <= c.y || d.y <= a.y ||
                            b.z <= c.z || d.z <= a.z);
            }
        }
        EXPECT_DOUBLE_EQ(total, 2000.0 * 300 * 2000);
    }

    TEST(TerrainDemand, BothCurrentCentresPrecedeBroadSweepsUnderPressure) {
        DemandPolicy policy;
        policy.maxPages = 2;
        const DemandBody camera{{0,200,0},{300,0,0},{1,1,1}};
        const DemandBody falling{{900,100,-900},{0,-150,0},{20,20,20}};
        const auto plan = planTerrainDemand(mountain, {camera, falling}, policy);
        ASSERT_EQ(plan.status, Status::Exhausted);
        ASSERT_EQ(plan.pages.size(), 2u);
        EXPECT_TRUE(contains(plan, {64,16,64,0}));
        EXPECT_TRUE(contains(plan, {121,9,6,0}));
    }

    TEST(TerrainDemand, DrivingUsesFixedResolutionAndBrakingCorridorNotViewDirection) {
        // 16 m pages and a body centred in page 10 in each dimension.
        const DemandGrid grid{{0,0,0},{512,512,512},.5};
        DemandPolicy p;
        p.prediction=128;
        p.reach=64;
        p.detail=16;
        p.maxPages=1024;
        DemandBody car{{168,168,168},{},{2,2,2}};
        const auto parked=planTerrainDemand(grid,{car},p);
        ASSERT_EQ(parked.status,Status::Complete);
        EXPECT_TRUE(contains(parked,{14,10,10,0}));
        EXPECT_FALSE(contains(parked,{17,10,10,0}));

        car.velocity.x=40;
        const auto driving=planTerrainDemand(grid,{car},p);
        ASSERT_EQ(driving.status,Status::Complete);
        EXPECT_TRUE(contains(driving,{17,10,10,0}));
        EXPECT_FALSE(contains(driving,{10,10,17,0}));
        EXPECT_FALSE(contains(driving,{19,10,10,0}));
        for (const auto& page:driving.pages) EXPECT_EQ(page.key.lod,0u);
        car.velocity={0,-40,0};
        const auto falling=planTerrainDemand(grid,{car},p);
        EXPECT_TRUE(contains(falling,{10,3,10,0}));
        EXPECT_FALSE(contains(falling,{17,10,10,0}));
        car.velocity={40,0,40};
        const auto diagonal=planTerrainDemand(grid,{car},p);
        EXPECT_TRUE(contains(diagonal,{15,10,15,0}));
        EXPECT_FALSE(contains(diagonal,{15,10,10,0}));
    }

    TEST(TerrainDemand, DrivingBudgetKeepsEveryCornerOwnerAheadOfPrediction) {
        DemandPolicy p;
        p.prediction=128;
        p.reach=64;
        p.maxPages=8;
        const auto plan=planTerrainDemand(mountain,{{{0,75,0},{40,-8,0},{2,2,2}}},p);
        ASSERT_EQ(plan.status,Status::Exhausted);
        ASSERT_EQ(plan.pages.size(),8u);
        for (int i=0;i<8;++i)
            EXPECT_TRUE(contains(plan,{63+(i&1),7+((i>>1)&1),63+(i>>2),0}));
        p.prediction=63;
        EXPECT_EQ(planTerrainDemand(mountain,{},p).status,Status::Invalid);
        p.prediction=128;
        p.maxPages=1025;
        EXPECT_EQ(planTerrainDemand(mountain,{},p).status,Status::Invalid);
    }

    TEST(TerrainDemand, InvalidInputCannotProveEmptyCoverage) {
        DemandBody invalid{};
        invalid.velocity.x = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(planTerrainDemand(mountain, {invalid}).status, Status::Invalid);
        EXPECT_EQ(planTerrainDemand(mountain, {}).status, Status::Complete);
    }
}
