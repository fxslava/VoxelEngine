#include "physics/terrainPublication.h"
#include <gtest/gtest.h>

namespace {
    using namespace physics;
    using Occupancy = TerrainOccupancy;
    using Result = TerrainPublishResult;

    constexpr ChunkKey cave{2, 0, 3, 4};
    constexpr auto accept = [](const TerrainTicket&, Occupancy) { return true; };
    constexpr auto unexpected = [](const TerrainTicket&, Occupancy) {
        ADD_FAILURE() << "Invalid or deferred result reached the world";
        return false;
    };

    TEST(TerrainPublication, RetainedSurfaceRequiresDisjointSweptCoverageAcrossAllPendingEdits) {
        TerrainSweepGuard guard;
        const Double3 a{1,1,1},b{2,2,2};
        EXPECT_FALSE(guard.unchanged(a,b));
        guard.include({4,4,4},{6,6,6},1);
        EXPECT_TRUE(guard.unchanged(a,b));
        EXPECT_FALSE(guard.unchanged(a,{3,3,3})); // includes halo
        EXPECT_FALSE(guard.unchanged(a,{10,10,10})); // sweep, not just endpoint
        guard.include({1,1,1},{2,2,2},1);
        EXPECT_FALSE(guard.unchanged(a,b));
        EXPECT_FALSE(guard.unchanged({5,5,5},{6,6,6}));
        EXPECT_TRUE(guard.unchanged({9,9,9},{10,10,10}));
        guard.invalidateAll();
        guard.include({1,1,1},{2,2,2},1);
        EXPECT_FALSE(guard.unchanged({9,9,9},{10,10,10}));
        guard={};
        EXPECT_FALSE(guard.unchanged(a,b));
    }

    TEST(TerrainPublication, ChangedSourceCoalescesAndPreservesLastCoverage) {
        TerrainPublication tracker;
        EXPECT_TRUE(tracker.state(cave).guarded);
        ASSERT_TRUE(tracker.demand(cave, 0));
        auto first = tracker.request(cave);
        ASSERT_TRUE(first);
        EXPECT_FALSE(tracker.request(cave));
        ASSERT_EQ(tracker.publish(*first, Occupancy::Mesh, accept), Result::Installed);
        EXPECT_FALSE(tracker.request(cave));

        ASSERT_TRUE(tracker.demand(cave, 1, TerrainChange::RemovalOnly));
        EXPECT_TRUE(tracker.state(cave).stale);
        EXPECT_FALSE(tracker.state(cave).guarded);
        auto old = tracker.request(cave);
        ASSERT_TRUE(old);
        for (uint64_t token = 2; token <= 50; ++token) {
            ASSERT_TRUE(tracker.demand(cave, token));
            EXPECT_FALSE(tracker.request(cave));
        }
        tracker.demand(cave, 51, TerrainChange::RemovalOnly);
        EXPECT_EQ(tracker.publish(*old, Occupancy::Empty, unexpected), Result::Obsolete);
        EXPECT_EQ(tracker.state(cave).installed, Occupancy::Mesh);
        EXPECT_EQ(tracker.state(cave).installedRevision, 0u);
        EXPECT_TRUE(tracker.state(cave).guarded);
        auto latest = tracker.request(cave);
        ASSERT_TRUE(latest);
        EXPECT_EQ(latest->revision, 51u);
        EXPECT_EQ(tracker.publish(*latest, Occupancy::Solid, accept), Result::Installed);
        EXPECT_EQ(tracker.state(cave).installed, Occupancy::Solid);
        EXPECT_FALSE(tracker.state(cave).stale);
        EXPECT_EQ(tracker.outstanding(), 0u);
    }

    TEST(TerrainPublication, CancelQueuedEditsAndWithdrawalsWithoutDroppingCurrentWork) {
        TerrainPublication tracker;
        tracker.demand(cave, 1);
        auto ticket = tracker.request(cave);
        ASSERT_TRUE(ticket);
        EXPECT_TRUE(tracker.current(*ticket));
        tracker.demand(cave, 2);
        tracker.demand(cave, 1);
        EXPECT_FALSE(tracker.current(*ticket));
        EXPECT_TRUE(tracker.discard(*ticket));
        auto replacement = tracker.request(cave);
        ASSERT_TRUE(replacement);
        EXPECT_TRUE(tracker.current(*replacement));
        EXPECT_FALSE(tracker.discard(*ticket));
        tracker.withdraw(cave);
        EXPECT_FALSE(tracker.current(*replacement));
        tracker.demand(cave, 1);
        auto next = tracker.request(cave);
        ASSERT_TRUE(next);
        EXPECT_TRUE(tracker.discard(*replacement));
        EXPECT_TRUE(tracker.current(*next));
        tracker.replaceScene();
        EXPECT_FALSE(tracker.current(*next));
        EXPECT_TRUE(tracker.discard(*next));
        EXPECT_EQ(tracker.outstanding(), 0u);
    }

    TEST(TerrainPublication, CancelledPreviewCannotReuseEarlierToken) {
        TerrainPublication tracker;
        tracker.demand(cave, 17);
        auto old = tracker.request(cave);
        ASSERT_TRUE(old);
        tracker.demand(cave, 18);
        tracker.demand(cave, 17);
        EXPECT_EQ(tracker.publish(*old, Occupancy::Mesh, unexpected), Result::Obsolete);
        auto retry = tracker.request(cave);
        ASSERT_TRUE(retry);
        EXPECT_NE(retry->generation, old->generation);
        EXPECT_EQ(tracker.publish(*retry, Occupancy::Empty, accept), Result::Installed);
        EXPECT_FALSE(tracker.state(cave).guarded);
        EXPECT_EQ(tracker.state(cave).installed, Occupancy::Empty);
    }

    TEST(TerrainPublication, RecycledKeyAndSceneKeepOldJobsChargedUntilDrain) {
        TerrainPublication tracker;
        tracker.demand(cave, 42);
        auto old = tracker.request(cave);
        ASSERT_TRUE(old);
        tracker.withdraw(cave);
        tracker.demand(cave, 42);
        auto recycled = tracker.request(cave);
        ASSERT_TRUE(recycled);
        EXPECT_EQ(tracker.outstanding(), 2u);
        EXPECT_EQ(tracker.publish(*old, Occupancy::Mesh, unexpected), Result::Obsolete);
        EXPECT_TRUE(tracker.state(cave).inFlight);
        tracker.replaceScene();
        EXPECT_EQ(tracker.size(), 0u);
        EXPECT_EQ(tracker.outstanding(), 1u);
        tracker.demand(cave, 42);
        auto current = tracker.request(cave);
        ASSERT_TRUE(current);
        EXPECT_NE(current->epoch, recycled->epoch);
        EXPECT_EQ(tracker.publish(*current, Occupancy::Mesh, accept), Result::Installed);
        EXPECT_EQ(tracker.publish(*recycled, Occupancy::Empty, unexpected), Result::Obsolete);
        EXPECT_EQ(tracker.publish(*current, Occupancy::Solid, unexpected), Result::Obsolete);
        EXPECT_EQ(tracker.state(cave).installed, Occupancy::Mesh);
        EXPECT_EQ(tracker.outstanding(), 0u);
        EXPECT_EQ(tracker.rejected(), 3u);
    }

    TEST(TerrainPublication, BoundedWorkAndRevalidationAfterDeferral) {
        TerrainPublication tracker;
        auto key = [](int x) { return ChunkKey{x, 2, 0, 4}; };
        for (int i = 0; i < int(tracker.maxPages); ++i) ASSERT_TRUE(tracker.demand(key(i), 1));
        EXPECT_FALSE(tracker.demand(key(-1), 1));
        EXPECT_TRUE(tracker.state(key(-1)).guarded);
        std::array<TerrainTicket, TerrainPublication::maxOutstanding> tickets{};
        for (int i = 0; i < int(tickets.size()); ++i) {
            auto next = tracker.request(key(i));
            ASSERT_TRUE(next);
            tickets[i] = *next;
        }
        EXPECT_FALSE(tracker.request(key(8)));
        for (size_t i = 0; i < tracker.maxPerStep; ++i)
            EXPECT_EQ(tracker.publish(tickets[i], Occupancy::Mesh, accept), Result::Installed);
        EXPECT_EQ(tracker.publish(tickets[4], Occupancy::Mesh, unexpected), Result::Deferred);
        EXPECT_EQ(tracker.outstanding(), 4u);
        tracker.demand(key(4), 2);
        tracker.beginStep();
        EXPECT_EQ(tracker.publish(tickets[4], Occupancy::Mesh, unexpected), Result::Obsolete);
        EXPECT_EQ(tracker.publish(tickets[7], Occupancy::Solid, accept), Result::Installed);
        EXPECT_TRUE(tracker.discard(tickets[5]));
        EXPECT_FALSE(tracker.discard(tickets[5]));
        EXPECT_EQ(tracker.publish(tickets[6], Occupancy::Missing, unexpected), Result::Failed);
        EXPECT_EQ(tracker.outstanding(), 0u);
        EXPECT_TRUE(tracker.state(key(6)).guarded);
        tracker.withdraw(key(5));
        EXPECT_TRUE(tracker.demand(key(-1), 0));
        EXPECT_EQ(tracker.size(), tracker.maxPages);
    }

    TEST(TerrainPublication, FailedInstallLeavesOldShapeGuardedAndRetryable) {
        TerrainPublication tracker;
        tracker.demand(cave, 22);
        auto first = tracker.request(cave);
        ASSERT_TRUE(first);
        ASSERT_EQ(tracker.publish(*first, Occupancy::Mesh, accept), Result::Installed);
        tracker.demand(cave, 23);
        auto replacement = tracker.request(cave);
        ASSERT_TRUE(replacement);
        EXPECT_EQ(tracker.publish(*replacement, Occupancy::Empty,
            [](const TerrainTicket&, Occupancy) { return false; }), Result::Failed);
        EXPECT_EQ(tracker.state(cave).installed, Occupancy::Mesh);
        EXPECT_EQ(tracker.state(cave).installedRevision, 22u);
        EXPECT_TRUE(tracker.state(cave).guarded);
        EXPECT_TRUE(tracker.request(cave));
    }
}
