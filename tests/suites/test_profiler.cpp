#include <gtest/gtest.h>

#include "core/profiler.h"

#include <algorithm>
#include <thread>
#include <vector>

// ============================================================================
// The profiler's STORE, device-free.
//
// The picture the panel draws cannot be checked without a window, and the two GPU
// halves cannot be checked without a device -- but everything they all rest on can:
// how deep a scope is, which lane it lands on, which frame a late result belongs to,
// and what happens when the ring has moved past it. Those are the claims whose
// failure is silent. A wrong depth draws a child at its parent's altitude; a late
// result accepted into a recycled slot draws one frame's GPU work on another
// frame's timeline, and both of those look like findings rather than bugs.
// ============================================================================

using core::ProfileEvent;
using core::ProfileFrame;
using core::ProfileLane;
using core::Profiler;

namespace {

    const ProfileEvent* find(const ProfileFrame& frame, const char* name) {
        const uint32_t id = Profiler::get().intern(name);
        for (const ProfileEvent& event : frame.events) {
            if (event.nameId == id) return &event;
        }
        return nullptr;
    }

    // Every scope in this suite has to do SOMETHING, or an optimiser is free to collapse
    // the begin and end timestamps onto the same instant and a containment assertion
    // becomes a coin toss.
    void burn() {
        volatile uint64_t sink = 0;
        for (uint32_t i = 0; i < 20000u; ++i) sink += i;
        (void)sink;
    }

    class ProfilerTest : public ::testing::Test {
    protected:
        void SetUp() override {
            Profiler& profiler = Profiler::get();
            profiler.setPaused(false);
            profiler.setEnabled(true);
            profiler.reset();
            profiler.setThreadLane(ProfileLane::MainThread);
        }

        void TearDown() override {
            Profiler& profiler = Profiler::get();
            profiler.setPaused(false);
            profiler.setEnabled(true);
            profiler.reset();
        }
    };

    TEST_F(ProfilerTest, ANestedScopeIsOneDeeperThanItsParent) {
        Profiler& profiler = Profiler::get();

        profiler.beginFrame(1);
        {
            PROFILE_CPU("outer");
            burn();
            {
                PROFILE_CPU("inner");
                burn();
            }
        }
        profiler.endFrame();

        ProfileFrame frame;
        ASSERT_TRUE(profiler.copyFrame(1, frame));

        const ProfileEvent* outer = find(frame, "outer");
        const ProfileEvent* inner = find(frame, "inner");
        ASSERT_NE(outer, nullptr);
        ASSERT_NE(inner, nullptr);

        EXPECT_EQ(outer->depth, 0u);
        EXPECT_EQ(inner->depth, 1u);

        EXPECT_GE(inner->startMs, outer->startMs)
            << "a child that starts before its parent draws outside the bar it sits under";
        EXPECT_LE(inner->endMs, outer->endMs);
    }

    TEST_F(ProfilerTest, TwoLanesDrivenFromOneThreadDoNotNestInsideEachOther) {
        Profiler& profiler = Profiler::get();

        profiler.beginFrame(2);
        {
            PROFILE_CPU_LANE(ProfileLane::MainThread, "loop");
            burn();
            {
                // Render submission happens on the main thread but belongs to the Render
                // lane. One depth counter per THREAD would file this at depth 1 and draw
                // it as a child of the frame loop.
                PROFILE_CPU_LANE(ProfileLane::Render, "submit");
                burn();
            }
        }
        profiler.endFrame();

        ProfileFrame frame;
        ASSERT_TRUE(profiler.copyFrame(2, frame));

        const ProfileEvent* loop   = find(frame, "loop");
        const ProfileEvent* submit = find(frame, "submit");
        ASSERT_NE(loop, nullptr);
        ASSERT_NE(submit, nullptr);

        EXPECT_EQ(loop->lane,   static_cast<uint8_t>(ProfileLane::MainThread));
        EXPECT_EQ(submit->lane, static_cast<uint8_t>(ProfileLane::Render));

        EXPECT_EQ(loop->depth,   0u);
        EXPECT_EQ(submit->depth, 0u)
            << "the Render lane's own first scope is a root of that lane, not a child of "
               "whatever the main thread happened to have open";
    }

    TEST_F(ProfilerTest, AScopeOutsideAnyFrameIsDropped) {
        Profiler& profiler = Profiler::get();

        {
            PROFILE_CPU("orphan");
            burn();
        }

        ProfileFrame frame;
        EXPECT_FALSE(profiler.copyFrame(0, frame));
        EXPECT_TRUE(frame.events.empty());
    }

    TEST_F(ProfilerTest, PauseHoldsTheRingStillAndRecordsNothingNew) {
        Profiler& profiler = Profiler::get();

        profiler.beginFrame(7);
        {
            PROFILE_CPU("kept");
            burn();
        }
        profiler.endFrame();

        profiler.setPaused(true);

        for (uint64_t frameIndex = 8; frameIndex < 12; ++frameIndex) {
            profiler.beginFrame(frameIndex);
            {
                PROFILE_CPU("discarded");
                burn();
            }
            profiler.endFrame();
        }

        ProfileFrame frame;
        ASSERT_TRUE(profiler.copyFrame(7, frame))
            << "pausing must not cost the frame the user paused to look at";
        EXPECT_NE(find(frame, "kept"), nullptr);

        for (uint64_t frameIndex = 8; frameIndex < 12; ++frameIndex) {
            ProfileFrame later;
            EXPECT_FALSE(profiler.copyFrame(frameIndex, later))
                << "frame " << frameIndex << " was recorded while paused";
        }

        EXPECT_EQ(profiler.newestClosedFrame(), 7u);
    }

    TEST_F(ProfilerTest, ALateGpuResultLandsInTheFrameItNames) {
        Profiler& profiler = Profiler::get();

        for (uint64_t frameIndex = 1; frameIndex <= 4; ++frameIndex) {
            profiler.beginFrame(frameIndex);
            profiler.endFrame();
        }

        // Three frames after the fact, which is how a fenced readback actually behaves.
        profiler.submitEvent(1, ProfileLane::GpuGraphics, profiler.intern("late pass"),
                             0.25f, 1.75f, 0);

        ProfileFrame frame;
        ASSERT_TRUE(profiler.copyFrame(1, frame));

        const ProfileEvent* late = find(frame, "late pass");
        ASSERT_NE(late, nullptr);
        EXPECT_EQ(late->lane, static_cast<uint8_t>(ProfileLane::GpuGraphics));
        EXPECT_FLOAT_EQ(late->startMs, 0.25f);
        EXPECT_FLOAT_EQ(late->endMs,   1.75f);

        ProfileFrame current;
        ASSERT_TRUE(profiler.copyFrame(4, current));
        EXPECT_EQ(find(current, "late pass"), nullptr)
            << "a result that names frame 1 must not appear on frame 4's timeline";
    }

    TEST_F(ProfilerTest, ARecycledSlotRefusesALateResultRatherThanStealingIt) {
        Profiler& profiler = Profiler::get();

        // Frame 1 and frame 1 + kRingFrames share a slot. Accepting the older one's result
        // into the newer one would draw one frame's GPU work on another's timeline, which
        // reads as a finding rather than as a bug.
        const uint64_t last = 1u + Profiler::kRingFrames;
        for (uint64_t frameIndex = 1; frameIndex <= last; ++frameIndex) {
            profiler.beginFrame(frameIndex);
            profiler.endFrame();
        }

        const uint32_t droppedBefore = profiler.droppedEvents();

        profiler.submitEvent(1, ProfileLane::GpuCompute, profiler.intern("stale wave"),
                             0.0f, 5.0f, 0);

        EXPECT_EQ(profiler.droppedEvents(), droppedBefore + 1u);

        ProfileFrame frame;
        ASSERT_TRUE(profiler.copyFrame(last, frame));
        EXPECT_EQ(find(frame, "stale wave"), nullptr);

        EXPECT_FALSE(profiler.copyFrame(1, frame))
            << "frame 1's slot belongs to frame " << last << " now";
    }

    TEST_F(ProfilerTest, TheStripCountsTopLevelGpuZonesOnce) {
        Profiler& profiler = Profiler::get();

        profiler.beginFrame(3);
        profiler.endFrame();

        // One wave with two children, exactly as the mesher records it. Summing every zone
        // would report 8 ms of GPU for 4 ms of work.
        profiler.submitEvent(3, ProfileLane::GpuCompute, profiler.intern("MC Wave"),
                             0.0f, 4.0f, 0);
        profiler.submitEvent(3, ProfileLane::GpuCompute, profiler.intern("Extract cells"),
                             0.0f, 1.0f, 1);
        profiler.submitEvent(3, ProfileLane::GpuCompute, profiler.intern("Count + scan + generate"),
                             1.0f, 4.0f, 1);

        std::vector<core::ProfileFrameSummary> summaries;
        profiler.copySummaries(summaries);

        const auto found = std::find_if(summaries.begin(), summaries.end(),
                                        [](const core::ProfileFrameSummary& summary) {
                                            return summary.valid && summary.index == 3u;
                                        });
        ASSERT_NE(found, summaries.end());
        EXPECT_FLOAT_EQ(found->gpuComputeMs, 4.0f);
        EXPECT_FLOAT_EQ(found->gpuGraphicsMs, 0.0f);
    }

    TEST_F(ProfilerTest, AWorkerThreadLandsOnTheWorkerLane) {
        Profiler& profiler = Profiler::get();

        profiler.beginFrame(5);

        std::thread worker([] {
            // The default lane, deliberately: a thread nobody has named is a worker, not
            // a second main thread whose scopes would interleave with the frame loop's.
            PROFILE_CPU("bake step");
            burn();
        });
        worker.join();

        profiler.endFrame();

        ProfileFrame frame;
        ASSERT_TRUE(profiler.copyFrame(5, frame));

        const ProfileEvent* step = find(frame, "bake step");
        ASSERT_NE(step, nullptr);
        EXPECT_EQ(step->lane, static_cast<uint8_t>(ProfileLane::Worker));
        EXPECT_EQ(step->depth, 0u);
    }

    TEST_F(ProfilerTest, DisablingTheProfilerStopsEveryScopeAtTheSource) {
        Profiler& profiler = Profiler::get();

        profiler.setEnabled(false);

        profiler.beginFrame(9);
        {
            PROFILE_CPU("expensive");
            burn();
        }
        profiler.endFrame();

        ProfileFrame frame;
        EXPECT_FALSE(profiler.copyFrame(9, frame));
    }

    TEST_F(ProfilerTest, AnInternedNameKeepsItsIdAndItsColour) {
        Profiler& profiler = Profiler::get();

        const uint32_t first  = profiler.intern("Phase 4: mesh");
        const uint32_t second = profiler.intern("Phase 4: mesh");
        EXPECT_EQ(first, second);

        EXPECT_EQ(profiler.nameOf(first), "Phase 4: mesh");
        EXPECT_EQ(profiler.colourOf(first), profiler.colourOf(second));

        // Opaque, or a scope's bar is drawn against whatever is behind it.
        EXPECT_EQ(profiler.colourOf(first) & 0xFF000000u, 0xFF000000u);

        EXPECT_NE(profiler.colourOf(first), profiler.colourOf(profiler.intern("Phase 1: build queues")));
    }
}
