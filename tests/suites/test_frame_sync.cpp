// Device-free: the value schedule on the shared CUDA/D3D12 timeline.
//
// The property that matters is not arithmetic, it is WHO can release a wait. CUDA and the
// graphics queue signal disjoint halves of the timeline, so a wait for a value one side
// never publishes can only be released by the other. When both sides signalled the same
// value -- which the editor's loop did -- each side's own signal from the previous frame
// already satisfied its wait this frame, and a handshake that always passes orders nothing:
// the draws of frame N went out alongside the meshing and compaction of frame N.

#include <gtest/gtest.h>

#include "core/frameSync.h"

#include <vector>

using core::FrameSyncValues;
using core::frameSyncFor;
using core::withoutSimulation;

TEST(FrameSyncTest, TheTwoSidesSignalDisjointHalvesOfTheTimeline) {
    uint64_t timeline = 0;

    for (uint32_t frame = 0; frame < 64; ++frame) {
        const FrameSyncValues sync = frameSyncFor(timeline);

        EXPECT_NE(sync.simSignal % 2u, sync.drawSignal % 2u)
            << "frame " << frame << " has both sides signalling the same parity, so each "
               "side's wait is satisfiable by its own previous signal";

        timeline = sync.drawSignal;
    }
}

TEST(FrameSyncTest, TheDrawsWaitOnWhatTheSimulationOfTheSameFrameSignals) {
    const FrameSyncValues sync = frameSyncFor(40);

    EXPECT_EQ(sync.drawWait, sync.simSignal)
        << "the queue is not waiting for this frame's meshing and compaction, which is the "
           "whole reason the fence exists";
    EXPECT_GT(sync.drawSignal, sync.simSignal);
}

TEST(FrameSyncTest, TheSimulationWaitsOnWhatThePreviousFramesDrawsSignal) {
    const FrameSyncValues first  = frameSyncFor(0);
    const FrameSyncValues second = frameSyncFor(first.drawSignal);

    EXPECT_EQ(second.simWait, first.drawSignal)
        << "this frame's compaction is not ordered behind the previous frame's draws, so it "
           "can overwrite the buffer they are still reading";
}

TEST(FrameSyncTest, TheTimelineOnlyEverMovesForward) {
    uint64_t timeline = 0;
    uint64_t last     = 0;

    for (uint32_t frame = 0; frame < 256; ++frame) {
        const FrameSyncValues sync = frameSyncFor(timeline);

        EXPECT_GE(sync.simWait, last);
        EXPECT_GT(sync.simSignal, sync.simWait);
        EXPECT_GT(sync.drawSignal, sync.drawWait);

        last     = sync.drawSignal;
        timeline = sync.drawSignal;
    }
}

TEST(FrameSyncTest, AFrameWithNoSimulationLeavesTheQueueWaitingOnNothingUnpublished) {
    uint64_t timeline = 0;

    // Frame zero runs, frame one does not, frame two runs again. The middle frame is the
    // one that used to hang: it advanced the counter, so the queue was told to wait on a
    // value CUDA had never produced, and present() blocked with no error and no log.
    std::vector<bool> simulated = { true, false, true, false, false, true };

    for (size_t frame = 0; frame < simulated.size(); ++frame) {
        FrameSyncValues sync = frameSyncFor(timeline);
        if (!simulated[frame]) sync = withoutSimulation(sync);

        if (simulated[frame]) {
            EXPECT_EQ(sync.drawWait, sync.simSignal);
        } else {
            EXPECT_LE(sync.drawWait, timeline)
                << "frame " << frame << " has no simulation, so the only value the queue may "
                   "wait on is one that has already been published";
        }

        timeline = sync.drawSignal;
    }
}

TEST(FrameSyncTest, TheFirstFrameAsksTheSimulationToWaitForNothing) {
    const FrameSyncValues sync = frameSyncFor(0);

    EXPECT_EQ(sync.simWait, 0u)
        << "0 is the sentinel both sides read as 'no wait'; anything else on frame zero is a "
           "wait on a value no previous frame existed to signal";
    EXPECT_GT(sync.simSignal, 0u);
}
