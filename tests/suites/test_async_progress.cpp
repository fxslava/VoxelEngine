#include <gtest/gtest.h>

#include "core/asyncProgress.h"

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

using core::AsyncProgress;

TEST(AsyncProgressTest, AFreshProgressIsIdleAtZero) {
    AsyncProgress progress;

    EXPECT_EQ(progress.state(), AsyncProgress::State::Idle);
    EXPECT_FALSE(progress.isRunning());
    EXPECT_FALSE(progress.isSettled());
    EXPECT_FLOAT_EQ(progress.fraction(), 0.0f);
    EXPECT_TRUE(progress.status().empty());
}

TEST(AsyncProgressTest, APhaseOwnsItsOwnSliceOfTheBar) {
    AsyncProgress progress;
    progress.begin("Starting");

    progress.beginPhase(0, 4, "First");
    EXPECT_FLOAT_EQ(progress.fraction(), 0.0f);
    progress.setPhaseFraction(0.5f);
    EXPECT_FLOAT_EQ(progress.fraction(), 0.125f)
        << "half of the first of four phases is not an eighth of the whole bar, so the phases "
           "do not tile the range and the bar will jump";

    progress.beginPhase(2, 4, "Third");
    EXPECT_FLOAT_EQ(progress.fraction(), 0.5f);
    progress.setPhaseFraction(1.0f);
    EXPECT_FLOAT_EQ(progress.fraction(), 0.75f);

    EXPECT_EQ(progress.status(), "Third");
}

TEST(AsyncProgressTest, TheBarIsClampedAtBothEnds) {
    AsyncProgress progress;
    progress.begin("Starting");

    progress.setFraction(-4.0f);
    EXPECT_FLOAT_EQ(progress.fraction(), 0.0f);

    progress.setFraction(9.0f);
    EXPECT_FLOAT_EQ(progress.fraction(), 1.0f);

    progress.beginPhase(3, 3, "Past the end");
    progress.setPhaseFraction(2.0f);
    EXPECT_LE(progress.fraction(), 1.0f)
        << "a phase index at or past the count drove the bar past full; the overlay would draw "
           "a bar wider than its own frame";
}

TEST(AsyncProgressTest, FinishingSettlesTheStateAndFillsTheBar) {
    AsyncProgress progress;
    progress.begin("Starting");
    progress.setFraction(0.3f);

    progress.finish(true, "Ready");
    EXPECT_TRUE(progress.isSettled());
    EXPECT_FALSE(progress.failed());
    EXPECT_FALSE(progress.isRunning());
    EXPECT_FLOAT_EQ(progress.fraction(), 1.0f);
    EXPECT_EQ(progress.status(), "Ready");

    AsyncProgress broken;
    broken.begin("Starting");
    broken.finish(false, "Could not start CUDA");
    EXPECT_TRUE(broken.isSettled());
    EXPECT_TRUE(broken.failed());
}

TEST(AsyncProgressTest, AReaderNeverSeesATornStatusWhileAWorkerPublishes) {
    AsyncProgress progress;
    progress.begin("Starting");

    constexpr uint32_t kSteps = 4000;

    const std::vector<std::string> labels = {
        "Starting the compute device",
        "Starting physics",
        "Loading the scene",
        "Streaming assets",
    };

    std::atomic<bool> stop{ false };

    std::thread worker([&] {
        for (uint32_t i = 0; i < kSteps; ++i) {
            progress.beginPhase(i % 4, 4, labels[i % 4]);
            progress.setPhaseFraction(static_cast<float>(i % 100) / 100.0f);
        }
        progress.finish(true, "Ready");
        stop.store(true, std::memory_order_release);
    });

    uint32_t samples = 0;
    while (!stop.load(std::memory_order_acquire)) {
        const float fraction = progress.fraction();
        const std::string status = progress.status();

        ASSERT_GE(fraction, 0.0f);
        ASSERT_LE(fraction, 1.0f);

        if (!status.empty() && status != "Ready" && status != "Starting") {
            bool known = false;
            for (const std::string& label : labels) known = known || (status == label);
            ASSERT_TRUE(known)
                << "the reader saw '" << status << "', which is not a whole label. The status "
                   "string is being read while it is written";
        }
        ++samples;
    }

    worker.join();

    EXPECT_GT(samples, 0u);
    EXPECT_TRUE(progress.isSettled());
    EXPECT_EQ(progress.status(), "Ready");
}

TEST(AsyncProgressTest, ResetPutsItBackWhereItStarted) {
    AsyncProgress progress;
    progress.begin("Starting");
    progress.beginPhase(1, 2, "Halfway");
    progress.finish(true, "Ready");

    progress.reset();

    EXPECT_EQ(progress.state(), AsyncProgress::State::Idle);
    EXPECT_FLOAT_EQ(progress.fraction(), 0.0f);
    EXPECT_TRUE(progress.status().empty());
}
