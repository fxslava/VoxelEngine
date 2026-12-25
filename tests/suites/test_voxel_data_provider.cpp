#include "compute/svo/voxelDataProvider.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace {
    using namespace compute::svo;
    namespace fs = std::filesystem;
    using Page = std::array<uint8_t, VoxelDataProvider::pageBytes>;
    constexpr VoxelChunkKey fine{0, 3, 5, 6}, parent{1, 1, 2, 3};

    class VoxelProviderTest : public testing::Test {
    protected:
        fs::path directory;
        VoxelDataProvider store;
        Page a{}, b{}, readback{};

        void SetUp() override {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            directory = fs::temp_directory_path() / ("voxel-test-" + std::to_string(stamp));
            ASSERT_TRUE(fs::create_directory(directory));
            a.fill(73);
            b.fill(211);
        }

        void TearDown() override {
            ASSERT_TRUE(store.close());
            std::error_code ec;
            fs::remove_all(directory, ec);
        }
    };

    TEST_F(VoxelProviderTest, TaggedGridSurvivesCompactionAndRejectsDamage) {
        const VoxelEditGrid grid{128, 16, 128, -1000, -50, -1000, 0.125f};
        ASSERT_TRUE(store.open(directory));
        EXPECT_FALSE(store.bindGrid({}));
        ASSERT_TRUE(store.bindGrid(grid));
        ASSERT_TRUE(store.commit(fine, a.data()));
        auto bad = grid;
        bad.originX++;
        EXPECT_FALSE(store.bindGrid(bad));
        ASSERT_TRUE(store.compact());
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(directory));
        EXPECT_TRUE(store.bindGrid(grid));
        EXPECT_FALSE(store.bindGrid(bad));
        bad = grid;
        bad.y++;
        EXPECT_FALSE(store.bindGrid(bad));
        bad = grid;
        bad.pitch *= 2;
        EXPECT_FALSE(store.bindGrid(bad));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
        ASSERT_TRUE(store.close());
        std::fstream file(directory / "edits.vxd", std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(file.seekp(4).put(1));
        file.close();
        EXPECT_FALSE(store.open(directory));
    }

    TEST_F(VoxelProviderTest, UnboundLegacyAdoptsSceneGridOnceAndUpgradesOnSave) {
        const VoxelEditGrid grid{128, 16, 128, -1000, -50, -1000, 0.125f};
        auto incompatible = grid;
        incompatible.pitch *= 3;
        ASSERT_TRUE(store.open(directory));
        ASSERT_TRUE(store.commit(fine, a.data()));
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.openSnapshot(directory, directory / "working"));
        ASSERT_TRUE(store.bindGrid(grid));
        EXPECT_FALSE(store.bindGrid(incompatible));
        ASSERT_TRUE(store.saveTo(directory / "snapshot"));
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.openSnapshot(directory / "snapshot", directory / "working2"));
        EXPECT_FALSE(store.bindGrid(incompatible));
        ASSERT_TRUE(store.bindGrid(grid));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
    }

    TEST_F(VoxelProviderTest, ExactAddressEvictionReadbackAndReopen) {
        ASSERT_TRUE(store.open(directory, 2, 2));
        EXPECT_EQ(store.read(fine, readback.data()), VoxelRead::Missing);
        for (int i = 0; i < 96; ++i) {
            a.fill(uint8_t(i));
            ASSERT_TRUE(store.commitBlocking({uint32_t(i % 11), i, -i, 123}, a.data()));
            auto stats = store.stats();
            EXPECT_LE(stats.residentChunks, 2u);
            EXPECT_LE(stats.peakQueueDepth, 2u);
            EXPECT_LE(stats.allocatedBytes, 5 * a.size());
        }
        ASSERT_TRUE(store.flush());
        auto s = store.stats();
        EXPECT_EQ(s.dirtyChunks, 0u);
        EXPECT_EQ(s.queueDepth, 0u);
        EXPECT_EQ(s.writtenBytes, 96 * a.size());
        EXPECT_GE(s.evictions, 94u);
        RecordProperty("write_micros", std::to_string(s.writeMicros));
        RecordProperty("write_bytes", std::to_string(s.writtenBytes));
        RecordProperty("evictions", std::to_string(s.evictions));
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(directory, 1, 1));
        EXPECT_EQ(store.read({0, 0, 0, 123}, readback.data()), VoxelRead::Pending);
        for (int i = 0; i < 96; ++i) {
            a.fill(uint8_t(i));
            ASSERT_EQ(store.readBlocking({uint32_t(i % 11), i, -i, 123}, readback.data()),
                      VoxelRead::Ready);
            EXPECT_EQ(readback, a);
        }
        EXPECT_EQ(store.stats().readBytes, 96 * a.size());
        EXPECT_FALSE(store.contains({1, 0, 0, 123}));
    }

    TEST_F(VoxelProviderTest, RepeatedWritesRaceReadersAndDrainOnShutdown) {
        ASSERT_TRUE(store.open(directory, 2, 16));
        ASSERT_TRUE(store.commitBlocking(fine, a.data()));
        std::atomic<bool> stop{false};
        std::atomic<int> torn{0};
        std::thread reader([&]{
            Page bytes;
            while (!stop.load()) {
                auto result = store.read(fine, bytes.data());
                if (result != VoxelRead::Ready
                    || !std::all_of(bytes.begin(), bytes.end(), [&](auto v){return v == bytes[0];}))
                    ++torn;
                std::this_thread::yield();
            }
        });
        for (int i = 0; i < 64; ++i) {
            b.fill(uint8_t(i));
            EXPECT_TRUE(store.commitBlocking(fine, b.data()));
        }
        stop = true;
        reader.join();
        EXPECT_EQ(torn.load(), 0);
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(directory));
        EXPECT_EQ(store.generation(), 65u);
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, b);
    }

    TEST_F(VoxelProviderTest, BatchIsAtomicUnderConflictsAndExplicitLimits) {
        ASSERT_TRUE(store.open(directory, 2, 2, 2));
        VoxelEdit edits[] = {{fine, a.data(), 0}, {parent, b.data(), 0}, {{}, a.data(), 0}};
        EXPECT_FALSE(store.commitBatch(edits, 3));
        EXPECT_FALSE(store.contains(fine));
        uint64_t published = 0;
        ASSERT_TRUE(store.commitBatch(edits, 2, &published));
        ASSERT_TRUE(store.flush());
        EXPECT_EQ(store.revision(parent), published);
        EXPECT_EQ(store.revision(fine), published);
        EXPECT_FALSE(store.commit({}, a.data()));
        edits[0].expectedRevision = published;
        edits[0].data = b.data();
        EXPECT_FALSE(store.commitBatch(edits, 2));
        EXPECT_EQ(store.stats().conflicts, 1u);
        EXPECT_EQ(store.read(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
        EXPECT_TRUE(store.commitIfRevision(fine, b.data(), published));
        EXPECT_FALSE(store.commitIfRevision(fine, a.data(), published));
    }

    TEST_F(VoxelProviderTest, SaveAsSnapshotAndLateReadAreIndependent) {
        ASSERT_TRUE(store.open(directory, 1, 4));
        for (int i = 0; i < 8; ++i) ASSERT_TRUE(store.commitBlocking(fine, a.data()));
        const auto saved = directory / "save";
        ASSERT_TRUE(store.saveTo(saved));
        EXPECT_LT(fs::file_size(saved / "edits.vxd"), fs::file_size(directory / "edits.vxd"));
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.openSnapshot(saved, directory / "session"));
        ASSERT_EQ(store.read(fine, readback.data()), VoxelRead::Pending);
        ASSERT_TRUE(store.commit(fine, b.data()));
        ASSERT_TRUE(store.flush());
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, b);
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(saved));
        EXPECT_EQ(store.generation(), 8u);
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
    }

    TEST_F(VoxelProviderTest, TornBatchRestoresPreviousCommitAndCorruptionIsNeverMissing) {
        ASSERT_TRUE(store.open(directory));
        ASSERT_TRUE(store.commit(fine, a.data()));
        ASSERT_TRUE(store.flush());
        VoxelEdit edits[] = {{fine, b.data(), store.revision(fine)}, {parent, b.data(), 0}};
        ASSERT_TRUE(store.commitBatch(edits, 2));
        ASSERT_TRUE(store.close());
        const auto journal = directory / "edits.vxd";
        fs::resize_file(journal, fs::file_size(journal) - 1);
        ASSERT_TRUE(store.open(directory));
        EXPECT_FALSE(store.contains(parent));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
        ASSERT_TRUE(store.close());
        {
            std::fstream f(journal, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(1024);
            f.put(char(0));
        }
        ASSERT_TRUE(store.open(directory));
        EXPECT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Failed);
        EXPECT_TRUE(store.contains(fine));
        EXPECT_FALSE(store.saveTo(directory / "bad-save"));
    }

    TEST_F(VoxelProviderTest, FailedDiskWriteRetainsDirtyDataUntilRetry) {
        ASSERT_TRUE(store.open(directory, 1, 1));
        const auto journal = directory / "edits.vxd";
        const auto moved = directory / "held";
        fs::rename(journal, moved);
        EXPECT_TRUE(store.commit(fine, a.data()));
        EXPECT_FALSE(store.close());
        EXPECT_EQ(store.read(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
        EXPECT_EQ(store.stats().dirtyChunks, 1u);
        EXPECT_FALSE(store.commit(parent, b.data()));
        fs::rename(moved, journal);
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(directory));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
    }


    TEST_F(VoxelProviderTest, SaveAsRecoversIfOriginalDiskStopsAcceptingWrites) {
        ASSERT_TRUE(store.open(directory, 2, 1));
        const auto journal = directory / "edits.vxd";
        fs::rename(journal, directory / "held");
        ASSERT_TRUE(store.commit(fine, b.data()));
        EXPECT_FALSE(store.flush());
        EXPECT_FALSE(store.saveTo(directory));
        const auto recovery = directory / "spare";
        ASSERT_TRUE(store.saveTo(recovery));
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(recovery));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, b);
    }

    TEST_F(VoxelProviderTest, FilterAllOctantsThenReadEveryCascadeAfterEviction) {
        ASSERT_TRUE(store.open(directory, 1, 2));
        a.fill(0);
        for (size_t i = 0; i < a.size(); i += 2) a[i] = 128;
        b.fill(99);
        VoxelDataProvider::filterChild(fine, a.data(), b.data());
        EXPECT_EQ(b[0], 99);
        EXPECT_EQ(b[16 * 1024 + 16], 64);
        EXPECT_EQ(b[16 * 1024 + 16 + 16 * 32], 99);
        for (int i = 0; i < 8; ++i)
            VoxelDataProvider::filterChild({0, i & 1, (i >> 1) & 1, (i >> 2) & 1},
                                           a.data(), b.data());
        EXPECT_TRUE(std::all_of(b.begin(), b.end(), [](auto v){ return v == 64; }));

        std::vector<Page> levels(11, b);
        levels[0] = a;
        for (uint32_t i = 0; i < levels.size(); ++i) {
            if (i) VoxelDataProvider::filterChild({i - 1, 0, 0, 0}, levels[i-1].data(),
                                                   levels[i].data());
            ASSERT_TRUE(store.commitBlocking({i, 0, 0, 0}, levels[i].data()));
        }
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(directory, 1, 1));
        for (uint32_t i = 0; i < levels.size(); ++i) {
            ASSERT_EQ(store.readBlocking({i, 0, 0, 0}, readback.data()), VoxelRead::Ready);
            EXPECT_EQ(readback, levels[i]);
        }
    }
    TEST_F(VoxelProviderTest, CompactionRebasesOffsetsAndRejectsLateSceneSnapshots) {
        ASSERT_TRUE(store.open(directory, 2, 4));
        for (int i = 0; i < 60; ++i) {
            a.fill(uint8_t(i));
            ASSERT_TRUE(store.commitBlocking(fine, a.data()));
        }
        // The entire stroke never waited for idle or requested compaction.
        // The worker must have made room without unbounded journal growth.
        ASSERT_TRUE(store.flush());
        EXPECT_GE(store.stats().compactions, 1u);
        EXPECT_LT(store.stats().journalBytes, 40 * a.size());
        const auto old = store.generation();
        ASSERT_TRUE(store.commitBlocking(parent, b.data()));
        ASSERT_FALSE(store.saveTo(directory / "old", old));
        EXPECT_TRUE(store.hasUnsavedChanges());
        ASSERT_TRUE(store.compact());
        EXPECT_GE(store.stats().compactions, 1u);
        EXPECT_LT(store.stats().journalBytes, 3 * a.size());
        ASSERT_TRUE(store.saveTo(directory / "saved", store.generation()));
        store.markSaved(store.generation());
        EXPECT_FALSE(store.hasUnsavedChanges());
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.openSnapshot(directory / "saved", directory / "clone", 1, 1));
        EXPECT_FALSE(store.hasUnsavedChanges());
        ASSERT_EQ(store.readBlocking(parent, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, b);
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
    }

    TEST_F(VoxelProviderTest, FailedCompactionStopsAppendsButRetainsReadsAndSaveAs) {
        ASSERT_TRUE(store.open(directory, 1, 1));
        const auto blocked = directory / "edits.vxd.compact";
        ASSERT_TRUE(fs::create_directories(blocked / "block"));
        unsigned accepted = 0;
        for (; accepted < 80; ++accepted) {
            a.fill(uint8_t(accepted));
            if (!store.commitBlocking(fine, a.data())) break;
            store.flush(); // lifecycle barriers must enforce the same bound
        }
        EXPECT_GT(accepted, 0u);
        EXPECT_LT(accepted, 40u);
        ASSERT_GT(store.stats().compactionErrors, 0u);
        const auto size = fs::file_size(directory / "edits.vxd");
        EXPECT_FALSE(store.commitBlocking(parent, b.data()));
        EXPECT_EQ(fs::file_size(directory / "edits.vxd"), size);
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback.front(), accepted - 1);
        ASSERT_TRUE(store.saveTo(directory / "alternate"));
        ASSERT_TRUE(fs::remove(blocked / "block"));
        ASSERT_TRUE(fs::remove(blocked));
        ASSERT_TRUE(store.compact());
        ASSERT_TRUE(store.commitBlocking(parent, b.data()));
        ASSERT_TRUE(store.close());
        ASSERT_TRUE(store.open(directory / "alternate"));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback.front(), accepted - 1);
        EXPECT_FALSE(store.contains(parent));
    }

    TEST_F(VoxelProviderTest, ImmutableSnapshotRejectsTornTailAndCorruptPayload) {
        ASSERT_TRUE(store.open(directory));
        ASSERT_TRUE(store.commit(fine, a.data()));
        ASSERT_TRUE(store.close());
        auto file = directory / "edits.vxd";
        {
            std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(1024);
            f.put(char(0));
        }
        EXPECT_FALSE(store.openSnapshot(directory, directory / "bad"));
        fs::resize_file(file, fs::file_size(file) - 1);
        EXPECT_FALSE(store.openSnapshot(directory, directory / "torn"));
    }

    TEST_F(VoxelProviderTest, BothMediaFailuresRetainDirtyRamForExplicitRecovery) {
        const auto working = directory / "session";
        const auto journal = working / "edits.vxd";
        const auto held = directory / "temporarily-unavailable";
        const auto prior = VoxelDataProvider::pendingRecoveries();
        {
            VoxelDataProvider unavailable;
            ASSERT_TRUE(unavailable.open(working, 1, 1));
            ASSERT_TRUE(unavailable.commitBlocking(fine, a.data()));
            ASSERT_TRUE(unavailable.flush());
            fs::rename(journal, held);
            ASSERT_TRUE(unavailable.commitBlocking(parent, b.data()));
            ASSERT_FALSE(unavailable.close());
            // With a one-slot cache the first page now only lives on the
            // unavailable disk. Even a complete emergency snapshot must fail.
        }
        EXPECT_EQ(VoxelDataProvider::pendingRecoveries(), prior + 1);
        fs::rename(held, journal);
        const auto target = directory / "recovery";
        ASSERT_EQ(VoxelDataProvider::retryRecoveries(target), 1u);
        EXPECT_EQ(VoxelDataProvider::pendingRecoveries(), prior);
        ASSERT_TRUE(store.open(fs::directory_iterator(target)->path()));
        ASSERT_EQ(store.readBlocking(fine, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, a);
        ASSERT_EQ(store.readBlocking(parent, readback.data()), VoxelRead::Ready);
        EXPECT_EQ(readback, b);
    }
}
