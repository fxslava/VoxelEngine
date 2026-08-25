#include <gtest/gtest.h>

#include "core/engineConfig.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
    class TempConfigFile {
    public:
        explicit TempConfigFile(const char* stem) {
            m_path = (std::filesystem::temp_directory_path() /
                      ("dx12_engine_config_" + std::string(stem) + ".json")).string();
            std::filesystem::remove(m_path);
        }
        ~TempConfigFile() { std::filesystem::remove(m_path); }

        const std::string& path() const { return m_path; }

        void write(const char* contents) const {
            std::ofstream file(m_path);
            file << contents;
        }

    private:
        std::string m_path;
    };

}

TEST(EngineConfig, MissingFileLeavesTheDefaultsAlone) {
    TempConfigFile file("missing");

    core::EngineConfig config;
    const core::VoxelMemoryBudget defaults = config.voxelMemory;

    EXPECT_FALSE(config.load(file.path()));
    EXPECT_EQ(config.voxelMemory, defaults);

    core::EngineConfig clamped = config;
    clamped.clamp();
    EXPECT_EQ(clamped.voxelMemory, defaults);
}

TEST(EngineConfig, MalformedFileIsTreatedAsAMissingOne) {
    TempConfigFile file("malformed");
    file.write("{ \"voxelMemory\": { \"meshPoolMB\": ");

    core::EngineConfig config;
    const core::VoxelMemoryBudget defaults = config.voxelMemory;

    EXPECT_FALSE(config.load(file.path()));
    EXPECT_EQ(config.voxelMemory, defaults);
}

TEST(EngineConfig, RoundTripsTheBudget) {
    TempConfigFile file("roundtrip");

    core::EngineConfig written;
    written.voxelMemory.meshPoolMB   = 768;
    written.voxelMemory.cubesPoolMB  = 96;
    written.voxelMemory.smoothPoolMB = 384;
    ASSERT_TRUE(written.save(file.path()));

    core::EngineConfig read;
    ASSERT_TRUE(read.load(file.path()));
    EXPECT_EQ(read.voxelMemory.meshPoolMB,   768u);
    EXPECT_EQ(read.voxelMemory.cubesPoolMB,  96u);
    EXPECT_EQ(read.voxelMemory.smoothPoolMB, 384u);
}

TEST(EngineConfig, AbsentKeysKeepTheirCurrentValue) {
    TempConfigFile file("partial");
    file.write("{ \"voxelMemory\": { \"cubesPoolMB\": 128 } }");

    core::EngineConfig config;
    config.voxelMemory.meshPoolMB = 333;

    ASSERT_TRUE(config.load(file.path()));
    EXPECT_EQ(config.voxelMemory.cubesPoolMB, 128u);
    EXPECT_EQ(config.voxelMemory.meshPoolMB,  333u) << "a key the file does not mention was overwritten";
}

TEST(EngineConfig, ClampsAHandEditedZeroOnLoad) {
    TempConfigFile file("zero");
    file.write("{ \"voxelMemory\": { \"meshPoolMB\": 0, \"cubesPoolMB\": 999999 } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));

    EXPECT_EQ(config.voxelMemory.meshPoolMB,  core::kVoxelPoolMinMB);
    EXPECT_EQ(config.voxelMemory.cubesPoolMB, core::kVoxelPoolMaxMB);
}

TEST(EngineConfig, ClampsAZeroBakeQueueDepth) {
    TempConfigFile file("bakes");
    file.write("{ \"voxelMemory\": { \"maxInFlightBakes\": 0 } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));
    EXPECT_EQ(config.voxelMemory.maxInFlightBakes, core::kBakeInFlightMin);

    core::EngineConfig high;
    high.voxelMemory.maxInFlightBakes = core::kBakeInFlightMax * 10;
    high.clamp();
    EXPECT_EQ(high.voxelMemory.maxInFlightBakes, core::kBakeInFlightMax);
}

TEST(EngineConfig, RoundTripsTheBakeQueueDepth) {
    TempConfigFile file("bakesroundtrip");

    core::EngineConfig written;
    written.voxelMemory.maxInFlightBakes = 32;
    ASSERT_TRUE(written.save(file.path()));

    core::EngineConfig read;
    ASSERT_TRUE(read.load(file.path()));
    EXPECT_EQ(read.voxelMemory.maxInFlightBakes, 32u);
}

TEST(EngineConfig, ClampsOnSaveToo) {
    TempConfigFile file("clampsave");

    core::EngineConfig written;
    written.voxelMemory.meshPoolMB  = 0;
    written.voxelMemory.cubesPoolMB = core::kVoxelPoolMaxMB * 4;
    ASSERT_TRUE(written.save(file.path()));

    std::ifstream in(file.path());
    ASSERT_TRUE(in.is_open());
    nlohmann::json root;
    in >> root;

    EXPECT_EQ(root["voxelMemory"]["meshPoolMB"].get<uint32_t>(),  core::kVoxelPoolMinMB);
    EXPECT_EQ(root["voxelMemory"]["cubesPoolMB"].get<uint32_t>(), core::kVoxelPoolMaxMB);

    EXPECT_EQ(written.voxelMemory.meshPoolMB, 0u);
}

TEST(EngineConfig, ALargeCacheRaisesAStarvedSmoothPool) {
    TempConfigFile file("smoothfloor");

    file.write("{ \"voxelMemory\": { \"meshPoolMB\": 1024, \"smoothPoolMB\": 32 } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));

    EXPECT_EQ(config.voxelMemory.meshPoolMB, 1024u) << "the cache budget is the user's and is not touched";
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, core::smoothPoolFloorFor(1024u));
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, 256u)
        << "the floor for a 1024 MiB cache is the figure the 256 MiB default was measured at";
}

TEST(EngineConfig, TheShippedPairingIsLeftExactlyAsAuthored) {
    const core::VoxelMemoryBudget shipped{};

    core::EngineConfig config;
    config.voxelMemory = shipped;
    config.clamp();

    EXPECT_EQ(config.voxelMemory.smoothPoolMB, shipped.smoothPoolMB);
    EXPECT_LT(core::smoothPoolFloorFor(shipped.meshPoolMB), shipped.smoothPoolMB)
        << "the floor must sit below the shipped pairing, or the default is being set by the clamp";
}

TEST(EngineConfig, ASmallCardIsNotDraggedUpward) {
    core::EngineConfig config;
    config.voxelMemory.meshPoolMB   = 64;
    config.voxelMemory.smoothPoolMB = 16;
    config.clamp();

    EXPECT_EQ(config.voxelMemory.smoothPoolMB, 16u);

    config.voxelMemory.smoothPoolMB = 12;
    config.clamp();
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, 16u);
}

TEST(EngineConfig, TheFloorNeverPushesPastTheCeiling) {
    core::EngineConfig config;
    config.voxelMemory.meshPoolMB   = core::kVoxelPoolMaxMB;
    config.voxelMemory.smoothPoolMB = core::kVoxelPoolMinMB;
    config.clamp();

    EXPECT_LE(config.voxelMemory.smoothPoolMB, core::kVoxelPoolMaxMB);
    EXPECT_GE(config.voxelMemory.smoothPoolMB, core::kVoxelPoolMinMB);
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, core::kVoxelPoolMaxMB / core::kSmoothPoolCacheDivisor);
}

TEST(EngineConfig, TheFloorSurvivesTheRoundTripToDisk) {
    TempConfigFile file("smoothfloorsave");

    core::EngineConfig written;
    written.voxelMemory.meshPoolMB   = 1024;
    written.voxelMemory.smoothPoolMB = 32;
    ASSERT_TRUE(written.save(file.path()));

    std::ifstream in(file.path());
    ASSERT_TRUE(in.is_open());
    nlohmann::json root;
    in >> root;
    EXPECT_EQ(root["voxelMemory"]["smoothPoolMB"].get<uint32_t>(), 256u);
}

TEST(EngineConfig, CompressionIsOnUntilSomebodyTurnsItOff) {
    core::EngineConfig config;
    EXPECT_TRUE(config.voxelStorage.enableCompression)
        << "a fresh config defaults to raw storage. Every bake would be roughly ten times its "
           "encoded size and nothing would say why";
}

TEST(EngineConfig, TheCompressionFlagSurvivesASaveAndALoad) {
    TempConfigFile file("storage");

    core::EngineConfig written;
    written.voxelStorage.enableCompression = false;
    ASSERT_TRUE(written.save(file.path()));

    core::EngineConfig read;
    ASSERT_TRUE(read.load(file.path()));

    EXPECT_FALSE(read.voxelStorage.enableCompression)
        << "the storage mode did not round trip, so turning compression off in the editor would "
           "silently come back on at the next launch";
}

TEST(EngineConfig, AConfigWithoutAStorageSectionKeepsTheDefault) {
    TempConfigFile file("storage_absent");
    file.write("{ \"voxelMemory\": { \"meshPoolMB\": 512 } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));

    EXPECT_EQ(config.voxelMemory.meshPoolMB, 512u);
    EXPECT_TRUE(config.voxelStorage.enableCompression)
        << "an engineConfig.json written before this key existed flipped the storage mode when "
           "it was read back";
}

TEST(EngineConfig, RecordFromStartupIsDisarmedUntilSomebodyArmsIt) {
    core::EngineConfig config;
    EXPECT_FALSE(config.editorTrace.recordOnStartup)
        << "a fresh config records a geometry trace on every launch -- tens of megabytes per "
           "run, written by nobody asking for it";
    EXPECT_FALSE(config.editorTrace.directory.empty())
        << "auto-named traces have nowhere to go";
}

// The only reason this flag is persisted at all: it arms the frames BEFORE a button could
// be pressed, so a value that does not survive the restart does nothing whatsoever.
TEST(EngineConfig, RecordFromStartupSurvivesASaveAndALoad) {
    TempConfigFile file("editor_trace");

    core::EngineConfig written;
    written.editorTrace.recordOnStartup = true;
    written.editorTrace.directory       = "logs/some_other_place";
    ASSERT_TRUE(written.save(file.path()));

    core::EngineConfig read;
    ASSERT_TRUE(read.load(file.path()));

    EXPECT_TRUE(read.editorTrace.recordOnStartup);
    EXPECT_EQ(read.editorTrace.directory, "logs/some_other_place");
}

TEST(EngineConfig, AConfigWithoutATraceSectionKeepsTheDefaults) {
    TempConfigFile file("editor_trace_absent");
    file.write("{ \"voxelMemory\": { \"meshPoolMB\": 512 } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));

    EXPECT_EQ(config.voxelMemory.meshPoolMB, 512u);
    EXPECT_FALSE(config.editorTrace.recordOnStartup);
    EXPECT_FALSE(config.editorTrace.directory.empty())
        << "an engineConfig.json written before this key existed left auto-named traces with "
           "no directory to be written to";
}

TEST(EngineConfig, AnEmptyTraceDirectoryIsIgnoredRatherThanAdopted) {
    TempConfigFile file("editor_trace_empty_dir");
    file.write("{ \"editorTrace\": { \"recordOnStartup\": true, \"directory\": \"\" } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));

    EXPECT_TRUE(config.editorTrace.recordOnStartup);
    EXPECT_FALSE(config.editorTrace.directory.empty())
        << "a hand-emptied directory would make every auto-named trace a bare filename in "
           "whatever the working directory happened to be";
}
