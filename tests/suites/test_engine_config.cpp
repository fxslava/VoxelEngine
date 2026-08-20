/**
 * @file test_engine_config.cpp
 * @brief The settings file behind the geometry cache's pool sizes.
 *
 * Device-free. What is worth asserting here is NOT that JSON round-trips --
 * nlohmann's problem, not ours -- but the three behaviours the rest of the
 * engine leans on and which a plausible "simplification" would break:
 *
 *   1. A MISSING FILE IS NOT AN ERROR and leaves the defaults intact. This is
 *      every first run. A load() that zeroed the struct on a missing file would
 *      hand a 0 MB pool to the allocator, and the symptom is not a message --
 *      it is a world that never grows any geometry.
 *   2. A BROKEN FILE IS THE SAME CASE. The file is small and hand-editable, so
 *      it will be hand-edited, and refusing to start over a stray comma is a
 *      worse outcome than starting at the defaults.
 *   3. CLAMPING HAPPENS ON THE WAY IN AND ON THE WAY OUT. A hand-written 0 must
 *      never reach the pool sizing, and a value clamped on load must not
 *      un-clamp when it is written back.
 */

#include <gtest/gtest.h>

#include "core/engineConfig.h"

// Directly, for the one test that asserts on what is ON DISK rather than on
// what load() makes of it.
#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

    // A path of its own per test, removed on destruction, so a failing test
    // cannot leave a file that makes the next run pass for the wrong reason.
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

} // namespace

TEST(EngineConfig, MissingFileLeavesTheDefaultsAlone) {
    TempConfigFile file("missing");

    core::EngineConfig config;
    const core::VoxelMemoryBudget defaults = config.voxelMemory;

    EXPECT_FALSE(config.load(file.path()));
    EXPECT_EQ(config.voxelMemory, defaults);

    // And the defaults are themselves legal, which is the property the whole
    // "missing is not an error" path rests on.
    core::EngineConfig clamped = config;
    clamped.clamp();
    EXPECT_EQ(clamped.voxelMemory, defaults);
}

TEST(EngineConfig, MalformedFileIsTreatedAsAMissingOne) {
    TempConfigFile file("malformed");
    file.write("{ \"voxelMemory\": { \"meshPoolMB\": ");   // truncated on purpose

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

    // The zero is what matters: it would otherwise reach the pool sizing as a
    // legitimate request for no memory, and a cache that can never allocate
    // looks exactly like a cache that is merely slow.
    EXPECT_EQ(config.voxelMemory.meshPoolMB,  core::kVoxelPoolMinMB);
    EXPECT_EQ(config.voxelMemory.cubesPoolMB, core::kVoxelPoolMaxMB);
}

// The queue depth's floor is the one clamp whose absence is INVISIBLE rather
// than merely wrong. Zero jobs is a bake pipeline that initialises, reports no
// error, ticks every frame and dispatches nothing -- indistinguishable from a
// world with no density in it, and reachable by one character in a file the
// user is invited to hand-edit.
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
    written.voxelMemory.meshPoolMB  = 0;                                     // below the floor
    written.voxelMemory.cubesPoolMB = core::kVoxelPoolMaxMB * 4;     // above the ceiling
    ASSERT_TRUE(written.save(file.path()));

    // Read back with a plain parse rather than load(), so this asserts what is
    // ON DISK. Clamping only on load would leave a file that says 0 and an
    // engine that runs at 8 -- and the file is what the user reads when they
    // want to know what the engine is doing.
    std::ifstream in(file.path());
    ASSERT_TRUE(in.is_open());
    nlohmann::json root;
    in >> root;

    EXPECT_EQ(root["voxelMemory"]["meshPoolMB"].get<uint32_t>(),  core::kVoxelPoolMinMB);
    EXPECT_EQ(root["voxelMemory"]["cubesPoolMB"].get<uint32_t>(), core::kVoxelPoolMaxMB);

    // save() is const: the caller's object keeps the value it set.
    EXPECT_EQ(written.voxelMemory.meshPoolMB, 0u);
}

// ===========================================================================
// THE ONE CLAMP THAT READS A SECOND FIELD
//
// Everything above is a per-field range check. This is not: it is the coupling
// between the CACHE budget and the PER-FRAME budget, and it exists because the
// two being independent produced a configuration that starved the renderer
// while every counter reported success.
//
// The shipped symptom, from the log that started this:
//
//     cache 1024 MB mesh ... smooth pool 32 MB
//     Smooth geometry over budget: 2344182 requested, 522377 granted
//     Per-LOD grant: 0 / 277877 / 244500
//
// ⚠️ LOD0 WAS GRANTED ZERO VERTICES. The governor is behaving exactly as
// specified -- coarsen farthest-first until the frame fits -- but a frame that
// must shed 78% of its vertices coarsens EVERY chunk off LOD0, the ones under
// the camera included. The engine bakes LOD0, fills a gigabyte of cache with
// it, and then draws none of it: holes and scrambled LODs on screen, and a
// perfectly healthy-looking cache in the metrics.
//
// So these tests pin a floor, and just as importantly they pin where the floor
// does NOT apply -- a floor that dragged small configurations upward would be
// its own bug, on a machine that has less to give rather than more.
// ===========================================================================

TEST(EngineConfig, ALargeCacheRaisesAStarvedSmoothPool) {
    TempConfigFile file("smoothfloor");

    // The exact pairing from the log.
    file.write("{ \"voxelMemory\": { \"meshPoolMB\": 1024, \"smoothPoolMB\": 32 } }");

    core::EngineConfig config;
    ASSERT_TRUE(config.load(file.path()));

    EXPECT_EQ(config.voxelMemory.meshPoolMB, 1024u) << "the cache budget is the user's and is not touched";
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, core::smoothPoolFloorFor(1024u));
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, 256u)
        << "the floor for a 1024 MiB cache is the figure the 256 MiB default was measured at";
}

TEST(EngineConfig, TheShippedPairingIsLeftExactlyAsAuthored) {
    // ⚠️ THE POINT OF THE DIVISOR. If the floor moved a default installation, it
    // would be a policy change wearing a bug fix's clothes -- and the number it
    // moved would be one that was measured rather than guessed.
    const core::VoxelMemoryBudget shipped{};

    core::EngineConfig config;
    config.voxelMemory = shipped;
    config.clamp();

    EXPECT_EQ(config.voxelMemory.smoothPoolMB, shipped.smoothPoolMB);
    EXPECT_LT(core::smoothPoolFloorFor(shipped.meshPoolMB), shipped.smoothPoolMB)
        << "the floor must sit below the shipped pairing, or the default is being set by the clamp";
}

TEST(EngineConfig, ASmallCardIsNotDraggedUpward) {
    // Somebody who set a 64 MiB cache and a 16 MiB frame pool meant it. The floor
    // is proportional precisely so that it says nothing here: 64/4 == 16.
    core::EngineConfig config;
    config.voxelMemory.meshPoolMB   = 64;
    config.voxelMemory.smoothPoolMB = 16;
    config.clamp();

    EXPECT_EQ(config.voxelMemory.smoothPoolMB, 16u);

    // ...and one notch below the floor is raised to it and no further. A floor
    // that overshot would be indistinguishable from ignoring the setting.
    config.voxelMemory.smoothPoolMB = 12;
    config.clamp();
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, 16u);
}

TEST(EngineConfig, TheFloorNeverPushesPastTheCeiling) {
    // A hand-edited maximum cache must not produce a smooth pool ABOVE the range
    // clamp -- which is why the floor is applied after it and clamped itself.
    core::EngineConfig config;
    config.voxelMemory.meshPoolMB   = core::kVoxelPoolMaxMB;
    config.voxelMemory.smoothPoolMB = core::kVoxelPoolMinMB;
    config.clamp();

    EXPECT_LE(config.voxelMemory.smoothPoolMB, core::kVoxelPoolMaxMB);
    EXPECT_GE(config.voxelMemory.smoothPoolMB, core::kVoxelPoolMinMB);
    EXPECT_EQ(config.voxelMemory.smoothPoolMB, core::kVoxelPoolMaxMB / core::kSmoothPoolCacheDivisor);
}

TEST(EngineConfig, TheFloorSurvivesTheRoundTripToDisk) {
    // Clamping only on load would leave a file that says 32 and an engine running
    // at 256, and the file is what somebody reads when they want to know what the
    // engine is doing. Same argument as ClampsOnSaveToo, for the coupled clamp.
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
