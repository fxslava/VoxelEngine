#include "dxcompute/density.h"
#include "compute/svo/terrainAuthoring.h"
#include "editor/editorScene.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <thread>
#include <future>
#include <fstream>
#include <windows.h>

namespace {
    class ProceduralEditor : public testing::Test {
    protected:
        editor::EditorScene scene;
        const std::string path = (std::filesystem::temp_directory_path()
            / (core::uuidToString(core::makeUUID()) + ".scene")).string();

        void TearDown() override {

            scene.finishFileTask();
            std::error_code ec;
            std::filesystem::remove(path, ec);
            std::filesystem::remove_all(editor::layerRoot(path), ec);
        }

        bool drainFileTask() {
            using namespace std::chrono_literals;
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (scene.fileBusy() && std::chrono::steady_clock::now() < deadline) {
                if (scene.pollFileTask()) return true;
                std::this_thread::sleep_for(1ms);
            }
            EXPECT_FALSE(scene.fileBusy());
            return false;
        }
    };

    TEST_F(ProceduralEditor, VirtualHeightOnlyRoundTripAndCorruption) {
        using namespace compute::svo;
        namespace fs = std::filesystem;
        scene.clear();
        core::GlobalVoxelSettings settings{};
        settings.worldMin = {-128,-64,-128};
        settings.worldMax = {128,64,128};
        settings.gridX = settings.gridZ = 8;
        settings.gridY = 4;
        core::SceneSerializer::setVoxelSettings(scene.registry(), settings);
        auto session = editor::editsOf(scene.registry());
        ASSERT_TRUE(editor::bindEditGrid(session,settings));
        TerrainImport options;
        options.x = options.z = -16;
        options.extentX = options.extentZ = 31;
        options.bottom = -32;
        TerrainProgress report;
        ASSERT_TRUE(importTerrain(session->terrain(), options, report, [](float x,float z,float& h) {
            h = 12.f + .05f*x - .1f*z;
            return true;
        })) << report.message;
        EXPECT_EQ(session->stats().residentChunks,0);
        ASSERT_TRUE(scene.saveToFile(path)) << scene.diagnostic();
        ASSERT_TRUE(scene.loadFromFile(path)) << scene.diagnostic();
        auto clone = editor::editsOf(scene.registry());
        ASSERT_NE(clone,session);
        EXPECT_EQ(clone->terrain().stats().ramBytes,0);
        EXPECT_EQ(clone->terrain().generation(),1);
        TerrainPage page;
        ASSERT_EQ(clone->terrain().lookup(1,TerrainKind::Height,{0,4,0,4},page),VoxelRead::Ready);
        float height;
        std::memcpy(&height,page.bytes.data(),4);
        EXPECT_FLOAT_EQ(height,12);
        ASSERT_TRUE(clone->terrain().undo());
        EXPECT_FALSE(clone->terrain().occupied({0,4,2,4}));
        ASSERT_TRUE(clone->terrain().redo());
        EXPECT_TRUE(clone->terrain().occupied({0,4,2,4}));
        fs::resize_file(editor::editDirectory(path)/"terrain.vta",123);
        ASSERT_FALSE(scene.loadFromFile(path));
        EXPECT_EQ(editor::editsOf(scene.registry()),clone);
    }

    TEST_F(ProceduralEditor, FocusResolvesParentTransformAndCutterBounds) {
        const auto op = scene.instantiateCsgOperator(core::VoxelBlendMode::Subtract, "Cut", {10, 0, 0});
        const auto block = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Solid", {});
        const auto cut = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Void", {2, 0, 0});
        auto& combine = scene.registry().get<core::VoxelOperatorComponent>(op);
        combine.operandA = scene.uuidOf(block);
        combine.operandB = scene.uuidOf(cut);
        scene.registry().get<core::transform>(op).scale = {2, 2, 2};
        DirectX::XMFLOAT3 center;
        float radius = 0;
        ASSERT_TRUE(scene.boundingSphere(cut, center, radius));
        EXPECT_FLOAT_EQ(center.x, 14.0f);
        EXPECT_GE(radius, 20.0f);
    }

    TEST_F(ProceduralEditor, FileWorkerPublishesOnlyIfStillCurrent) {
        const auto sphere = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Ball", {});
        const auto id = scene.uuidOf(sphere);
        scene.wrapInProceduralLayer(sphere);
        scene.beginSave(path);
        scene.registry().get<core::VoxelSphereComponent>(sphere).radius = 7.0f;
        scene.markDirty();
        EXPECT_FALSE(drainFileTask());
        EXPECT_EQ(scene.currentPath(), path);
        EXPECT_TRUE(scene.isDirty());

        scene.beginOpen(path);
        scene.destroyEntityTree(sphere);
        EXPECT_FALSE(drainFileTask());
        EXPECT_EQ(scene.findByUUID(id), static_cast<entt::entity>(entt::null));
        scene.beginOpen(path);
        ASSERT_TRUE(drainFileTask()) << scene.diagnostic();
        const auto loaded = scene.findByUUID(id);
        ASSERT_NE(loaded, static_cast<entt::entity>(entt::null));
        EXPECT_FLOAT_EQ(scene.registry().get<core::VoxelSphereComponent>(loaded).radius, 10.0f);
        EXPECT_FALSE(scene.isDirty());
        EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(path).replace_extension(".layers")));
    }

    TEST_F(ProceduralEditor, MissingProviderCannotOverwriteASceneWithEdits) {
        auto existing = editor::openEdits();
        ASSERT_TRUE(existing);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        bytes.fill(113);
        ASSERT_TRUE(existing->commit({0,0,0,0}, bytes.data()));
        ASSERT_TRUE(editor::saveEdits(existing, path));
        ASSERT_FALSE(editor::saveEdits({}, path));
        auto loaded = editor::openEdits(path);
        ASSERT_TRUE(loaded);
        bytes.fill(0);
        ASSERT_EQ(loaded->readBlocking({0,0,0,0}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 113);
    }

    TEST_F(ProceduralEditor, SaveReloadSeparatesLiveOverridesFromSceneSnapshot) {
        scene.initialize(nullptr, nullptr);
        auto edits = editor::editsOf(scene.registry());
        ASSERT_TRUE(edits);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        bytes.fill(81);
        ASSERT_TRUE(edits->commit({0,1,1,1}, bytes.data()));
        scene.beginSave(path);
        ASSERT_FALSE(drainFileTask());
        ASSERT_TRUE(scene.diagnostic().empty());
        bytes.fill(27);
        ASSERT_TRUE(edits->commit({0,1,1,1}, bytes.data()));
        scene.beginOpen(path);
        ASSERT_TRUE(drainFileTask()) << scene.diagnostic();
        auto loaded = editor::editsOf(scene.registry());
        ASSERT_TRUE(loaded && loaded != edits);
        ASSERT_EQ(loaded->readBlocking({0,1,1,1}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 81);
        ASSERT_EQ(edits->readBlocking({0,1,1,1}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 27);
    }

    TEST_F(ProceduralEditor, UnsupportedLayerPreservesSelectionAndAuthoredScene) {
        const auto box = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Keep", {});
        scene.select(box);
        ASSERT_TRUE(core::SceneSerializer::writeJsonFile(path,
            R"({"version":1,"entities":[{"name":"Frozen","voxelNode":{},"voxelLayer":{"source":1}}]})"));
        EXPECT_FALSE(scene.loadFromFile(path));
        EXPECT_FALSE(scene.diagnostic().empty());
        EXPECT_EQ(scene.selection(), box);
        EXPECT_EQ(scene.displayName(box), "Keep");
        EXPECT_TRUE(scene.currentPath().empty());
        EXPECT_TRUE(scene.isDirty());
    }

    TEST_F(ProceduralEditor, FailedLayerWriteAndBlockedJsonRenamePreservePriorGeneration) {
        scene.initialize(nullptr, nullptr);
        auto edits = editor::editsOf(scene.registry());
        ASSERT_TRUE(edits);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        bytes.fill(33);
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        ASSERT_TRUE(scene.saveToFile(path)) << scene.diagnostic();
        const auto first = editor::editDirectory(path);
        ASSERT_TRUE(std::filesystem::exists(first / "edits.vxd"));
        bytes.fill(74);
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        scene.markDirty();
        scene.setLayerSaveHook([](const entt::registry&) {
            return [](const auto& directory) {
                std::ofstream(directory / "partial.voxel") << "incomplete";
                return false;
            };
        });
        EXPECT_FALSE(scene.saveToFile(path));
        EXPECT_TRUE(scene.isDirty());
        EXPECT_TRUE(edits->hasUnsavedChanges());
        EXPECT_EQ(editor::editDirectory(path), first);
        scene.setLayerSaveHook({});
        HANDLE held = CreateFileW(std::filesystem::path(path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        ASSERT_NE(held, INVALID_HANDLE_VALUE);
        EXPECT_FALSE(scene.saveToFile(path));
        CloseHandle(held);
        EXPECT_EQ(editor::editDirectory(path), first);
        size_t snapshots = 0;
        for ([[maybe_unused]] const auto& file : std::filesystem::directory_iterator(first.parent_path()))
            ++snapshots;
        EXPECT_EQ(snapshots, 1u);
        auto original = editor::openEdits(path);
        ASSERT_TRUE(original);
        ASSERT_EQ(original->readBlocking({}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 33);
        ASSERT_TRUE(scene.saveToFile(path)) << scene.diagnostic();
        EXPECT_NE(editor::editDirectory(path), first);
        EXPECT_FALSE(edits->hasUnsavedChanges());
    }

    TEST_F(ProceduralEditor, CancelledSaveAfterStagingDoesNotPublish) {
        scene.initialize(nullptr, nullptr);
        auto edits = editor::editsOf(scene.registry());
        ASSERT_TRUE(edits);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        ASSERT_TRUE(scene.saveToFile(path));
        const auto first = editor::editDirectory(path);
        std::promise<void> started, resume;
        auto future = resume.get_future().share();
        scene.setLayerSaveHook([&](const entt::registry&) {
            return [&, future](const auto&) {
                started.set_value();
                future.wait();
                return true;
            };
        });
        scene.markDirty();
        scene.beginSave(path);
        EXPECT_EQ(started.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        scene.cancelFileTask();
        resume.set_value();
        EXPECT_FALSE(drainFileTask());
        EXPECT_TRUE(scene.isDirty());
        EXPECT_EQ(editor::editDirectory(path), first);
        EXPECT_FALSE(scene.diagnostic().empty());
    }

    TEST_F(ProceduralEditor, MissingJournalOrStaleOpenRetainsCurrentRegistryAndSelection) {
        scene.initialize(nullptr, nullptr);
        auto edits = editor::editsOf(scene.registry());
        ASSERT_TRUE(edits);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        ASSERT_TRUE(scene.saveToFile(path));
        const auto keep = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Keep", {});
        scene.select(keep);
        scene.beginOpen(path);
        ASSERT_TRUE(edits->commit({}, bytes.data())); // content changed without an entity mutation
        EXPECT_FALSE(drainFileTask());
        EXPECT_EQ(scene.selection(), keep);
        EXPECT_EQ(editor::editsOf(scene.registry()), edits);
        ASSERT_TRUE(std::filesystem::remove(editor::editDirectory(path) / "edits.vxd"));
        EXPECT_FALSE(scene.loadFromFile(path));
        EXPECT_EQ(scene.selection(), keep);
        EXPECT_EQ(scene.displayName(keep), "Keep");
        EXPECT_TRUE(scene.isDirty());
        EXPECT_FALSE(scene.diagnostic().empty());
    }

    TEST_F(ProceduralEditor, UnpublishedDirectoryAndLegacyDataCannotOverrideManifest) {
        scene.initialize(nullptr, nullptr);
        auto edits = editor::editsOf(scene.registry());
        ASSERT_TRUE(edits);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        bytes.fill(17);
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        ASSERT_TRUE(scene.saveToFile(path));
        const auto first = editor::editDirectory(path);
        bytes.fill(225);
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        ASSERT_TRUE(edits->saveTo(first.parent_path() / "deadbeef12345678"));
        ASSERT_TRUE(edits->saveTo(first.parent_path()));
        ASSERT_TRUE(scene.loadFromFile(path)) << scene.diagnostic();
        const auto loaded = editor::editsOf(scene.registry());
        ASSERT_TRUE(loaded);
        ASSERT_EQ(loaded->readBlocking({}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 17);
    }

    TEST_F(ProceduralEditor, IncompatibleSceneGridCannotReinterpretEditedDensity) {
        scene.initialize(nullptr, nullptr);
        auto edits = editor::editsOf(scene.registry());
        ASSERT_TRUE(edits);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        bytes.fill(113);
        ASSERT_TRUE(edits->commit({}, bytes.data()));
        ASSERT_TRUE(scene.saveToFile(path)) << scene.diagnostic();
        const auto first = editor::editDirectory(path);
        const auto original = core::SceneSerializer::voxelSettingsOf(scene.registry());
        for (int i = 0; i != 3; ++i) {
            auto bad = original;
            if (i == 0) ++bad.gridY;
            if (i == 1) bad.worldMin.z += 10;
            if (i == 2) bad.worldMax.x += 10;
            core::SceneSerializer::setVoxelSettings(scene.registry(), bad);
            EXPECT_FALSE(scene.saveToFile(path));
            EXPECT_EQ(editor::editDirectory(path), first);
            EXPECT_FALSE(scene.diagnostic().empty());
        }
        core::SceneSerializer::setVoxelSettings(scene.registry(), original);
        auto document = nlohmann::json::parse(std::ifstream(path));
        document["voxelWorld"]["worldMax"][0] = original.worldMax.x + 10;
        ASSERT_TRUE(core::SceneSerializer::writeJsonFile(path, document.dump()));
        EXPECT_FALSE(scene.loadFromFile(path));
        EXPECT_EQ(editor::editsOf(scene.registry()), edits);
        ASSERT_EQ(edits->readBlocking({}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 113);
    }

    TEST_F(ProceduralEditor, LegacyEditsAdoptSceneCoordinatesOnFirstSave) {
        auto settings = core::GlobalVoxelSettings{};
        settings.worldMin.x -= 125;
        core::SceneSerializer::setVoxelSettings(scene.registry(), settings);
        ASSERT_TRUE(core::SceneSerializer::saveToFile(scene.registry(), path));
        auto legacy = editor::openEdits();
        ASSERT_TRUE(legacy);
        std::array<uint8_t, compute::svo::VoxelDataProvider::pageBytes> bytes{};
        bytes.fill(194);
        ASSERT_TRUE(legacy->commit({}, bytes.data()));
        ASSERT_TRUE(editor::saveEdits(legacy, path));
        legacy->markSaved(legacy->generation());
        ASSERT_TRUE(scene.loadFromFile(path)) << scene.diagnostic();
        ASSERT_TRUE(scene.saveToFile(path)) << scene.diagnostic();
        EXPECT_NE(editor::editDirectory(path), editor::layerRoot(path));
        auto upgraded = editor::openEdits(path);
        ASSERT_TRUE(upgraded);
        EXPECT_FALSE(editor::bindEditGrid(upgraded, core::GlobalVoxelSettings{}));
        ASSERT_TRUE(editor::bindEditGrid(upgraded, settings));
        ASSERT_EQ(upgraded->readBlocking({}, bytes.data()), compute::svo::VoxelRead::Ready);
        EXPECT_EQ(bytes.front(), 194);
    }

    TEST_F(ProceduralEditor, CreationAndDuplicationRespectShaderCapacity) {
        entt::entity last = entt::null;
        for (unsigned i = 0; i < dxcompute::Density::MaxPrimitives; ++i) {
            last = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Cylinder, "Column", {});
            ASSERT_NE(last, static_cast<entt::entity>(entt::null));
        }
        EXPECT_EQ(scene.duplicate(last), static_cast<entt::entity>(entt::null));
        EXPECT_EQ(scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Excess", {}), static_cast<entt::entity>(entt::null));
        scene.destroyEntity(last);
        EXPECT_NE(scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Replacement", {}), static_cast<entt::entity>(entt::null));
    }
}
