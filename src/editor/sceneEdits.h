#pragma once
#include "compute/svo/terrainStore.h"
#include "scene/sceneComponents.h"
#include "scene/uuid.h"
#include <entt/entt.hpp>
#include <fstream>
#include <cstdlib>
#include <nlohmann/json.hpp>

namespace editor {
    using SceneEdits = std::shared_ptr<compute::svo::VoxelDataProvider>;

    inline bool bindEditGrid(const SceneEdits& edits, const core::GlobalVoxelSettings& settings) {
        const auto& origin = settings.worldMin;
        return edits && settings.gridX && edits->bindGrid({
            settings.gridX, settings.gridY, settings.gridZ, origin.x, origin.y, origin.z,
            (settings.worldMax.x - origin.x) / (32.0f * settings.gridX)
        });
    }

    inline std::filesystem::path layerRoot(const std::filesystem::path& scene) {
        return scene.parent_path() / (scene.stem().wstring() + L".layers");
    }

    // Only the scene JSON chooses the committed generation. Never infer it from
    // directory order or fall back to stale legacy data for a malformed manifest.
    inline std::filesystem::path editDirectory(const std::filesystem::path& scene,
                                                const nlohmann::json& document) {
        if (!document.is_object()) return {};
        const auto it = document.find("voxelSnapshot");
        if (it == document.end()) return layerRoot(scene);
        if (!it->is_object() || !it->contains("id") || !it->at("id").is_string()) return {};
        const auto id = it->at("id").get<std::string>();
        return core::uuidFromString(id) ? layerRoot(scene) / id : std::filesystem::path{};
    }

    inline std::filesystem::path editDirectory(const std::filesystem::path& scene) {
        std::error_code ec;
        if (!std::filesystem::exists(scene, ec) && !ec) return layerRoot(scene);
        std::ifstream input(scene, std::ios::binary);
        if (!input) return {};
        return editDirectory(scene, nlohmann::json::parse(input, nullptr, false));
    }

    // A session only owns its private working journal. Clean clones and confirmed
    // saves can be reclaimed. Failed saves and unsaved edits remain recoverable.
    inline SceneEdits openEditsIn(const std::filesystem::path& source) {
        namespace fs = std::filesystem;
        std::error_code ec;
        // Unsaved generations survive an unsuccessful save and a process
        // restart. Do not leave the only committed copy in a temp cache.
        fs::path home;
#ifdef _WIN32
        wchar_t* location = nullptr;
        size_t length = 0;
        if (_wdupenv_s(&location, &length, L"LOCALAPPDATA") || !location) return {};
        home = location;
        std::free(location);
#else
        if (const char* user = std::getenv("HOME")) home = fs::path(user) / ".local/share";
#endif
        if (!home.is_absolute()) return {};
        auto work = home / "ISOLITH" / "Recovery" / core::uuidToString(core::makeUUID());
        if (!fs::create_directories(work, ec) || ec) return {};
        SceneEdits p(new compute::svo::VoxelDataProvider, [work](auto* data) {
            const bool keep = data->hasUnsavedChanges();
            delete data;
            if (!keep) {
                std::error_code ignored;
                for (auto file : {"terrain.vta", "edits.vxd", "edits.vxd.compact", "edits.vxd.compact.saving"})
                    fs::remove(work / file, ignored);
                fs::remove(work, ignored);
            }
        });
        if (!source.empty() && fs::exists(source / "terrain.vta", ec)) {
            if (!fs::copy_file(source / "terrain.vta", work / "terrain.vta", ec)) return {};
        }
        if (ec) return {};
        if (!source.empty() && fs::exists(source / "edits.vxd", ec))
            return p->openSnapshot(source, work) ? p : nullptr;
        return !ec && p->open(work) ? p : nullptr;
    }

    inline SceneEdits openEdits(const std::filesystem::path& scene = {}) {
        if (scene.empty()) return openEditsIn({});
        auto directory = editDirectory(scene);
        return directory.empty() ? nullptr : openEditsIn(directory);
    }

    inline SceneEdits editsOf(const entt::registry& scene) {
        auto* p = scene.ctx().find<SceneEdits>();
        return p ? *p : nullptr;
    }

    // Legacy standalone export only. A committed generation is immutable.
    inline bool saveEdits(const SceneEdits& edits, const std::string& path) {
        std::error_code ec;
        auto directory = editDirectory(path);
        if (directory != layerRoot(path)) return false;
        if (edits && edits->terrain().generation()) return false; // Requires a manifest.
        if ((!edits || !edits->generation()) &&
            !std::filesystem::exists(directory / "edits.vxd", ec)) return !ec;
        return edits && edits->saveTo(directory);
    }
}
