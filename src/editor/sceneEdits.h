#pragma once
#include "compute/svo/voxelDataProvider.h"
#include "scene/uuid.h"
#include <entt/entt.hpp>

namespace editor {
    using SceneEdits = std::shared_ptr<compute::svo::VoxelDataProvider>;

    inline std::filesystem::path editDirectory(const std::filesystem::path& scene) {
        return scene.parent_path() / (scene.stem().wstring() + L".layers");
    }

    // A session journal is never written through to an opened scene. Keep a
    // nonempty journal for recovery after a failed save or an unexpected exit.
    inline SceneEdits openEdits(const std::filesystem::path& scene = {}) {
        namespace fs = std::filesystem;
        std::error_code ec;
        auto work = fs::temp_directory_path(ec) / "VoxelEngine" / core::uuidToString(core::makeUUID());
        if (ec || !fs::create_directories(work, ec)) return {};
        SceneEdits p(new compute::svo::VoxelDataProvider, [work](auto* data) {
            const bool empty = !data->generation();
            delete data;
            if (empty) {
                std::error_code ignored;
                fs::remove(work / "edits.vxd", ignored);
                fs::remove(work, ignored);
            }
        });
        if (!scene.empty() && fs::exists(editDirectory(scene) / "edits.vxd", ec))
            return p->openSnapshot(editDirectory(scene), work) ? p : nullptr;
        return !ec && p->open(work) ? p : nullptr;
    }

    inline SceneEdits editsOf(const entt::registry& scene) {
        auto* p = scene.ctx().find<SceneEdits>();
        return p ? *p : nullptr;
    }

    inline bool saveEdits(const SceneEdits& edits, const std::string& path) {
        std::error_code ec;
        // A procedural-only scene may have no provider. It can only save
        // without one if there is no previous sidecar to supersede.
        if ((!edits || !edits->generation()) &&
            !std::filesystem::exists(editDirectory(path) / "edits.vxd", ec)) return !ec;
        return edits && edits->saveTo(editDirectory(path));
    }
}
