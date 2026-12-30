#pragma once
#include "editor/terrainPanel.h"
#include <future>
#include <optional>
#include <filesystem>
namespace editor {
    class EditorUndo;
    class SceneHierarchy;
    class TerrainScript {
        struct Commands;
        std::shared_ptr<Commands> commands;
        std::future<bool> job;
        std::shared_ptr<compute::svo::TerrainProgress> progress;
        uint64_t before=0, baking=0, requestedAt=0;
        size_t index=0;
        bool capture=false, picking=false;
    public:
        bool previewGeometry = false;
        void* geometryDevice = nullptr;
        // Optional scripted orientation for deterministic headless inspections.
        std::optional<float> yaw, pitch;
        bool consumeCapture() { return std::exchange(capture,false); }
        bool busy() const { return job.valid(); }
        void shutdown();
        // One asynchronous command at a time. Return true after the last completion.
        bool tick(const std::string&, uint64_t frame, float (&eye)[3], EditorScene&, TerrainPanel::Factory, compute::svo::TerrainDispatch, const std::function<void(const std::vector<uint64_t>&)>&, EditorUndo&, SceneHierarchy&);
    };
}
