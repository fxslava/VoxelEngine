#pragma once
#include "compute/svo/terrainAuthoring.h"
#include <memory>

namespace editor {
    class EditorScene;
    class EditorCamera;
    class ViewportPanel;

    class TerrainPanel {
    public:
        using Factory = std::function<compute::svo::TerrainSampler()>;
        TerrainPanel();
        ~TerrainPanel();
        void draw(EditorScene&, EditorCamera&, ViewportPanel&, Factory, compute::svo::TerrainDispatch,
                  uint64_t frame, int64_t inputUs);
        bool busy() const;
        void awaitFramePreview();
        void shutdown();
        void requestHistory(bool redo);
        void setReplayBrush(bool voxel);
        void cancelStroke();
        void selectImport(const std::string& path);
    private:
        struct Impl;
        std::unique_ptr<Impl> state;
    };
}
