#pragma once
#include "compute/svo/terrainAuthoring.h"
#include <memory>
#include <string>

namespace editor {
    class BrushManager;
    using BrushController=BrushManager;
    class EditorScene;
    class EditorCamera;
    class ViewportPanel;
    class EditorShortcuts;

    class TerrainPanel {
    public:
        using Factory = std::function<compute::svo::TerrainSampler(bool includeProcedural)>;
        TerrainPanel();
        ~TerrainPanel();
        static compute::svo::TerrainSampler cacheSurface(EditorScene&,compute::svo::TerrainSampler);
        void draw(EditorScene&, EditorCamera&, ViewportPanel&, Factory, compute::svo::TerrainDispatch,
                  uint64_t frame, int64_t inputUs, EditorShortcuts& keys);
        std::string workspaceState(bool paint) const;
        void restoreWorkspace(bool paint,const std::string&);
        BrushController& controller();
        bool activateFieldMask(ViewportPanel&,uint64_t field,unsigned channel);
        void toolbar(EditorCamera&,ViewportPanel&,EditorShortcuts&);
        void prepareInput(EditorScene&,bool replay);
        bool busy() const;
        bool brushReady() const;
        const compute::svo::TerrainDab& brush() const;
        std::string toolId() const;
        void awaitFramePreview();
        void shutdown();
        void requestHistory(bool redo);
        // World-space callers share the interactive writer, progress and cancellation.
        bool submitStroke(EditorScene&, compute::svo::TerrainStroke, bool voxel, compute::svo::TerrainSampler);
        bool submitHistory(EditorScene&, bool redo);
        std::string lastStrokeMessage() const;
        void setReplayBrush(bool voxel);
        void selectVoxelLayer(uint64_t layer,int32_t order);
        void selectSculptLayer(bool voxel,uint64_t id,int32_t order,bool pending=false);
        const std::vector<compute::svo::TerrainLayerInfo>& sculptLayers() const;
        uint64_t sculptTarget() const;
        bool pendingVoxelTarget(uint64_t id) const;
        std::string targetLabel() const;
        void refreshLayers(EditorScene&,bool force=false);
        void modifyLayer(EditorScene&,uint64_t id,bool duplicate);
        void mergeLayers(EditorScene&,std::vector<uint64_t> ids);
        void configureClayReplay(int alpha,float radius,const std::string& captureDir, bool directSmooth=false);
        void cancelStroke();
        void selectImport(const std::string& path);
    private:
        struct Impl;
        std::unique_ptr<Impl> state;
    };
}
