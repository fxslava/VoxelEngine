#pragma once
#include "editor/input/editorShortcuts.h"
#include "editor/modelQuery.h"
#include "editor/panels/splineEditor.h"
#include <entt/entt.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace core {
    class AssetManager;
    class MaterialLibrary;
    struct MaterialAsset;
    struct EngineContext;
    enum class TextureChannel : uint32_t;

    enum class VoxelBlendMode : uint32_t;
    enum class VoxelPrimitiveKind : uint32_t;
}

namespace compute::svo {
    class CsgTree;
    struct CsgNode;
}

namespace editor {
    class EditorCamera;
    class EditorScene;
    class EditorUndo;
    class ThumbnailCache;

    class SceneHierarchy {
    public:
        SceneHierarchy();

        ~SceneHierarchy();

        SceneHierarchy(const SceneHierarchy&) = delete;
        SceneHierarchy& operator=(const SceneHierarchy&) = delete;

        void initialize(const EditorShortcuts& shortcuts, EditorScene* editorScene,
                        EditorUndo* undoHistory,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        core::EngineContext* engineContext,
                        ThumbnailCache* thumbnailCache = nullptr,
                        EditorCamera* editorCamera = nullptr) {
            keys = &shortcuts;
            scene = editorScene;
            undo = undoHistory;
            assets = assetManager;
            materials = materialLibrary;
            context = engineContext;
            thumbnails = thumbnailCache;
            camera = editorCamera;
        }

        bool clearedOutliner=false;
        void drawOutliner(bool* open);
        void drawInspector(bool* open);

        bool exportMesh = false;
        std::string droppedAsset;
        ModelQuery modelQuery;
        SplineEditor splines;
        void selectAt(float ndcX,float ndcY,bool toggle,bool cycle);
        void renameSelection();
        bool consumeFocusRequest();

        bool isOutlinerFocused() const { return outlinerFocused; }

        void destroyWithUndo(entt::entity entity);

        entt::entity duplicateWithUndo(entt::entity entity);

    private:
        void drawAddObjectMenu();

        void drawEmptySpaceContextMenu();

        void drawAddCsgMenu();
        void drawEntityRow(entt::entity entity);

        void beginRename(entt::entity entity);

        bool drawInlineRename(entt::entity entity);
        void drawContextMenu(entt::entity entity);
        void drawTransformSection(entt::entity entity);
        void drawMeshSection(entt::entity entity);
        void drawVoxelRockSection(entt::entity entity);
        void drawVoxelSphereSection(entt::entity entity);
        void drawVoxelCaveSection(entt::entity entity);
        void drawMaterialSection(entt::entity entity);

        void drawCsgSection();

        void drawCsgNodeRow(const compute::svo::CsgNode& node);

        void drawCsgEmptySlotRow(uint64_t parentUuid, int slot);

        void drawCsgNodeIcon(const compute::svo::CsgNode& node);

        void drawLayerReorderGap(int insertIndex);

        void applyLayerReorder(uint64_t layer, int insertIndex);

        void csgDragSource(uint64_t uuid, const char* label);

        void csgDropTarget(uint64_t parentUuid, int slot);

        void drawCsgSlotCreateMenu(uint64_t parentUuid, int slot);

        void drawCsgContextMenu(const compute::svo::CsgNode& node);

        void drawVoxelNodeSection(entt::entity entity);

        void drawProceduralLayerSection(entt::entity entity);
        void drawVoxelOperatorSection(entt::entity entity);
        void drawVoxelPrimitiveSection(entt::entity entity);
        void drawVoxelLayerSection(entt::entity entity);
        void drawVoxelLayerStorage(entt::entity entity);
        void drawVoxelBoxSection(entt::entity entity);
        void drawVoxelCylinderSection(entt::entity entity);
        void drawVoxelProfileSection(entt::entity entity);
        void drawVoxelCapsuleSection(entt::entity entity);

        bool isCsgNode(entt::entity entity) const;

        bool drawCsgControls(core::VoxelBlendMode& blendMode,
                             float& blendRadius,
                             int32_t& layerOrder,
                             float smoothMin,
                             float smoothMax);
        void drawRigidBodySection(entt::entity entity);

        bool drawTextureSlot(const char* label, std::string& uri, const char* tooltip);

        bool drawChannelCombo(const char* label, core::TextureChannel& channel, const char* tooltip);

        bool acceptAssetDrop(bool onWindow);

        EditorScene* scene = nullptr;
        EditorCamera* camera = nullptr;

        EditorUndo* undo = nullptr;

        core::AssetManager* assets = nullptr;
        core::MaterialLibrary* materials = nullptr;

        core::EngineContext* context = nullptr;

        ThumbnailCache* thumbnails = nullptr;

        entt::entity pendingDestroy = entt::null;

    public:
        uint64_t pendingVoxelize = 0;
        std::vector<uint64_t> pendingBakeRoots;

    private:
        const EditorShortcuts* keys = nullptr;
        const compute::svo::CsgTree* csgTree = nullptr;

        struct PendingReparent {
            uint64_t node   = 0;
            uint64_t parent = 0;
            int      slot   = 0;
        };
        PendingReparent pendingReparent;

        struct PendingReorder {
            uint64_t layer  = 0;
            int      insert = 0;
        };
        PendingReorder pendingReorder;

        struct PendingCreate {
            uint64_t parent     = 0;
            int      slot       = 0;
            bool     active     = false;
            bool     isOperator = false;

            core::VoxelPrimitiveKind primitiveKind{};
            core::VoxelBlendMode     operatorMode{};
        };
        PendingCreate pendingCreate;

        uint64_t revealSelection = 0;
        bool focusRequested = false;
        bool outlinerFocused = false;

        entt::entity renaming = entt::null;
        char renameBuffer[128] = {};
    };
}
