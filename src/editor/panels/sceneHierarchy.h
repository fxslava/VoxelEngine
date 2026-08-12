#pragma once
#include <entt/entt.hpp>

#include <string>

namespace core {
    class AssetManager;
    class MaterialLibrary;
    struct MaterialAsset;
    struct EngineContext;
}

namespace editor {

    class EditorScene;

    // ==========================================================================
    // SCENE HIERARCHY
    //
    // The outliner and the inspector, together in one type because they are two
    // views of a single piece of state -- the selection -- and splitting them
    // would mean a third object owning it just so both could see it. The
    // selection itself lives on EditorScene, which is what the gizmo and the
    // renderer read too.
    //
    // "Hierarchy" is currently a flat list, and the name is a promise rather than
    // a description: the ECS has no parent/child relation yet. When it grows one,
    // this is the panel that gains the tree, and nothing else has to change --
    // no other code walks the entity list for display.
    //
    // Both windows are also drop targets for the Content Browser's asset payload,
    // which is one of the two ways an asset becomes an entity (the other being a
    // drop straight into the viewport).
    // ==========================================================================
    class SceneHierarchy {
    public:
        void initialize(EditorScene* editorScene,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        core::EngineContext* engineContext) {
            scene = editorScene;
            assets = assetManager;
            materials = materialLibrary;
            context = engineContext;
        }

        void drawOutliner(bool* open);
        void drawInspector(bool* open);

        /// True for one frame after the user asked to frame the selection, either
        /// by pressing F over the outliner or through the context menu. EditorApp
        /// owns the camera, so it performs the move.
        bool consumeFocusRequest();

    private:
        void drawAddObjectMenu();
        void drawEntityRow(entt::entity entity);
        void drawContextMenu(entt::entity entity);
        void drawTransformSection(entt::entity entity);
        void drawMeshSection(entt::entity entity);
        void drawVoxelRockSection(entt::entity entity);
        void drawMaterialSection(entt::entity entity);
        void drawRigidBodySection(entt::entity entity);

        /// One texture slot: its current URI, a drop target for a texture from
        /// the Content Browser, and a button to clear it. True when the slot
        /// changed, which is the caller's cue to stream the new map in.
        bool drawTextureSlot(const char* label, std::string& uri, const char* tooltip);

        /// Accepts an asset URI dropped onto the most recent item or window and
        /// instantiates it. Returns true when something was placed.
        bool acceptAssetDrop(bool onWindow);

        EditorScene* scene = nullptr;

        // Needed by the Material section only: the library to resolve and save
        // .mat files, the manager to stream a newly assigned texture in.
        core::AssetManager* assets = nullptr;
        core::MaterialLibrary* materials = nullptr;

        // Read for one question only: is voxel editing available? The panel does
        // not dispatch through it -- EditorVoxelWorld reconciles the registry at
        // the end of the frame -- it only decides whether to offer the type.
        core::EngineContext* context = nullptr;

        // Deferred so the entity is not destroyed while the list that names it is
        // still being walked -- ImGui's row for it would then read freed storage.
        entt::entity pendingDestroy = entt::null;

        bool focusRequested = false;

        // Rename is modal on one entity at a time; the buffer holds the in-progress
        // text so it survives the frame the field is being edited on.
        entt::entity renaming = entt::null;
        char renameBuffer[128] = {};
    };
}
