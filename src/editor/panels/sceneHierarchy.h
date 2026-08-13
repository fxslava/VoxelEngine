#pragma once
#include <entt/entt.hpp>

#include <cstdint>
#include <string>

namespace core {
    class AssetManager;
    class MaterialLibrary;
    struct MaterialAsset;
    struct EngineContext;
    enum class TextureChannel : uint32_t;

    // Forward-declared with its underlying type rather than included, matching
    // TextureChannel above: drawCsgControls() takes it by reference, which needs
    // only the declaration, and this header is included by every panel. Pulling
    // sceneComponents.h in here to name one enum would put the whole component
    // set in front of all of them.
    enum class VoxelBlendMode : uint32_t;
}

namespace editor {

    class EditorScene;
    class EditorUndo;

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
                        EditorUndo* undoHistory,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        core::EngineContext* engineContext) {
            scene = editorScene;
            undo = undoHistory;
            assets = assetManager;
            materials = materialLibrary;
            context = engineContext;
        }

        void drawOutliner(bool* open);
        void drawInspector(bool* open);

        /// True for one frame after the user asked to frame the selection through
        /// the context menu. EditorApp owns the camera, so it performs the move.
        /// The F key reaches the same place through EditorShortcuts instead.
        bool consumeFocusRequest();

        /// Whether the outliner window held keyboard focus on the frame just
        /// submitted. Read by EditorUI, which hands it to EditorShortcuts: F and
        /// Escape are commands over the list as well as over the Viewport, and
        /// the table is the only place allowed to decide that.
        bool isOutlinerFocused() const { return outlinerFocused; }

        /// Records the deletion in the history and then destroys the entity.
        ///
        /// Public because the Delete key is routed through EditorShortcuts and
        /// acted on by EditorApp, and both paths have to record before they
        /// destroy -- the record is taken from the live entity, and there is
        /// nothing to take once it is gone. Stating that once is the reason this
        /// is a method rather than two lines at each call site.
        ///
        /// Must not be called while the outliner is submitting rows that name
        /// the entity; the panel's own buttons defer to it through
        /// `pendingDestroy` for exactly that reason.
        void destroyWithUndo(entt::entity entity);

        /// Duplicates `entity`, selects the copy and records the creation.
        /// Public for the same reason as destroyWithUndo().
        entt::entity duplicateWithUndo(entt::entity entity);

    private:
        void drawAddObjectMenu();
        void drawEntityRow(entt::entity entity);
        void drawContextMenu(entt::entity entity);
        void drawTransformSection(entt::entity entity);
        void drawMeshSection(entt::entity entity);
        void drawVoxelRockSection(entt::entity entity);
        void drawVoxelSphereSection(entt::entity entity);
        void drawVoxelCaveSection(entt::entity entity);
        void drawMaterialSection(entt::entity entity);

        /**
         * @brief The CSG controls every volumetric modifier shares: blend mode,
         *        its smoothing width, and where it sits in the stack.
         *
         * One function over references rather than three copies, because the
         * three components carry the same three fields and the interesting part
         * -- greying the smoothing slider out when the mode does not read it --
         * is exactly what a copy would get right twice and wrong once.
         *
         * @param blendRadius The modifier's existing smooth-k. There is no
         *                    separate "smoothness": see VoxelBlendMode.
         * @param smoothMax   Per-shape upper bound; the rock and the sphere
         *                    already publish different ones.
         * @return true if anything was edited this frame.
         */
        bool drawCsgControls(core::VoxelBlendMode& blendMode,
                             float& blendRadius,
                             int32_t& layerOrder,
                             float smoothMin,
                             float smoothMax);
        void drawRigidBodySection(entt::entity entity);

        /// One texture slot: its current URI, a drop target for a texture from
        /// the Content Browser, and a button to clear it. True when the slot
        /// changed, which is the caller's cue to stream the new map in.
        bool drawTextureSlot(const char* label, std::string& uri, const char* tooltip);

        /// An R/G/B/A selector for one scalar's routing through a packed map,
        /// laid out like drawTextureSlot above -- widget first, name after -- so
        /// the two read as one block. True on the frame the choice changed.
        bool drawChannelCombo(const char* label, core::TextureChannel& channel, const char* tooltip);

        /// Accepts an asset URI dropped onto the most recent item or window and
        /// instantiates it. Returns true when something was placed.
        bool acceptAssetDrop(bool onWindow);

        EditorScene* scene = nullptr;

        // Every section that edits a component brackets its widgets with a
        // ComponentEditScope from here, which is what turns a slider drag into a
        // single history entry instead of one per frame. Panels never talk to
        // CommandHistory directly.
        EditorUndo* undo = nullptr;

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
        bool outlinerFocused = false;

        // Rename is modal on one entity at a time; the buffer holds the in-progress
        // text so it survives the frame the field is being edited on.
        entt::entity renaming = entt::null;
        char renameBuffer[128] = {};
    };
}
