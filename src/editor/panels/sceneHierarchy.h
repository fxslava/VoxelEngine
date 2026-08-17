#pragma once
#include <entt/entt.hpp>

#include <cstdint>
#include <memory>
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
    enum class VoxelPrimitiveKind : uint32_t;
}

namespace compute::svo {
    // Held by pointer for the reason the enums above are forward-declared, and
    // more so: csgTree.h reaches svoManager.h and therefore <cuda.h>, and this
    // header is included by every panel and by EditorUI. The panel is the only
    // thing that needs the tree, so the CUDA include stays in one .cpp.
    class CsgTree;
    struct CsgNode;
}

namespace editor {

    class EditorScene;
    class EditorUndo;
    class ThumbnailCache;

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
        SceneHierarchy();

        /// Out of line because `csgTree` is a unique_ptr to a forward-declared
        /// type: the implicit destructor would need the definition here, which
        /// is exactly what holding it by pointer avoids.
        ~SceneHierarchy();

        SceneHierarchy(const SceneHierarchy&) = delete;
        SceneHierarchy& operator=(const SceneHierarchy&) = delete;

        void initialize(EditorScene* editorScene,
                        EditorUndo* undoHistory,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        core::EngineContext* engineContext,
                        ThumbnailCache* thumbnailCache = nullptr) {
            scene = editorScene;
            undo = undoHistory;
            assets = assetManager;
            materials = materialLibrary;
            context = engineContext;
            thumbnails = thumbnailCache;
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
        /// The creation menu's body. Called from the empty-space context menu;
        /// there is no toolbar button any more.
        void drawAddObjectMenu();

        /// Right-clicking the empty area below the last row. The one outliner
        /// action with no row to hang off, so it is the one thing the empty
        /// space is for.
        void drawEmptySpaceContextMenu();

        void drawAddCsgMenu();
        void drawEntityRow(entt::entity entity);

        /// Opens the inline rename field on `entity`, seeded with its current
        /// name. One entry point so the two context menus cannot seed the buffer
        /// two slightly different ways.
        void beginRename(entt::entity entity);

        /// Draws the rename field IF `entity` is the one being renamed, and
        /// returns true when it did -- in which case the caller must not submit
        /// its row, or a click aimed at the text field starts a drag instead.
        /// Shared by the flat list and the CSG tree.
        bool drawInlineRename(entt::entity entity);
        void drawContextMenu(entt::entity entity);
        void drawTransformSection(entt::entity entity);
        void drawMeshSection(entt::entity entity);
        void drawVoxelRockSection(entt::entity entity);
        void drawVoxelSphereSection(entt::entity entity);
        void drawVoxelCaveSection(entt::entity entity);
        void drawMaterialSection(entt::entity entity);

        // --- the CSG tree view -------------------------------------------------
        //
        // The outliner's second mode. A CSG node is NOT drawn in the flat list:
        // its position in the expression is the whole of what there is to say
        // about it, and a row in two places would be a row a user can select
        // twice and reparent from one of them.

        /// The whole "CSG Tree" section: every root, then its subtree.
        void drawCsgSection();

        /// One node and, when it is an operator, its two slot rows beneath it.
        /// Recursive over the tree rather than over the registry -- the tree is
        /// the only thing that knows the order.
        void drawCsgNodeRow(const compute::svo::CsgNode& node);

        /// The `(empty)` placeholder for an unfilled slot. Drawn rather than
        /// omitted, because the shape of an expression should be visible before
        /// it is complete -- and it is the primary place a tree is built, both
        /// as a drop target and as the click-to-create menu.
        void drawCsgEmptySlotRow(uint64_t parentUuid, int slot);

        /**
         * @brief Draws the 3D preview for a CSG node and leaves the cursor on
         *        the same line.
         *
         * Through the SAME ThumbnailCache the Content Browser uses, against
         * procedural meshes registered at startup (sys://meshes/sphere and
         * friends). Not a second preview system and not a font glyph: a node's
         * icon is an off-screen render of the shape, shaded by the viewport's
         * own PSO, so it reads as the thing it names.
         *
         * Draws a reserved blank of the same size while the render is still
         * queued, so a row never changes height when its preview arrives.
         */
        void drawCsgNodeIcon(const compute::svo::CsgNode& node);

        /**
         * @brief A thin drop target BETWEEN two layer rows.
         *
         * The stack is an ordered list, and the gesture for reordering a list is
         * dropping into the gaps, not onto the items -- dropping ONTO a layer
         * already means something else here (adopt into its content slot), and
         * one gesture cannot mean two things.
         *
         * @param insertIndex Position in the procedural-layer sequence the
         *                    dragged layer would take: 0 is above the first, N
         *                    is below the last.
         */
        void drawLayerReorderGap(int insertIndex);

        /// Renumbers the procedural layers so `layer` sits at `insertIndex`,
        /// as one history entry. Deferred to the end of the frame like every
        /// other structural edit -- see `pendingReorder`.
        void applyLayerReorder(uint64_t layer, int insertIndex);

        /// Makes the most recently submitted row a drag SOURCE carrying `uuid`.
        void csgDragSource(uint64_t uuid, const char* label);

        /**
         * @brief Makes the most recently submitted row a drop TARGET.
         *
         * Draws its own highlight -- green for a legal drop, red for one that
         * would form a cycle or overflow the depth cap -- rather than ImGui's
         * default rectangle, which says only "something can land here" and not
         * whether it may.
         *
         * @param parentUuid The operator that would adopt the dragged node.
         * @param slot       Which slot to fill, or -1 for "the first empty one".
         */
        void csgDropTarget(uint64_t parentUuid, int slot);

        /// The create-and-assign menu's body: every primitive and operator, each
        /// of which lands directly in `slot` of `parentUuid`.
        void drawCsgSlotCreateMenu(uint64_t parentUuid, int slot);

        /// Right-click menu for a CSG row: the shared entity actions, plus the
        /// slot assignment and the freeze stub.
        void drawCsgContextMenu(const compute::svo::CsgNode& node);

        /// Inspector sections for the node components.
        void drawVoxelNodeSection(entt::entity entity);

        /// The one section with a blend mode on it. See the .cpp.
        void drawProceduralLayerSection(entt::entity entity);
        void drawVoxelOperatorSection(entt::entity entity);
        void drawVoxelPrimitiveSection(entt::entity entity);
        void drawVoxelLayerSection(entt::entity entity);
        void drawVoxelBoxSection(entt::entity entity);
        void drawVoxelCylinderSection(entt::entity entity);
        void drawVoxelCapsuleSection(entt::entity entity);

        /// True when `entity` belongs to the CSG tree, and is therefore drawn in
        /// the section above rather than in the flat list.
        bool isCsgNode(entt::entity entity) const;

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

        // The Content Browser's preview renderer, borrowed for the CSG rows.
        // Null in any host that has not built one -- the tests, and the runtime
        // debug UI -- in which case the rows fall back to their text tags.
        ThumbnailCache* thumbnails = nullptr;

        // Deferred so the entity is not destroyed while the list that names it is
        // still being walked -- ImGui's row for it would then read freed storage.
        entt::entity pendingDestroy = entt::null;

    public:
        // ══ "VOXELIZE PROCEDURAL LAYER", ASKED FOR BUT NOT PERFORMED HERE ═════
        //
        // The uuid of a layer the user asked to migrate onto the codec. Read and
        // cleared by EditorVoxelWorld, which owns the pagers the migration runs
        // against -- this panel owns rows, not residency.
        //
        // ⚠️ A UUID AND NOT AN ENTITY, unlike pendingDestroy, because this one
        // outlives the frame. The migration takes seconds of ticks and the entity
        // handle would be a dangling reference for all of them if anything else
        // touched the registry meanwhile; the uuid is stable and is what
        // CsgTree keys on anyway.
        uint64_t pendingVoxelize = 0;

    private:

        // The tree's derived state, borrowed from the document. EditorScene owns
        // it now that the Viewport reads it too -- see EditorScene::csgTree().
        // Refreshed once per frame at the top of drawOutliner(), never per row:
        // every row below reads the same snapshot, which is what stops a
        // reparent performed mid-walk from changing the shape of a list ImGui is
        // already half way through submitting.
        const compute::svo::CsgTree* csgTree = nullptr;

        // A reparent asked for while the tree rows were being submitted.
        // Deferred to the end of the frame for the same reason pendingDestroy
        // is: performing it mid-walk would change the list ImGui is halfway
        // through, and the remaining rows would be drawn against a shape that no
        // longer exists.
        struct PendingReparent {
            uint64_t node   = 0;
            uint64_t parent = 0;
            int      slot   = 0;
        };
        PendingReparent pendingReparent;

        // A layer reorder asked for while the rows were being submitted.
        // Deferred for the reason pendingReparent is, and one more: it rewrites
        // layerOrder on several entities at once, which changes the order the
        // remaining rows would be drawn in.
        struct PendingReorder {
            uint64_t layer  = 0;
            int      insert = 0;
        };
        PendingReorder pendingReorder;

        // ...and a create-and-assign, deferred for the same reason and one more:
        // it adds an entity to the registry, which invalidates the tree snapshot
        // every remaining row is being drawn from.
        //
        // `isOperator` selects which of the two kind fields is read. A tagged
        // pair rather than a variant: both are plain enums, this struct is
        // cleared every frame, and the branch is one `if` at the single point of
        // use.
        struct PendingCreate {
            uint64_t parent     = 0;
            int      slot       = 0;
            bool     active     = false;
            bool     isOperator = false;

            core::VoxelPrimitiveKind primitiveKind{};
            core::VoxelBlendMode     operatorMode{};
        };
        PendingCreate pendingCreate;

        bool focusRequested = false;
        bool outlinerFocused = false;

        // Rename is modal on one entity at a time; the buffer holds the in-progress
        // text so it survives the frame the field is being edited on.
        entt::entity renaming = entt::null;
        char renameBuffer[128] = {};
    };
}
