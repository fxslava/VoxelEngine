#pragma once
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace core { class AssetManager; class MaterialLibrary; }

namespace compute::svo {
    // Held by pointer rather than by value: csgTree.h reaches svoManager.h and
    // therefore <cuda.h>, and this header is included by every panel. The
    // definition stays in one .cpp.
    class CsgTree;
}

namespace editor {

    // ==========================================================================
    // EDITOR SCENE
    //
    // The document the editor has open: one entt::registry, one selection, and
    // the operations that act on both.
    //
    // It sits between the panels and engine_core's SceneSerializer, and it exists
    // because those two have very different vocabularies. A panel says "the user
    // dropped this URI at the origin"; the serialiser deals in components. This
    // is where the first becomes the second, and -- just as importantly -- where
    // asset resolution lives: a MeshAssetComponent naming a glTF has to become a
    // MeshComponent holding bindless indices, asynchronously, without any panel
    // knowing that a load is in flight.
    //
    // Deliberately not an engine type. iScene is the runtime's interface, driven
    // by the engine loop with a camera controller and an update tick; an open
    // document has no such loop and no gameplay. Sharing one would force the
    // editor's undo, selection and play-mode snapshot into the runtime.
    // ==========================================================================
    class EditorScene {
    public:
        EditorScene();

        /// Out of line because `csgTreeState` is a unique_ptr to a
        /// forward-declared type: the implicit destructor would need the
        /// definition here, which is exactly what holding it by pointer avoids.
        ~EditorScene();

        EditorScene(const EditorScene&) = delete;
        EditorScene& operator=(const EditorScene&) = delete;

        void initialize(core::AssetManager* assetManager, core::MaterialLibrary* materialLibrary);

        // --- the CSG tree -----------------------------------------------------
        //
        // WHY THIS LIVES ON THE DOCUMENT AND NOT ON A PANEL. It used to belong to
        // SceneHierarchy, as a view concern, with a note that moving it down was
        // a one-line change once there was a second reader. There is one now: the
        // VIEWPORT needs it, because a CSG node's core::transform is LOCAL, in its
        // parent operator's frame, and the gizmo has to draw and write WORLD.
        //
        // Two panels deriving it independently would be two snapshots taken at
        // different points in the frame, and the failure mode is a gizmo that
        // tracks the shape everywhere except on the frame something moved.

        /// Re-derives the tree from the registry. Cheap -- a few linear passes
        /// over tens of nodes -- so it runs unconditionally near the top of the
        /// frame rather than behind a dirty flag.
        void refreshCsgTree();

        /// The tree as of the last refreshCsgTree(). Never null.
        const compute::svo::CsgTree& csgTree() const { return *csgTreeState; }

        entt::registry& registry() { return world; }
        const entt::registry& registry() const { return world; }

        // --- selection --------------------------------------------------------
        entt::entity selection() const { return selected; }
        void select(entt::entity entity) { selected = entity; }
        void clearSelection() { selected = entt::null; }
        bool hasSelection() const { return selected != entt::null && world.valid(selected); }

        // --- identity ---------------------------------------------------------

        /// Stable id of `entity`, or 0 if it has none (which only happens for an
        /// entity created outside this class).
        uint64_t uuidOf(entt::entity entity) const;

        /// The entity carrying `uuid`, or entt::null. Linear, which is the right
        /// shape here: it is called once per Play/Stop transition over a scene of
        /// tens of entities, and an index would be one more thing to keep in step
        /// with every create and destroy.
        entt::entity findByUUID(uint64_t uuid) const;

        // --- editing ----------------------------------------------------------

        /// Creates an entity for `meshUri` and starts the asset loading. The mesh
        /// pops in when it arrives; the entity is selectable and movable
        /// immediately, which is what makes a drop feel instant.
        entt::entity instantiateMesh(const std::string& meshUri,
                                     const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        entt::entity createEmpty(const std::string& displayName,
                                 const DirectX::XMFLOAT3& position);

        /// Creates a procedural rock: a spatial modifier over the voxel world
        /// rather than a mesh. It has no geometry of its own -- what appears in
        /// the viewport is the voxel field it edits, drawn by the voxel
        /// pipeline -- so it carries no MeshComponent and no material, and
        /// nothing about it is streamed. It is visible one dispatch after this
        /// returns.
        entt::entity instantiateRock(const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        /// Creates an analytic sphere modifier. Same kind of object as the rock
        /// above -- no mesh, no material, visible one dispatch later -- but its
        /// surface is exact, which is what makes it the reference shape for
        /// debugging the voxelisation and meshing pipeline.
        entt::entity instantiateSphere(const std::string& displayName,
                                       const DirectX::XMFLOAT3& position);

        /// Creates a SUBTRACTIVE cave modifier -- the only primitive that
        /// removes density rather than adding it, and therefore the only one
        /// that promotes macro-chunks from the 2.5D canvas to real 3D voxels.
        ///
        /// Placed in open air it does nothing visible, which is correct:
        /// subtracting from nothing leaves nothing. Drag it into ground to carve.
        entt::entity instantiateCave(const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        // --- CSG tree nodes ---------------------------------------------------
        //
        // Everything below creates an entity carrying VoxelNodeComponent, which
        // is what makes it part of the voxel EXPRESSION rather than one more
        // entry on the flat modifier stack. The two coexist: an entity with a
        // VoxelSphereComponent and no node component is still dispatched by the
        // old path, unchanged.

        /// Creates an operator node -- a combiner with two empty slots and no
        /// shape of its own. Inert until something is dropped into a slot, which
        /// is deliberate: the Outliner can show the shape of an expression
        /// before it is complete.
        entt::entity instantiateCsgOperator(core::VoxelBlendMode op,
                                            const std::string& displayName,
                                            const DirectX::XMFLOAT3& position);

        /**
         * @brief Creates a PROCEDURAL LAYER: the wrapper that owns one AST and
         *        says how it composites with everything beneath it.
         *
         * The only entity in the scene with a blend mode. Everything inside it
         * is a pure expression that knows nothing about the layer -- which is
         * what lets a subtree be dragged from one layer to another and mean the
         * same thing in both.
         *
         * @param content The AST this layer owns, by UUID. 0 makes an empty
         *                layer, which is legal and compiles to nothing.
         */
        entt::entity instantiateProceduralLayer(core::VoxelBlendMode blend,
                                                const std::string& displayName,
                                                uint64_t content = 0);

        /**
         * @brief Wraps `node` in a fresh procedural layer and returns the layer.
         *
         * WHY ROOT-LEVEL CREATION AUTO-WRAPS. An AST node has no blend mode, so
         * a primitive sitting loose at the root has nothing to say about how it
         * meets the world -- it is folded by an implicit Union and there is
         * nowhere to change that. Wrapping it means the very first thing a user
         * makes is already a thing they can turn into a carve, reorder, or mute
         * as a unit, without having to know that "layer" is a concept first.
         *
         * Only for creation AT THE ROOT. A node created into an operator's slot
         * is part of an expression that already has a layer above it somewhere,
         * and wrapping it there would put a compositor in the middle of a tree.
         *
         * @return The layer, or entt::null when `node` is not a valid CSG node.
         */
        entt::entity wrapInProceduralLayer(entt::entity node);

        /// Creates a leaf node of `kind`, with the matching shape component at
        /// its defaults. Unlike an operator, a leaf may be scaled non-uniformly
        /// -- stretching an ellipsoid into a tunnel is how the engine has always
        /// authored one.
        entt::entity instantiateCsgPrimitive(core::VoxelPrimitiveKind kind,
                                             const std::string& displayName,
                                             const DirectX::XMFLOAT3& position);

        /**
         * @brief The terrain canvas as a first-class node, created on demand.
         *
         * The canvas is implicit today: a global heightfield with a stack of
         * VoxelHeightmapComponents behind it and no node in the tree at all.
         * Promoting it to one entity is worth the churn for three reasons, and
         * the second is the one that cannot be worked around:
         *
         *   1. The base becomes visible, disableable and reorderable. "Turn the
         *      terrain off" is currently not expressible; it becomes a toggle.
         *   2. Subtract(Sphere, Canvas) -- a shape with the ground bitten out of
         *      it -- becomes expressible the moment the canvas can sit in a
         *      slot. Today it is not, at any price.
         *   3. One list, not two. A separate layer panel beside a CSG tree
         *      would have to be kept in sync by hand, and the first thing a user
         *      would ask for is to drag between them.
         *
         * A plain root, unioned with the others like anything else -- there is
         * no ordering to give it and nothing beneath it to be beneath.
         * Idempotent: returns the existing canvas node if there is one.
         */
        entt::entity ensureTerrainCanvasNode();

        /// The canvas node, or entt::null when the scene has none. Does not
        /// create one -- the Outliner uses this to decide whether to offer the
        /// action rather than to perform it as a side effect of drawing.
        entt::entity terrainCanvasNode() const;

        entt::entity duplicate(entt::entity source);
        void destroyEntity(entt::entity entity);
        void clear();

        // ======================================================================
        // DELETING A CSG NODE IS NOT DELETING ONE ENTITY
        //
        // A node's operands live on OTHER entities, referenced by UUID out of the
        // parent's slots. Destroying only the entity the user clicked therefore
        // leaves its whole subtree in the registry -- and an orphan is not inert:
        // CsgTree derives parentage from the slots, so a node nothing names is a
        // ROOT, and roots are composited into the world by an implicit Union.
        //
        // THAT IS THE PHANTOM. Deleting "Layer: Sphere" left the Sphere behind as
        // a root, still authoring density, still CSG-unioning with anything
        // dragged near it -- which is why the leftover blends with a live shape
        // instead of merely sitting there as a stale mesh. It is a live operand
        // in the expression, not a cache that failed to invalidate.
        //
        // The set is also symmetric with creation: drawAddCsgMenu() makes a node
        // AND the procedural layer wrapping it, recorded as one history entry, so
        // deleting the node has to take that scaffolding with it or one Ctrl+Z's
        // worth of authoring needs two presses of Delete to undo.
        // ======================================================================
        struct CsgDeletion {
            /// Everything to destroy, DEEPEST FIRST. The order does not matter to
            /// the registry -- references are by UUID and a dangling slot is inert
            /// -- but it is the order the undo record is built in, and there the
            /// reverse walk is what puts parents back before the slots naming
            /// them are restored.
            std::vector<entt::entity> entities;

            /// A SURVIVING operator or procedural layer whose slot names one of
            /// the entities above, and which must therefore have that slot
            /// cleared. entt::null when the parent is itself being deleted, or
            /// when the node was a root.
            ///
            /// Left dangling the tree would cope -- a slot pointing at a deleted
            /// node compiles exactly as an empty one -- but the reference would
            /// survive into the saved scene, and a UUID that resolves to nothing
            /// is indistinguishable from one whose entity failed to load.
            entt::entity slotHolder = entt::null;
        };

        /**
         * @brief What deleting @p root has to take with it.
         *
         * A pure query: it reads the registry and writes nothing, which is what
         * lets the undo layer build its record from the same answer the
         * no-history path acts on. Non-CSG entities come back as themselves and
         * no slot holder, so every caller can go through this.
         */
        CsgDeletion planCsgDeletion(entt::entity root) const;

        /// Carries out planCsgDeletion(). The path a delete takes when there is
        /// no undo history to record into; EditorUndo::recordDestroyTree() is
        /// the one that has.
        void destroyEntityTree(entt::entity root);

        /// The operator or procedural layer whose slot names @p uuid, or
        /// entt::null when the node is a root. Swept out of the registry rather
        /// than asked of a CsgTree, deliberately: this has to be correct against
        /// a document that has been edited since the tree was last rebuilt.
        entt::entity csgSlotHolderOf(uint64_t uuid) const;

        /// Zeroes every slot of @p holder that names one of @p removed. Public
        /// because the undo layer brackets it with a before/after copy of the
        /// component rather than reimplementing which slots matched.
        void clearCsgSlotsNaming(entt::entity holder, const std::vector<entt::entity>& removed);

        /// Polls in-flight asset loads and publishes finished geometry onto the
        /// entities waiting for it. Call once per frame.
        void resolveAssets();

        /// Requests everything one entity references -- its mesh, its material's
        /// texture maps -- and fills in the runtime components a loaded or
        /// recreated entity does not carry (an empty MeshComponent for
        /// resolveAssets() to complete, a MaterialAssetComponent migrated from
        /// the legacy fields).
        ///
        /// Public because the undo history calls it: an entity brought back from
        /// a serialised record has authored URIs and no handles, which is exactly
        /// the state an entity loaded from a file is in.
        void refreshAssetsFor(entt::entity entity);

        /// True while any entity is still waiting on geometry that has neither
        /// arrived nor failed. Anything that needs a mesh's bounds -- fitting a
        /// collider, framing the selection -- has to wait for this to go false or
        /// it will measure the placeholder instead.
        bool hasPendingAssets() const;

        // --- files ------------------------------------------------------------

        /**
         * @brief Runs immediately before the registry is serialised.
         *
         * For state that lives OUTSIDE the registry and has to be folded into it
         * to be saved -- the terrain canvas's sculpt layer is the case this
         * exists for: the strokes live in VRAM, and reading them back on every
         * frame just in case the user saves is not affordable.
         *
         * A hook rather than a direct call because the save is triggered from
         * EditorUI, which owns neither the voxel world nor any other subsystem
         * that might need one. EditorApp, which owns both, installs it.
         */
        void setPreSaveHook(std::function<void(entt::registry&)> hook) {
            preSave = std::move(hook);
        }

        /**
         * @brief Run after a successful save, with the path that was written.
         *
         * ⚠️ NOT THE SAME HOOK AS preSave WITH A DIFFERENT ARGUMENT. preSave
         * folds out-of-registry state INTO the document so the serialiser can
         * see it. This is for state that does not go in the document at all and
         * has to be written BESIDE it -- today exactly one thing: a voxel
         * layer's density, which is hundreds of megabytes of compressed sectors
         * and belongs in a `.voxel` next to the scene rather than in it.
         *
         * The path is passed because a Save As has to put the sidecars beside
         * the NEW file, and `currentPath()` has only just become that.
         */
        void setPostSaveHook(std::function<void(entt::registry&, const std::string&)> hook) {
            postSave = std::move(hook);
        }

        /// The mirror image: run after a successful load, with the path read.
        /// Where the sidecars beside a scene are opened.
        void setPostLoadHook(std::function<void(entt::registry&, const std::string&)> hook) {
            postLoad = std::move(hook);
        }

        bool saveToFile(const std::string& path);
        bool loadFromFile(const std::string& path);

        const std::string& currentPath() const { return scenePath; }
        bool isDirty() const { return dirty; }
        void markDirty() { dirty = true; }

        // --- play mode --------------------------------------------------------

        /// Serialises the whole scene to memory. Entering Play does this so that
        /// leaving it can put every transform back exactly as authored -- the
        /// same guarantee Unity gives, and for the same reason: a simulation that
        /// silently edits the document is a data-loss bug.
        void captureSnapshot();

        /// Restores the snapshot taken by captureSnapshot(). The selection is
        /// re-established through its UUID -- see the .cpp for why nothing else
        /// would survive the round trip.
        void restoreSnapshot();

        // --- queries ----------------------------------------------------------

        /// World-space bounding sphere of `entity`, from its mesh AABB when one
        /// has loaded and from a unit box otherwise. False if the entity has no
        /// transform. Drives "focus the selection".
        bool boundingSphere(entt::entity entity,
                            DirectX::XMFLOAT3& outCenter,
                            float& outRadius) const;

        /// The name shown in the outliner, falling back to a synthesised one so a
        /// row is never blank.
        std::string displayName(entt::entity entity) const;

    private:
        /// Requests every asset the scene references. Run after a load, where the
        /// components exist but nothing has been asked of the AssetManager yet.
        void requestReferencedAssets();

        entt::registry world;
        core::AssetManager* assets = nullptr;

        // Needed only to stream a material's maps in when a scene is opened or a
        // Play session is rolled back. The scene never bakes a MaterialData --
        // that is the renderer's job, once per draw.
        core::MaterialLibrary* materials = nullptr;

        entt::entity selected = entt::null;

        /// See refreshCsgTree(). Owned here so the Outliner and the Viewport read
        /// the same snapshot.
        std::unique_ptr<compute::svo::CsgTree> csgTreeState;

        /// Installed by EditorApp; see setPreSaveHook(). Null in any host that
        /// has no out-of-registry state to fold in, which is every host but the
        /// editor.
        std::function<void(entt::registry&)> preSave;

        std::string scenePath;

        /// See setPostSaveHook() / setPostLoadHook().
        std::function<void(entt::registry&, const std::string&)> postSave;
        std::function<void(entt::registry&, const std::string&)> postLoad;
        std::string snapshot;

        // The selection at the moment captureSnapshot() ran, held as an id
        // rather than as a handle: restoring rebuilds the registry, and every
        // handle taken before that names a different entity afterwards.
        uint64_t snapshotSelectionUuid = 0;

        bool dirty = false;
    };
}
