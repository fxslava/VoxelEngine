#pragma once
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>
#include <string>

namespace core { class AssetManager; }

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
        void initialize(core::AssetManager* assetManager);

        entt::registry& registry() { return world; }
        const entt::registry& registry() const { return world; }

        // --- selection --------------------------------------------------------
        entt::entity selection() const { return selected; }
        void select(entt::entity entity) { selected = entity; }
        void clearSelection() { selected = entt::null; }
        bool hasSelection() const { return selected != entt::null && world.valid(selected); }

        // --- editing ----------------------------------------------------------

        /// Creates an entity for `meshUri` and starts the asset loading. The mesh
        /// pops in when it arrives; the entity is selectable and movable
        /// immediately, which is what makes a drop feel instant.
        entt::entity instantiateMesh(const std::string& meshUri,
                                     const std::string& displayName,
                                     const DirectX::XMFLOAT3& position);

        entt::entity createEmpty(const std::string& displayName,
                                 const DirectX::XMFLOAT3& position);

        entt::entity duplicate(entt::entity source);
        void destroyEntity(entt::entity entity);
        void clear();

        /// Polls in-flight asset loads and publishes finished geometry onto the
        /// entities waiting for it. Call once per frame.
        void resolveAssets();

        /// True while any entity is still waiting on geometry that has neither
        /// arrived nor failed. Anything that needs a mesh's bounds -- fitting a
        /// collider, framing the selection -- has to wait for this to go false or
        /// it will measure the placeholder instead.
        bool hasPendingAssets() const;

        // --- files ------------------------------------------------------------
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

        /// Restores the snapshot taken by captureSnapshot(). Selection is
        /// preserved by index where it still resolves.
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

        entt::entity selected = entt::null;

        std::string scenePath;
        std::string snapshot;
        bool dirty = false;
    };
}
