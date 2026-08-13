#include "editor/editorScene.h"

#include "assets/assetManager.h"
#include "assets/gltfMaterialImport.h"
#include "assets/materialLibrary.h"
#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <filesystem>
#include <vector>

using namespace DirectX;

namespace editor {

    void EditorScene::initialize(core::AssetManager* assetManager, core::MaterialLibrary* materialLibrary) {
        assets = assetManager;
        materials = materialLibrary;
    }

    // ==========================================================================
    // EDITING
    // ==========================================================================
    entt::entity EditorScene::createEmpty(const std::string& displayName, const XMFLOAT3& position) {
        const entt::entity entity = world.create();

        // Identity first, and unconditionally: every path that makes an entity
        // in this class goes through here, which is what lets everything
        // downstream assume the component is present rather than test for it.
        world.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ core::makeUUID() });

        world.emplace<core::NameComponent>(entity, core::NameComponent{ displayName });

        core::transform tf;
        tf.position = position;
        tf.currentMatrix  = tf.getMatrix();
        tf.previousMatrix = tf.currentMatrix;
        world.emplace<core::transform>(entity, tf);

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::instantiateRock(const std::string& displayName,
                                              const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        // Defaults from the component, with one exception: the seed is derived
        // from the entity's own stable id. Two rocks dropped in a row with the
        // shared default seed would be the same rock twice, and the first thing
        // anyone would do is reach for Randomise -- so it is done here instead.
        core::VoxelRockComponent rock;
        rock.seed = static_cast<uint32_t>(world.get<core::UUIDComponent>(entity).value);

        world.emplace<core::VoxelRockComponent>(entity, rock);

        // No RigidBodyComponent. A rock is terrain, not a body: the voxel world
        // it writes into is what the collision bridge reads, so giving it a
        // second, mesh-shaped collider would have it collide with itself.

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::instantiateSphere(const std::string& displayName,
                                                const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        // Straight component defaults, with no per-entity variation at all --
        // deliberately unlike instantiateRock() above, which derives a seed. Two
        // spheres dropped in a row SHOULD be identical: comparing a known-good
        // one against one that has been dragged is how the pipeline gets
        // debugged, and that comparison needs the control to be reproducible.
        world.emplace<core::VoxelSphereComponent>(entity, core::VoxelSphereComponent{});

        // No RigidBodyComponent, for the reason given in instantiateRock().

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::instantiateCave(const std::string& displayName,
                                              const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        // Straight component defaults, like the sphere: SmoothSubtract at a 2 m
        // fillet, which is a cave rather than a drilled hole.
        //
        // A cave placed in empty air does nothing visible, and that is correct
        // rather than broken -- subtracting from nothing leaves nothing. It has
        // to be dragged into ground before it carves anything, which is also
        // when it promotes those macro-chunks from 2.5D canvas to real voxels.
        world.emplace<core::VoxelCaveComponent>(entity, core::VoxelCaveComponent{});

        // No RigidBodyComponent, for the reason given in instantiateRock().

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::instantiateMesh(const std::string& meshUri,
                                              const std::string& displayName,
                                              const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        core::MeshAssetComponent authored;
        authored.meshUri = meshUri;
        world.emplace<core::MeshAssetComponent>(entity, std::move(authored));

        // An inline material from the start, rather than none until someone
        // assigns one. It is what the Details panel's Material section edits and
        // what a dropped texture lands on, so creating it here is the difference
        // between "drop a normal map on this" working immediately and requiring
        // an Add Material click first.
        //
        // Inline and not a .mat reference even when the model brought a full
        // material with it: importing writes a per-entity material, so a second
        // copy of the same asset can be tweaked without moving the first. Saving
        // it out as a shared .mat is the Material section's job, on request.
        core::MaterialAssetComponent material;

        // A glTF carries its own surface description, including -- crucially --
        // the channel packing of its metallic-roughness map, which the format
        // fixes as G and B. Reading it here is what makes a dropped helmet arrive
        // with correct reflections instead of arriving grey and needing an artist
        // to reproduce five texture assignments and two channel choices by hand.
        //
        // A model with no materials leaves the defaults untouched -- importing
        // reports that by returning false and writing nothing.
        if (core::isGltfUri(meshUri)) {
            core::importGltfMaterial(meshUri, material.inlineMaterial);
        }

        world.emplace<core::MaterialAssetComponent>(entity, std::move(material));

        // An empty MeshComponent from the start. The renderer skips a zero index
        // count, so the entity is simply invisible until the load lands -- which
        // is what lets the entity be selected, named and moved while its geometry
        // is still being read off disk.
        core::MeshComponent mesh{};
        mesh.indexCount = 0;
        mesh.pipeline = core::RenderPipeline::ClassicIA;
        world.emplace<core::MeshComponent>(entity, mesh);

        // A dynamic box by default, sized from the mesh when Play starts. Dropping
        // an asset in and pressing Play should make it fall; requiring a visit to
        // the inspector first would make the common case the exceptional one.
        world.emplace<core::RigidBodyComponent>(entity, core::RigidBodyComponent{});

        if (assets) {
            assets->loadMeshAsync(meshUri);
        }

        // The maps an import just named have to be asked for, or the entity
        // renders untextured until something else happens to request them --
        // resolveAssets() only streams geometry, and requestReferencedAssets()
        // runs on load, not on create.
        if (materials) {
            materials->requestTextures(world.get<core::MaterialAssetComponent>(entity));
        }

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::duplicate(entt::entity source) {
        if (!world.valid(source)) return entt::null;

        const entt::entity copy = world.create();

        // A fresh identity, never the source's. The point of a UUID is that it
        // names one object; copying it would give two entities the same name and
        // make findByUUID() -- and so the Play/Stop selection restore -- pick
        // whichever happened to be walked first.
        world.emplace<core::UUIDComponent>(copy, core::UUIDComponent{ core::makeUUID() });

        if (const auto* name = world.try_get<core::NameComponent>(source)) {
            world.emplace<core::NameComponent>(copy, core::NameComponent{ name->name + " Copy" });
        }
        if (const auto* tf = world.try_get<core::transform>(source)) {
            world.emplace<core::transform>(copy, *tf);
        }
        if (const auto* authored = world.try_get<core::MeshAssetComponent>(source)) {
            world.emplace<core::MeshAssetComponent>(copy, *authored);
        }

        // Copied by value, including the inline half. A duplicate of an entity
        // with an inline material gets its own copy to edit; one that references
        // a .mat keeps referencing the same file, so editing that file still
        // moves both -- which is what sharing an asset is supposed to mean.
        if (const auto* material = world.try_get<core::MaterialAssetComponent>(source)) {
            world.emplace<core::MaterialAssetComponent>(copy, *material);
        }
        if (const auto* body = world.try_get<core::RigidBodyComponent>(source)) {
            world.emplace<core::RigidBodyComponent>(copy, *body);
        }
        if (const auto* light = world.try_get<core::PointLightComponent>(source)) {
            world.emplace<core::PointLightComponent>(copy, *light);
        }

        // The copy keeps the source's noise seed, so it is recognisably the same
        // rock rather than an unrelated one. It gets its own placement in the
        // voxel world regardless, because the modifier keys on the UUID above
        // and this entity was given a fresh one.
        if (const auto* rock = world.try_get<core::VoxelRockComponent>(source)) {
            world.emplace<core::VoxelRockComponent>(copy, *rock);
        }

        // Same as the rock: a fresh UUID means a fresh placement, so the copy is
        // a second sphere in the world rather than a second reference to the one.
        if (const auto* sphere = world.try_get<core::VoxelSphereComponent>(source)) {
            world.emplace<core::VoxelSphereComponent>(copy, *sphere);
        }

        // MeshComponent is copied too, not re-requested: it holds bindless indices
        // into buffers the AssetManager keeps alive for as long as the URI is
        // cached, so the duplicate can share them and appear on the same frame.
        if (const auto* mesh = world.try_get<core::MeshComponent>(source)) {
            world.emplace<core::MeshComponent>(copy, *mesh);
        }

        dirty = true;
        return copy;
    }

    void EditorScene::destroyEntity(entt::entity entity) {
        if (!world.valid(entity)) return;

        if (selected == entity) {
            selected = entt::null;
        }
        world.destroy(entity);
        dirty = true;
    }

    void EditorScene::clear() {
        world.clear();

        // registry.clear() destroys entities and components; it does NOT touch
        // the context, where the voxel world's settings live. Left alone, a new
        // scene would inherit the previous document's grid and terrain -- so
        // "New Scene" on a scene with a heightmap would come up with that
        // heightmap, which is most of what "empty by default" was meant to fix.
        core::SceneSerializer::setVoxelSettings(world, core::GlobalVoxelSettings{});

        selected = entt::null;
        scenePath.clear();
        dirty = false;
    }

    // ==========================================================================
    // IDENTITY
    // ==========================================================================
    uint64_t EditorScene::uuidOf(entt::entity entity) const {
        if (!world.valid(entity)) return 0;

        const auto* uuid = world.try_get<core::UUIDComponent>(entity);
        return uuid ? uuid->value : 0;
    }

    entt::entity EditorScene::findByUUID(uint64_t uuid) const {
        if (uuid == 0) return entt::null;   // "no identity" matches nothing

        for (const entt::entity entity : world.view<const core::UUIDComponent>()) {
            if (world.get<const core::UUIDComponent>(entity).value == uuid) {
                return entity;
            }
        }
        return entt::null;
    }

    // ==========================================================================
    // ASSET RESOLUTION
    //
    // The bridge from authored URIs to live GPU handles, run every frame.
    //
    // It is a poll rather than a callback because AssetManager publishes
    // completion by flipping an atomic on a handle -- there is no completion
    // queue to subscribe to -- and because the work is trivially bounded: only
    // entities whose MeshComponent is still empty are examined, so a settled
    // scene costs one integer compare per mesh.
    // ==========================================================================
    void EditorScene::resolveAssets() {
        if (!assets) return;

        for (const entt::entity entity : world.view<core::MeshAssetComponent, core::MeshComponent>()) {
            auto& mesh = world.get<core::MeshComponent>(entity);
            if (mesh.indexCount != 0) continue;   // already resolved

            const auto& authored = world.get<core::MeshAssetComponent>(entity);
            if (authored.meshUri.empty()) continue;

            const auto handle = assets->getAsset(authored.meshUri);
            if (!handle || handle->state.load() != core::AssetState::Ready) continue;

            mesh.vbSrvIndex = handle->vbIndex.load();
            mesh.ibSrvIndex = handle->ibIndex.load();
            mesh.vbView     = handle->vbView;
            mesh.ibView     = handle->ibView;
            mesh.indexCount = handle->indexCount;
            mesh.aabbMin    = handle->aabbMin;
            mesh.aabbMax    = handle->aabbMax;
        }
    }

    bool EditorScene::hasPendingAssets() const {
        if (!assets) return false;

        for (const entt::entity entity : world.view<core::MeshAssetComponent, core::MeshComponent>()) {
            if (world.get<core::MeshComponent>(entity).indexCount != 0) continue;

            const auto& authored = world.get<core::MeshAssetComponent>(entity);
            if (authored.meshUri.empty()) continue;

            const auto handle = assets->getAsset(authored.meshUri);

            // A load that has already failed is not pending -- it is never
            // arriving, and waiting on it would hang whatever is waiting.
            if (handle && handle->state.load() == core::AssetState::Failed) continue;

            return true;
        }
        return false;
    }

    void EditorScene::refreshAssetsFor(entt::entity entity) {
        if (!assets || !world.valid(entity)) return;

        if (const auto* meshAsset = world.try_get<core::MeshAssetComponent>(entity)) {
            const core::MeshAssetComponent authored = *meshAsset;

            if (!authored.meshUri.empty()) {
                assets->loadMeshAsync(authored.meshUri);
            }
            if (!authored.albedoUri.empty()) {
                assets->loadTextureAsync(authored.albedoUri);
            }

            // Loaded scenes carry no MeshComponent -- it is not serialised -- so
            // add the empty one resolveAssets() fills in.
            if (!world.all_of<core::MeshComponent>(entity)) {
                core::MeshComponent mesh{};
                mesh.indexCount = 0;
                mesh.pipeline = core::RenderPipeline::ClassicIA;
                world.emplace<core::MeshComponent>(entity, mesh);
            }

            // A scene written before materials existed describes its surface in
            // MeshAssetComponent's four legacy fields. Promoting them here rather
            // than teaching every reader to check both places means the rest of
            // the editor -- inspector, renderer, drop targets -- only ever sees a
            // MaterialAssetComponent, and the old file still opens looking the
            // way its author left it.
            if (!world.all_of<core::MaterialAssetComponent>(entity)) {
                core::MaterialAssetComponent material;
                material.inlineMaterial.albedoUri = authored.albedoUri;
                material.inlineMaterial.baseColor = authored.baseColor;
                material.inlineMaterial.roughness = authored.roughness;
                material.inlineMaterial.metallic  = authored.metallic;

                world.emplace<core::MaterialAssetComponent>(entity, std::move(material));
            }
        }

        // Tested separately from the mesh above because a material does not
        // require one: a light or a decal may carry a material, and an entity
        // that does should still have its maps streamed in.
        if (materials) {
            if (const auto* material = world.try_get<core::MaterialAssetComponent>(entity)) {
                materials->requestTextures(*material);
            }
        }
    }

    void EditorScene::requestReferencedAssets() {
        if (!assets) return;

        // The entity list is taken first rather than walked in place:
        // refreshAssetsFor() emplaces components, and adding to a storage that a
        // view is iterating is what invalidates the iterator underneath it.
        std::vector<entt::entity> entities;
        for (const entt::entity entity : world.view<entt::entity>()) {
            entities.push_back(entity);
        }

        for (const entt::entity entity : entities) {
            refreshAssetsFor(entity);
        }
    }

    // ==========================================================================
    // FILES
    // ==========================================================================
    bool EditorScene::saveToFile(const std::string& path) {
        const std::string name = std::filesystem::path(path).stem().string();

        // Before the serialise, so out-of-registry state -- the terrain canvas's
        // sculpt layer -- is folded into the context the serialiser reads.
        if (preSave) preSave(world);

        if (!core::SceneSerializer::saveToFile(world, path, name)) {
            return false;
        }

        scenePath = path;
        dirty = false;
        return true;
    }

    bool EditorScene::loadFromFile(const std::string& path) {
        if (!core::SceneSerializer::loadFromFile(world, path)) {
            return false;
        }

        // The registry was replaced wholesale, so any handle held from before it
        // now names a different entity -- or none.
        selected = entt::null;

        requestReferencedAssets();

        scenePath = path;
        dirty = false;
        return true;
    }

    // ==========================================================================
    // PLAY MODE SNAPSHOT
    //
    // The scene's own serialiser is reused rather than a bespoke transform cache,
    // and that is worth the JSON round trip: it guarantees that whatever Play can
    // change, Stop can restore. A hand-rolled snapshot of "just the transforms"
    // silently stops covering the case the day a component is added -- and the
    // scenes an editor holds are kilobytes, so the cost is not measurable next to
    // a frame.
    //
    // The price of reusing it is that restoring calls registry.clear() and builds
    // every entity again, so the selection cannot be carried across as a handle:
    // an entt::entity is a registry slot plus a recycle counter, and after the
    // rebuild the same numeric handle names a different object -- or, if the
    // scene shrank, no object at all. Silently reselecting whatever now sits in
    // that slot is worse than losing the selection, because the gizmo would then
    // be attached to something the user never picked.
    //
    // Hence the UUID: minted at create time, written into the snapshot JSON,
    // read back out, and looked up afterwards. It is the only thing about an
    // entity that survives its own destruction and recreation.
    // ==========================================================================
    void EditorScene::captureSnapshot() {
        snapshot = core::SceneSerializer::toJson(world, "PlayModeSnapshot");
        snapshotSelectionUuid = uuidOf(selected);
    }

    void EditorScene::restoreSnapshot() {
        if (snapshot.empty()) return;

        if (!core::SceneSerializer::fromJson(world, snapshot)) {
            LOG_ERROR("[Editor] Could not restore the pre-Play scene state.");
            return;
        }

        requestReferencedAssets();

        // findByUUID returns entt::null when the entity is gone, which is the
        // correct outcome and needs no branch: nothing was selected, rather than
        // something arbitrary was.
        selected = findByUUID(snapshotSelectionUuid);

        snapshotSelectionUuid = 0;
        snapshot.clear();
    }

    // ==========================================================================
    // QUERIES
    // ==========================================================================
    bool EditorScene::boundingSphere(entt::entity entity, XMFLOAT3& outCenter, float& outRadius) const {
        if (!world.valid(entity)) return false;

        const auto* tf = world.try_get<core::transform>(entity);
        if (!tf) return false;

        // Local-space extents: the mesh's AABB when geometry has arrived, and a
        // unit box otherwise, so an entity still streaming can still be framed.
        XMFLOAT3 localMin{ -0.5f, -0.5f, -0.5f };
        XMFLOAT3 localMax{  0.5f,  0.5f,  0.5f };

        if (const auto* mesh = world.try_get<core::MeshComponent>(entity)) {
            if (mesh->indexCount != 0) {
                localMin = mesh->aabbMin;
                localMax = mesh->aabbMax;
            }
        }

        // A rock has no mesh to measure, so its extents come from the field it
        // writes. This is the same reach compute::svo::rockWorldBounds() uses --
        // the noise pushes the surface past `radius`, and framing on `radius`
        // alone puts the camera inside a large rock's ridges.
        if (const auto* rock = world.try_get<core::VoxelRockComponent>(entity)) {
            const float reach = std::abs(rock->radius) * (1.0f + std::abs(rock->ridgeAmplitude))
                              + std::abs(rock->warpStrength);
            localMin = { -reach, -reach, -reach };
            localMax = {  reach,  reach,  reach };
        }

        const XMVECTOR minVec = XMLoadFloat3(&localMin);
        const XMVECTOR maxVec = XMLoadFloat3(&localMax);

        const XMVECTOR localCenter = XMVectorScale(XMVectorAdd(minVec, maxVec), 0.5f);
        const XMVECTOR localExtent = XMVectorScale(XMVectorSubtract(maxVec, minVec), 0.5f);

        const XMMATRIX model = tf->getMatrix();
        XMStoreFloat3(&outCenter, XMVector3TransformCoord(localCenter, model));

        // The radius is scaled by the largest axis scale rather than transformed
        // as a vector: a bounding sphere has no orientation, and taking the max
        // keeps it enclosing under any rotation.
        const XMFLOAT3& scale = tf->scale;
        const float maxScale = (std::max)((std::max)(std::abs(scale.x), std::abs(scale.y)), std::abs(scale.z));

        outRadius = XMVectorGetX(XMVector3Length(localExtent)) * maxScale;
        if (!(outRadius > 0.0f)) outRadius = 0.5f;

        return true;
    }

    std::string EditorScene::displayName(entt::entity entity) const {
        if (const auto* name = world.try_get<core::NameComponent>(entity)) {
            if (!name->name.empty()) return name->name;
        }
        return "Entity " + std::to_string(static_cast<uint32_t>(entt::to_entity(entity)));
    }
}
