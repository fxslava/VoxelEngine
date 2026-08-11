#include "editor/editorScene.h"

#include "assets/assetManager.h"
#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"

#include <filesystem>

using namespace DirectX;

namespace editor {

    void EditorScene::initialize(core::AssetManager* assetManager) {
        assets = assetManager;
    }

    // ==========================================================================
    // EDITING
    // ==========================================================================
    entt::entity EditorScene::createEmpty(const std::string& displayName, const XMFLOAT3& position) {
        const entt::entity entity = world.create();

        world.emplace<core::NameComponent>(entity, core::NameComponent{ displayName });

        core::transform tf;
        tf.position = position;
        tf.currentMatrix  = tf.getMatrix();
        tf.previousMatrix = tf.currentMatrix;
        world.emplace<core::transform>(entity, tf);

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

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::duplicate(entt::entity source) {
        if (!world.valid(source)) return entt::null;

        const entt::entity copy = world.create();

        if (const auto* name = world.try_get<core::NameComponent>(source)) {
            world.emplace<core::NameComponent>(copy, core::NameComponent{ name->name + " Copy" });
        }
        if (const auto* tf = world.try_get<core::transform>(source)) {
            world.emplace<core::transform>(copy, *tf);
        }
        if (const auto* authored = world.try_get<core::MeshAssetComponent>(source)) {
            world.emplace<core::MeshAssetComponent>(copy, *authored);
        }
        if (const auto* body = world.try_get<core::RigidBodyComponent>(source)) {
            world.emplace<core::RigidBodyComponent>(copy, *body);
        }
        if (const auto* light = world.try_get<core::PointLightComponent>(source)) {
            world.emplace<core::PointLightComponent>(copy, *light);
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
        selected = entt::null;
        scenePath.clear();
        dirty = false;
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

    void EditorScene::requestReferencedAssets() {
        if (!assets) return;

        for (const entt::entity entity : world.view<core::MeshAssetComponent>()) {
            const auto& authored = world.get<core::MeshAssetComponent>(entity);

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
        }
    }

    // ==========================================================================
    // FILES
    // ==========================================================================
    bool EditorScene::saveToFile(const std::string& path) {
        const std::string name = std::filesystem::path(path).stem().string();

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
    // ==========================================================================
    void EditorScene::captureSnapshot() {
        snapshot = core::SceneSerializer::toJson(world, "PlayModeSnapshot");
    }

    void EditorScene::restoreSnapshot() {
        if (snapshot.empty()) return;

        if (!core::SceneSerializer::fromJson(world, snapshot)) {
            LOG_ERROR("[Editor] Could not restore the pre-Play scene state.");
            return;
        }

        selected = entt::null;
        requestReferencedAssets();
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
