#include "editor/editorScene.h"
#include "editor/sceneEdits.h"

#include "compute/svo/csgTree.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/density.h"
#include <chrono>
#endif

#include "assets/assetManager.h"
#include "assets/gltfMaterialImport.h"
#include "assets/materialLibrary.h"
#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <algorithm>
#include <filesystem>
#include <unordered_set>
#include <vector>

using namespace DirectX;

namespace editor {
    EditorScene::EditorScene()
        : csgTreeState(std::make_unique<compute::svo::CsgTree>()) {}

    EditorScene::~EditorScene() = default;

    void EditorScene::refreshCsgTree() const {
        const auto settings = core::SceneSerializer::voxelSettingsOf(world);
        csgTreeState->rebuild(world, compute::svo::csgContextFromSettings(settings));
    }

    void EditorScene::initialize(core::AssetManager* assetManager, core::MaterialLibrary* materialLibrary) {
        if (!editsOf(world)) world.ctx().insert_or_assign(openEdits());
        assets = assetManager;
        materials = materialLibrary;
    }

    entt::entity EditorScene::createEmpty(const std::string& displayName, const XMFLOAT3& position) {
        const entt::entity entity = world.create();

        world.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ core::makeUUID() });

        world.emplace<core::NameComponent>(entity, core::NameComponent{ displayName });

        core::transform tf;
        tf.position = position;
        tf.currentMatrix  = tf.getMatrix();
        tf.previousMatrix = tf.currentMatrix;
        world.emplace<core::transform>(entity, tf);

        markDirty();
        return entity;
    }

    entt::entity EditorScene::instantiateRock(const std::string& displayName,
                                              const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        core::VoxelRockComponent rock;
        rock.seed = static_cast<uint32_t>(world.get<core::UUIDComponent>(entity).value);

        world.emplace<core::VoxelRockComponent>(entity, rock);

        markDirty();
        return entity;
    }

    entt::entity EditorScene::instantiateSphere(const std::string& displayName,
                                                const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        world.emplace<core::VoxelSphereComponent>(entity, core::VoxelSphereComponent{});

        markDirty();
        return entity;
    }

    entt::entity EditorScene::instantiateCave(const std::string& displayName,
                                              const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        world.emplace<core::VoxelCaveComponent>(entity, core::VoxelCaveComponent{});

        markDirty();
        return entity;
    }

    entt::entity EditorScene::instantiateCsgOperator(core::VoxelBlendMode op,
                                                     const std::string& displayName,
                                                     const XMFLOAT3& position) {
#ifdef VOXEL_DX12_ONLY
        if (!canAddNodes(1, false)) return entt::null;
#endif
        const entt::entity entity = createEmpty(displayName, position);

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        core::VoxelOperatorComponent combiner;
        combiner.op = op;

        if (core::voxelBlendModeIsSmooth(op)) combiner.blendRadius = 2.0f;

        world.emplace<core::VoxelOperatorComponent>(entity, combiner);

        markDirty();
        return entity;
    }

    entt::entity EditorScene::instantiateProceduralLayer(core::VoxelBlendMode blend,
                                                         const std::string& displayName,
                                                         uint64_t content) {
#ifdef VOXEL_DX12_ONLY
        if (!canAddNodes(1, false)) return entt::null;
#endif
        const entt::entity entity = createEmpty(displayName, { 0.0f, 0.0f, 0.0f });

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        core::ProceduralLayerComponent layer;
        layer.blendMode = blend;
        layer.content   = content;

        if (core::voxelBlendModeIsSmooth(blend)) layer.blendRadius = 2.0f;

        world.emplace<core::ProceduralLayerComponent>(entity, layer);

        markDirty();
        return entity;
    }

    entt::entity EditorScene::wrapInProceduralLayer(entt::entity node) {
        if (!world.valid(node) || !world.all_of<core::VoxelNodeComponent>(node)) {
            return entt::null;
        }

        const uint64_t nodeUuid = uuidOf(node);
        if (nodeUuid == 0) return entt::null;

        return instantiateProceduralLayer(core::VoxelBlendMode::Union,
                                          "Layer: " + displayName(node), nodeUuid);
    }

    entt::entity EditorScene::instantiateCsgPrimitive(core::VoxelPrimitiveKind kind,
                                                      const std::string& displayName,
                                                      const XMFLOAT3& position) {
#ifdef VOXEL_DX12_ONLY
        if (!canAddNodes(1, true)) return entt::null;
#endif
        const entt::entity entity = createEmpty(displayName, position);

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});
        world.emplace<core::VoxelPrimitiveComponent>(entity, core::VoxelPrimitiveComponent{ kind });

        switch (kind) {
        case core::VoxelPrimitiveKind::Sphere:
            world.emplace<core::VoxelSphereComponent>(entity, core::VoxelSphereComponent{});
            break;

        case core::VoxelPrimitiveKind::Rock: {
            core::VoxelRockComponent rock;
            rock.seed = static_cast<uint32_t>(world.get<core::UUIDComponent>(entity).value);
            world.emplace<core::VoxelRockComponent>(entity, rock);
            break;
        }

        case core::VoxelPrimitiveKind::Box:
            world.emplace<core::VoxelBoxComponent>(entity, core::VoxelBoxComponent{});
            break;

        case core::VoxelPrimitiveKind::Cylinder:
            world.emplace<core::VoxelCylinderComponent>(entity, core::VoxelCylinderComponent{});
            break;

        case core::VoxelPrimitiveKind::Capsule:
            world.emplace<core::VoxelCapsuleComponent>(entity, core::VoxelCapsuleComponent{});
            break;

        case core::VoxelPrimitiveKind::Count:
        default:
            break;
        }

        markDirty();
        return entity;
    }

    entt::entity EditorScene::terrainCanvasNode() const {
        const auto view = world.view<core::VoxelLayerComponent, core::VoxelNodeComponent>();
        for (const entt::entity entity : view) {
            if (view.get<core::VoxelLayerComponent>(entity).source == core::VoxelLayerSource::Canvas) {
                return entity;
            }
        }
        return entt::null;
    }

    entt::entity EditorScene::ensureTerrainCanvasNode() {
        if (const entt::entity existing = terrainCanvasNode(); existing != entt::null) {
            return existing;
        }

        const entt::entity entity = createEmpty("Terrain Canvas", { 0.0f, 0.0f, 0.0f });

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        core::VoxelLayerComponent layer;
        layer.source = core::VoxelLayerSource::Canvas;
        world.emplace<core::VoxelLayerComponent>(entity, layer);

        markDirty();
        return entity;
    }

    entt::entity EditorScene::instantiateMesh(const std::string& meshUri,
                                              const std::string& displayName,
                                              const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        core::MeshAssetComponent authored;
        authored.meshUri = meshUri;
        world.emplace<core::MeshAssetComponent>(entity, std::move(authored));

        core::MaterialAssetComponent material;

        if (core::isGltfUri(meshUri)) {
            core::importGltfMaterial(meshUri, material.inlineMaterial);
        }

        world.emplace<core::MaterialAssetComponent>(entity, std::move(material));

        core::MeshComponent mesh{};
        mesh.indexCount = 0;
        mesh.pipeline = core::RenderPipeline::ClassicIA;
        world.emplace<core::MeshComponent>(entity, mesh);

        world.emplace<core::RigidBodyComponent>(entity, core::RigidBodyComponent{});

        if (assets) {
            assets->loadMeshAsync(meshUri);
        }

        if (materials) {
            materials->requestTextures(world.get<core::MaterialAssetComponent>(entity));
        }

        markDirty();
        return entity;
    }

    entt::entity EditorScene::duplicate(entt::entity source) {
        if (!world.valid(source)) return entt::null;
#ifdef VOXEL_DX12_ONLY
        if (world.all_of<core::VoxelNodeComponent>(source)
            && !canAddNodes(1, world.all_of<core::VoxelPrimitiveComponent>(source))) {
            message = "Cannot duplicate. The DX12 CSG program is full.";
            return entt::null;
        }
#endif

        const entt::entity copy = world.create();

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

        if (const auto* material = world.try_get<core::MaterialAssetComponent>(source)) {
            world.emplace<core::MaterialAssetComponent>(copy, *material);
        }
        if (const auto* body = world.try_get<core::RigidBodyComponent>(source)) {
            world.emplace<core::RigidBodyComponent>(copy, *body);
        }
        if (const auto* light = world.try_get<core::PointLightComponent>(source)) {
            world.emplace<core::PointLightComponent>(copy, *light);
        }

        if (const auto* rock = world.try_get<core::VoxelRockComponent>(source)) {
            world.emplace<core::VoxelRockComponent>(copy, *rock);
        }

        if (const auto* sphere = world.try_get<core::VoxelSphereComponent>(source)) {
            world.emplace<core::VoxelSphereComponent>(copy, *sphere);
        }

        if (const auto* mesh = world.try_get<core::MeshComponent>(source)) {
            world.emplace<core::MeshComponent>(copy, *mesh);
        }

        if (const auto* node = world.try_get<core::VoxelNodeComponent>(source)) {
            world.emplace<core::VoxelNodeComponent>(copy, *node);
        }
        if (const auto* primitive = world.try_get<core::VoxelPrimitiveComponent>(source)) {
            world.emplace<core::VoxelPrimitiveComponent>(copy, *primitive);
        }

        if (const auto* op = world.try_get<core::VoxelOperatorComponent>(source)) {
            core::VoxelOperatorComponent combiner = *op;
            combiner.operandA = 0;
            combiner.operandB = 0;
            world.emplace<core::VoxelOperatorComponent>(copy, combiner);
        }

        if (const auto* layer = world.try_get<core::ProceduralLayerComponent>(source)) {
            core::ProceduralLayerComponent copied = *layer;
            copied.content = 0;
            world.emplace<core::ProceduralLayerComponent>(copy, copied);
        }

        if (const auto* cave = world.try_get<core::VoxelCaveComponent>(source)) {
            world.emplace<core::VoxelCaveComponent>(copy, *cave);
        }
        if (const auto* box = world.try_get<core::VoxelBoxComponent>(source)) {
            world.emplace<core::VoxelBoxComponent>(copy, *box);
        }
        if (const auto* cylinder = world.try_get<core::VoxelCylinderComponent>(source)) {
            world.emplace<core::VoxelCylinderComponent>(copy, *cylinder);
        }
        if (const auto* capsule = world.try_get<core::VoxelCapsuleComponent>(source)) {
            world.emplace<core::VoxelCapsuleComponent>(copy, *capsule);
        }

        markDirty();
        return copy;
    }

    void EditorScene::destroyEntity(entt::entity entity) {
        if (!world.valid(entity)) return;

        if (selected == entity) {
            selected = entt::null;
        }
        world.destroy(entity);
        markDirty();
    }

    EditorScene::CsgDeletion EditorScene::planCsgDeletion(entt::entity root) const {
        CsgDeletion plan;
        if (!world.valid(root)) return plan;

        if (!world.all_of<core::VoxelNodeComponent>(root)) {
            plan.entities.push_back(root);
            return plan;
        }

        entt::entity start  = root;
        entt::entity holder = csgSlotHolderOf(uuidOf(root));

        if (holder != entt::null && world.all_of<core::ProceduralLayerComponent>(holder)) {
            start  = holder;
            holder = csgSlotHolderOf(uuidOf(holder));
        }

        std::vector<entt::entity> stack{ start };
        std::unordered_set<uint64_t> seen;

        while (!stack.empty()) {
            const entt::entity entity = stack.back();
            stack.pop_back();

            const uint64_t uuid = uuidOf(entity);
            if (uuid != 0 && !seen.insert(uuid).second) continue;

            plan.entities.push_back(entity);

            uint64_t slots[2] = { 0, 0 };
            if (const auto* op = world.try_get<core::VoxelOperatorComponent>(entity)) {
                slots[0] = op->operandA;
                slots[1] = op->operandB;
            } else if (const auto* layer = world.try_get<core::ProceduralLayerComponent>(entity)) {
                slots[0] = layer->content;
            }

            for (const uint64_t child : slots) {
                if (child == 0 || child == uuid) continue;

                const entt::entity childEntity = findByUUID(child);
                if (childEntity != entt::null) stack.push_back(childEntity);
            }
        }

        std::reverse(plan.entities.begin(), plan.entities.end());

        if (holder != entt::null && seen.find(uuidOf(holder)) == seen.end()) {
            plan.slotHolder = holder;
        }
        return plan;
    }

    entt::entity EditorScene::csgSlotHolderOf(uint64_t uuid) const {
        if (uuid == 0) return entt::null;

        const auto operators = world.view<const core::VoxelOperatorComponent, const core::UUIDComponent>();
        for (const entt::entity entity : operators) {
            const auto& op = operators.get<const core::VoxelOperatorComponent>(entity);
            if (op.operandA == uuid || op.operandB == uuid) return entity;
        }

        const auto layers = world.view<const core::ProceduralLayerComponent, const core::UUIDComponent>();
        for (const entt::entity entity : layers) {
            if (layers.get<const core::ProceduralLayerComponent>(entity).content == uuid) return entity;
        }
        return entt::null;
    }

    void EditorScene::destroyEntityTree(entt::entity root) {
        const CsgDeletion plan = planCsgDeletion(root);
        if (plan.entities.empty()) return;

        if (plan.slotHolder != entt::null) {
            clearCsgSlotsNaming(plan.slotHolder, plan.entities);
        }

        for (const entt::entity entity : plan.entities) destroyEntity(entity);
    }

    void EditorScene::clearCsgSlotsNaming(entt::entity holder,
                                          const std::vector<entt::entity>& removed) {
        if (!world.valid(holder)) return;

        const auto names = [&](uint64_t slot) {
            if (slot == 0) return false;
            for (const entt::entity entity : removed) {
                if (uuidOf(entity) == slot) return true;
            }
            return false;
        };

        if (auto* op = world.try_get<core::VoxelOperatorComponent>(holder)) {
            if (names(op->operandA)) op->operandA = 0;
            if (names(op->operandB)) op->operandB = 0;
        }
        if (auto* layer = world.try_get<core::ProceduralLayerComponent>(holder)) {
            if (names(layer->content)) layer->content = 0;
        }
        markDirty();
    }

    void EditorScene::clear() {
        ++editSerial;
        message.clear();
        world.clear();
        world.ctx().insert_or_assign(openEdits());

        core::SceneSerializer::setVoxelSettings(world, core::GlobalVoxelSettings{});

        selected = entt::null;
        scenePath.clear();
        dirty = false;
    }

    uint64_t EditorScene::uuidOf(entt::entity entity) const {
        if (!world.valid(entity)) return 0;

        const auto* uuid = world.try_get<core::UUIDComponent>(entity);
        return uuid ? uuid->value : 0;
    }

    entt::entity EditorScene::findByUUID(uint64_t uuid) const {
        if (uuid == 0) return entt::null;

        for (const entt::entity entity : world.view<const core::UUIDComponent>()) {
            if (world.get<const core::UUIDComponent>(entity).value == uuid) {
                return entity;
            }
        }
        return entt::null;
    }

    void EditorScene::resolveAssets() {
        if (!assets) return;

        for (const entt::entity entity : world.view<core::MeshAssetComponent, core::MeshComponent>()) {
            auto& mesh = world.get<core::MeshComponent>(entity);
            if (mesh.indexCount != 0) continue;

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

            if (!world.all_of<core::MeshComponent>(entity)) {
                core::MeshComponent mesh{};
                mesh.indexCount = 0;
                mesh.pipeline = core::RenderPipeline::ClassicIA;
                world.emplace<core::MeshComponent>(entity, mesh);
            }

            if (!world.all_of<core::MaterialAssetComponent>(entity)) {
                core::MaterialAssetComponent material;
                material.inlineMaterial.albedoUri = authored.albedoUri;
                material.inlineMaterial.baseColor = authored.baseColor;
                material.inlineMaterial.roughness = authored.roughness;
                material.inlineMaterial.metallic  = authored.metallic;

                world.emplace<core::MaterialAssetComponent>(entity, std::move(material));
            }
        }

        if (materials) {
            if (const auto* material = world.try_get<core::MaterialAssetComponent>(entity)) {
                materials->requestTextures(*material);
            }
        }
    }

    void EditorScene::requestReferencedAssets() {
        if (!assets) return;

        std::vector<entt::entity> entities;
        for (const entt::entity entity : world.view<entt::entity>()) {
            entities.push_back(entity);
        }

        for (const entt::entity entity : entities) {
            refreshAssetsFor(entity);
        }
    }

    bool EditorScene::saveToFile(const std::string& path) {
        const std::string name = std::filesystem::path(path).stem().string();

        if (prepareEdits && !prepareEdits()) {
            message = "Finish pending brush work before saving.";
            return false;
        }
        if (preSave) preSave(world);
        if (!saveEdits(editsOf(world), path)) {
            message = "Failed to persist voxel edits. The working journal was retained.";
            return false;
        }

        if (!core::SceneSerializer::saveToFile(world, path, name)) {
            return false;
        }

        scenePath = path;
        dirty = false;

        if (postSave) postSave(world, path);
        return true;
    }

    bool EditorScene::canAddNodes(unsigned count, bool primitive) const {
#ifdef VOXEL_DX12_ONLY
        return world.view<const core::VoxelNodeComponent>().size() + count <= dxcompute::Density::MaxNodes
            && (!primitive || world.view<const core::VoxelPrimitiveComponent>().size() < dxcompute::Density::MaxPrimitives);
#else
        (void)count;
        (void)primitive;
        return true;
#endif
    }

#ifdef VOXEL_DX12_ONLY
    EditorScene::FileResult EditorScene::readProcedural(const std::string& path) {
        auto candidate = std::make_unique<entt::registry>();
        std::string reason;
        try {
            if (!core::SceneSerializer::loadFromFile(*candidate, path)) {
                reason = "Cannot read the scene file.";
            } else {
                reason = dxcompute::Density::unsupportedReason(*candidate);
            }
        } catch (const std::exception& e) {
            reason = e.what();
        }
        if (!reason.empty()) {
            LOG_ERROR("[Editor] Cannot open '{}'. {}", path, reason);
            return {path, reason, nullptr};
        }
        auto edits = openEdits(path);
        if (!edits) return {path, "Failed to open the voxel edit journal.", nullptr};
        candidate->ctx().insert_or_assign(std::move(edits));
        return {path, {}, std::move(candidate)};
    }

    void EditorScene::beginOpen(const std::string& path) {
        if (fileBusy()) return;
        message.clear();
        fileSerial = editSerial;
        fileTask = std::async(std::launch::async, readProcedural, path);
    }

    void EditorScene::beginSave(const std::string& path) {
        if (fileBusy()) return;
        message = dxcompute::Density::unsupportedReason(world);
        if (!message.empty()) return;
        fileSerial = editSerial;
        if (prepareEdits && !prepareEdits()) {
            message = "Finish pending brush work before saving.";
            return;
        }
        auto json = core::SceneSerializer::toJson(world, std::filesystem::path(path).stem().string());
        fileTask = std::async(std::launch::async, [path, json = std::move(json), edits = editsOf(world)] {
            FileResult result{path, {}, nullptr};
            if (!saveEdits(edits, path) || !core::SceneSerializer::writeJsonFile(path, json)) {
                result.error = "Could not save " + path;
            }
            return result;
        });
    }

    bool EditorScene::pollFileTask() {
        using namespace std::chrono_literals;
        if (!fileBusy() || fileTask.wait_for(0ms) != std::future_status::ready) return false;
        try {
            FileResult result = fileTask.get();
            if (!result.error.empty()) {
                message = std::move(result.error);
            } else if (result.loaded) {
                if (fileSerial != editSerial) {
                    message = "Open cancelled because the current scene changed during loading.";
                    return false;
                }
                world = std::move(*result.loaded);
                finishLoad(result.path);
                return true;
            } else {
                scenePath = result.path;
                if (fileSerial == editSerial) dirty = false;
            }
        } catch (const std::exception& e) {
            message = e.what();
        }
        return false;
    }
#endif

    bool EditorScene::loadFromFile(const std::string& path) {
#ifdef VOXEL_DX12_ONLY
        auto result = readProcedural(path);
        if (!result.loaded) {
            message = std::move(result.error);
            return false;
        }
        world = std::move(*result.loaded);
#else
        auto edits = openEdits(path);
        if (!edits || !core::SceneSerializer::loadFromFile(world, path)) return false;
        world.ctx().insert_or_assign(std::move(edits));
#endif
        finishLoad(path);
        return true;
    }

    void EditorScene::finishLoad(const std::string& path) {
        ++editSerial;
        message.clear();
        selected = entt::null;

        requestReferencedAssets();

        scenePath = path;
        dirty = false;

        if (postLoad) postLoad(world, path);
    }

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

        selected = findByUUID(snapshotSelectionUuid);

        snapshotSelectionUuid = 0;
        snapshot.clear();
    }

    bool EditorScene::boundingSphere(entt::entity entity, XMFLOAT3& outCenter, float& outRadius) const {
        if (!world.valid(entity)) return false;

        // A CSG transform is relative to its parent. Frame the resolved subtree,
        // including a cutter's own shape when the selected node is subtractive.
        if (world.all_of<core::VoxelNodeComponent>(entity)) {
            refreshCsgTree();
            const auto bounds = csgTree().solidBounds(uuidOf(entity));
            if (!bounds.isEmpty()) {
                XMStoreFloat3(&outCenter, XMVectorLerp(XMLoadFloat3(&bounds.min), XMLoadFloat3(&bounds.max), 0.5f));
                outRadius = (std::max)(0.5f, 0.5f * compute::svo::boundsDiagonal(bounds));
                return true;
            }
        }

        const auto* tf = world.try_get<core::transform>(entity);
        if (!tf) return false;

        XMFLOAT3 localMin{ -0.5f, -0.5f, -0.5f };
        XMFLOAT3 localMax{  0.5f,  0.5f,  0.5f };

        if (const auto* mesh = world.try_get<core::MeshComponent>(entity)) {
            if (mesh->indexCount != 0) {
                localMin = mesh->aabbMin;
                localMax = mesh->aabbMax;
            }
        }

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
