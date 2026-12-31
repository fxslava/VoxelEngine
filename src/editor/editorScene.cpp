#include "core/fields.h"
#include "core/geologyFields.h"
#include "scene/maskBinding.h"
#include "core/assetInput.h"
#include "editor/editorScene.h"
#include "geometry/library.h"
#include "scene/sceneSnapshot.h"
#include "editor/materialRecipe.h"
#include "material/proceduralAssetIO.h"
#include "material/terrainColor.h"
#include "material/surfaceBand.h"
#include "material/vegetation.h"
#include "editor/sceneEdits.h"

#include "compute/svo/csgTree.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/density.h"
#include "rhi/dxHelper.h"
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
#include <array>
#include <chrono>
#include <io.h>
#include <windows.h>
#include <filesystem>
#include <unordered_set>
#include <vector>

using namespace DirectX;

namespace editor {
    EditorScene::EditorScene()
        : csgTreeState(std::make_unique<compute::svo::CsgTree>()) {}

    EditorScene::~EditorScene() { finishFileTask(); }

    void EditorScene::refreshCsgTree() const {
        const auto settings = core::SceneSerializer::voxelSettingsOf(world);
        csgTreeState->rebuild(world, compute::svo::csgContextFromSettings(settings));
    }

    void EditorScene::initialize(core::AssetManager* assetManager, core::MaterialLibrary* materialLibrary) {
        if (!editsOf(world)) world.ctx().insert_or_assign(openEdits());
        if (!bindEditGrid(editsOf(world), core::SceneSerializer::voxelSettingsOf(world)))
            message = "Cannot initialize the edit journal for this grid.";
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

        case core::VoxelPrimitiveKind::Cone:
        case core::VoxelPrimitiveKind::TruncatedCone: {
            auto& cone = world.emplace<core::VoxelConeComponent>(entity);
            if (kind == core::VoxelPrimitiveKind::TruncatedCone) cone.upperRadius = 2.0f;
            break;
        }

        case core::VoxelPrimitiveKind::Spline:
            world.emplace<core::VoxelSplineComponent>(entity);
            break;

        case core::VoxelPrimitiveKind::Torus:
            world.emplace<core::VoxelTorusComponent>(entity);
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
            const auto* library = world.ctx().find<geometry::Library>();
            if (auto asset = library ? library->resolve(meshUri) : nullptr) assets->registerGeometry(*asset);
            else assets->loadMeshAsync(meshUri);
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

        if (const auto* solid = world.try_get<core::VoxelMeshComponent>(source))
            world.emplace<core::VoxelMeshComponent>(copy, *solid);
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
        if (const auto* cone = world.try_get<core::VoxelConeComponent>(source)) {
            world.emplace<core::VoxelConeComponent>(copy, *cone);
        }
        if (const auto* spline = world.try_get<core::VoxelSplineComponent>(source)) {
            world.emplace<core::VoxelSplineComponent>(copy, *spline);
        }
        if (const auto* torus = world.try_get<core::VoxelTorusComponent>(source)) {
            world.emplace<core::VoxelTorusComponent>(copy, *torus);
        }
        if (const auto* capsule = world.try_get<core::VoxelCapsuleComponent>(source)) {
            world.emplace<core::VoxelCapsuleComponent>(copy, *capsule);
        }

        markDirty();
        return copy;
    }

    void EditorScene::select(entt::entity entity, bool toggle) {
        if (!toggle) clearSelection();
        if (!world.valid(entity)) return;
        if (toggle && isSelected(entity)) selectionSet.erase(std::remove(selectionSet.begin(),selectionSet.end(),entity),selectionSet.end());
        else selectionSet.push_back(entity);
        selected = selectionSet.empty() ? entt::null : selectionSet.back();
    }

    bool EditorScene::isSelected(entt::entity entity) const {
        return world.valid(entity) && std::find(selectionSet.begin(),selectionSet.end(),entity)!=selectionSet.end();
    }

    std::vector<uint64_t> EditorScene::selectedIds() const {
        std::vector<uint64_t> result;
        for (auto e:selectionSet) if (world.valid(e) && uuidOf(e)) result.push_back(uuidOf(e));
        return result;
    }

    bool EditorScene::locked(entt::entity entity) const {
        if (!world.valid(entity)) return false;
        for (int depth=0;depth<core::kMaxCsgDepth;++depth) {
            auto* c=world.try_get<core::VoxelNodeComponent>(entity);
            if (!c || c->locked) return c!=nullptr;
            const auto* parent=csgTree().find(csgTree().parentOf(uuidOf(entity)));
            if (!parent || !world.valid(parent->entity)) return false;
            entity=parent->entity;
        }
        return true;
    }

    std::vector<uint64_t> EditorScene::selectedLayers() const {
        std::vector<uint64_t> result;
        const auto& tree=csgTree();
        for (auto id:tree.layerStack()) {
            const auto* layer=tree.find(id);
            if (!layer || layer->isLayer) continue;
            bool picked=false;
            for (auto p=layer;p;p=tree.find(p->parent)) picked |= isSelected(p->entity);
            if (!picked && layer->isProceduralLayer) {
                auto* content=tree.find(layer->layerContent);
                picked=content && isSelected(content->entity);
            }
            if (picked) result.push_back(id);
        }
        return result;
    }

    void EditorScene::destroyEntity(entt::entity entity) {
        if (!world.valid(entity)) return;

        selectionSet.erase(std::remove(selectionSet.begin(),selectionSet.end(),entity),selectionSet.end());
        if (selected == entity) selected = selectionSet.empty() ? entt::null : selectionSet.back();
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
            if (const auto* n=world.try_get<core::VoxelNodeComponent>(entity); n && n->group)
                for (auto child:world.view<core::VoxelNodeComponent>())
                    if (world.get<core::VoxelNodeComponent>(child).parentGroup==uuid) stack.push_back(child);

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
        if (fileBusy() || core::fields::painter().active() || (prepareEdits && !prepareEdits())) {
            message = "Finish pending file or brush work before creating a scene.";
            return;
        }
        ++editSerial;
        message.clear();
        world = entt::registry{};
        core::masks::activate(nullptr);
        core::fields::painter().clear();
        core::fields::library()={};
        core::fields::overlay()={};
        world.ctx().insert_or_assign(openEdits());

        core::SceneSerializer::setVoxelSettings(world, core::GlobalVoxelSettings{});
        if (!bindEditGrid(editsOf(world), core::SceneSerializer::voxelSettingsOf(world)))
            message = "Cannot initialize the edit journal for this grid.";

        clearSelection();
        scenePath.clear();
        material::load({});
        isolith::materials::replaceDocument(isolith::materials::migrate());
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
                const auto* library = world.ctx().find<geometry::Library>();
                if (auto asset = library ? library->resolve(authored.meshUri) : nullptr) assets->registerGeometry(*asset);
                else assets->loadMeshAsync(authored.meshUri);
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

    namespace {
        namespace fs = std::filesystem;
        using Json = nlohmann::json;

        // Only this generation is writable. Existing generations may still be
        // open in other sessions or referenced by an older reader of the JSON.
        struct SceneTransaction {
            fs::path directory, temp;
            bool ownsDirectory = false;
            ~SceneTransaction() {
                std::error_code ec;
                if (!temp.empty()) fs::remove(temp, ec);
                if (ownsDirectory) fs::remove_all(directory, ec);
            }
        };

        bool syncFile(const fs::path& file) {
            FILE* handle = nullptr;
            if (_wfopen_s(&handle, file.c_str(), L"rb+") || !handle) return false;
            const bool ok = _commit(_fileno(handle)) == 0;
            return std::fclose(handle) == 0 && ok;
        }

        bool measure(const fs::path& file, Json& result, const std::atomic<bool>& cancel) {
            std::ifstream input(file, std::ios::binary);
            if (!input) return false;
            std::array<char, 65536> block;
            uint64_t bytes = 0, hash = 14695981039346656037ull;
            while (input) {
                if (cancel.load()) return false;
                input.read(block.data(), block.size());
                const auto n = input.gcount();
                bytes += n;
                for (std::streamsize i = 0; i < n; ++i)
                    hash = (hash ^ uint8_t(block[size_t(i)])) * 1099511628211ull;
            }
            if (!input.eof() || input.bad() || !bytes) return false;
            result = Json{{"bytes", bytes}, {"checksum", core::uuidToString(hash)}};
            return true;
        }

        // Derive the file set from authored nodes, never from untrusted filenames.
        std::vector<std::string> layerNames(const entt::registry& scene) {
            std::vector<std::string> names;
            auto view = scene.view<const core::VoxelLayerComponent>();
            for (auto entity : view) {
                if (view.get<const core::VoxelLayerComponent>(entity).source == core::VoxelLayerSource::Canvas)
                    continue;
                const auto* id = scene.try_get<core::UUIDComponent>(entity);
                if (!id || !id->value) throw std::runtime_error("A stored layer has no identity.");
                names.push_back(core::uuidToString(id->value) + ".voxel");
            }
            return names;
        }

        bool writeScene(const fs::path& path, core::SceneSnapshot& snapshot, const Json& recipe, const SceneEdits& edits,
                        uint64_t revision, uint64_t terrainRevision, const EditorScene::LayerWriter& writer,
                        std::vector<std::string> names, const core::masks::Reader& masks,
                        const core::masks::Reader& colormap, const core::fields::Library& fields,
                        const std::atomic<bool>& cancel) {
            if (path.empty() || cancel.load()) return false;
            if (!edits && fs::exists(core::assetInput(path))) {
                const auto old = editDirectory(path);
                if (old.empty() || fs::exists(core::assetInput(old / "edits.vxd")) ||
                    fs::exists(core::assetInput(old / "terrain.vta"))) return false;
            }
            if (!edits && fs::exists(core::assetInput(layerRoot(path) / "edits.vxd"))) return false;

            snapshot.encodeGeometry();
            auto& document = snapshot.document;
            if (!recipe.is_null()) document["virtualMaterial"] = recipe;
            const auto id = core::uuidToString(core::makeUUID());
            SceneTransaction stage;
            stage.directory = layerRoot(path) / id;
            Json files = Json::object();
            const bool hasFields=!fields.list().empty();
            if (!names.empty() || revision || terrainRevision || writer || masks || colormap || hasFields) {
                fs::create_directories(layerRoot(path));
                if (!fs::create_directory(stage.directory)) return false;
                stage.ownsDirectory = true;
                if (hasFields) {
                    if (!fields.save(stage.directory / "fields.vvf")) {
                        LOG_ERROR("[Fields] Snapshot failed ({})",fields.error());
                        return false;
                    }
                    names.push_back("fields.vvf");
                    document["volumetricFields"]=1;
                }
                if (masks) {
                    if (!masks->exportTo(stage.directory / "masks.vvm")) return false;
                    names.push_back("masks.vvm");
                    document["voxelMasks"]["file"]="masks.vvm";
                    document["voxelMasks"]["snapshot"]=true;
                }
                if (colormap) {
                    if (!colormap->exportTo(stage.directory / "colormap.vvc")) return false;
                    names.push_back("colormap.vvc");
                    document["voxelColormap"]["file"]="colormap.vvc";
                    document["voxelColormap"]["snapshot"]=true;
                }
                if (terrainRevision) {
                    if (!edits || !edits->terrain().saveTo(stage.directory, terrainRevision)) return false;
                    names.push_back("terrain.vta");
                }
                if (revision) {
                    if (!edits || !edits->saveTo(stage.directory, revision)) return false;
                    names.push_back("edits.vxd");
                }
                if (cancel.load()) return false;
                if (writer && !writer(stage.directory)) {
                    LOG_ERROR("[Layers] Failed to write the voxel layer snapshot");
                    return false;
                }
                for (const auto& file : names) {
                    const auto full = stage.directory / file;
                    if (!syncFile(full) || !measure(full, files[file], cancel)) return false;
                }
                if (names.empty()) {
                    if (!fs::remove(stage.directory)) return false;
                    stage.ownsDirectory = false;
                    std::error_code ignored;
                    fs::remove(layerRoot(path), ignored); // empty directory only
                }
            }

            document["voxelSnapshot"] = {{"id", id}, {"revision", revision}, {"files", files}};
            if (terrainRevision) document["voxelSnapshot"]["terrainRevision"] = terrainRevision;
            stage.temp = path;
            stage.temp += "." + id + ".saving";
            if (!core::SceneSerializer::writeJsonFile(stage.temp.string(), document.contains("geometry") ? document.dump() : document.dump(2))
                || !syncFile(stage.temp) || cancel.load()) return false;

            // The one commit point. Failed replacement leaves the old document
            // and its entire immutable sidecar set intact.
            if (!MoveFileExW(stage.temp.c_str(), path.c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return false;
            stage.ownsDirectory = false;
            stage.temp.clear();
            if (edits) { edits->markSaved(revision); edits->markTerrainSaved(terrainRevision); }
            return true;
        }

        bool validateSnapshot(const Json& document, const fs::path& directory,
                              const entt::registry& scene, const std::atomic<bool>& cancel) {
            const auto manifest = document.find("voxelSnapshot");
            if (manifest == document.end()) return true; // legacy files
            const auto& files = manifest->at("files");
            if (!files.is_object() || !manifest->at("revision").is_number_unsigned()) return false;
            auto names = layerNames(scene);
            if (manifest->at("revision").get<uint64_t>()) names.push_back("edits.vxd");
            if (manifest->value("terrainRevision", uint64_t{})) names.push_back("terrain.vta");
            if (files.contains("terrain.vta") != fs::exists(core::assetInput(directory / "terrain.vta"))) return false;
            const auto* binding=scene.ctx().find<core::masks::Binding>();
            if (binding && binding->snapshot) names.push_back("masks.vvm");
            const auto* color=scene.ctx().find<core::masks::ColorBinding>();
            if (color && color->snapshot) names.push_back("colormap.vvc");
            if (document.contains("volumetricFields")) {
                if (document.at("volumetricFields")!=1) return false;
                names.push_back("fields.vvf");
            }
            if (names.size() != files.size()) return false;
            for (const auto& name : names) {
                Json info;
                if (!measure(core::assetInput(directory / name), info, cancel) || files.at(name) != info) return false;
            }
            return files.contains("edits.vxd") == fs::exists(directory / "edits.vxd");
        }
    }

    bool EditorScene::saveToFile(const std::string& path) {
        if (fileBusy()) return false;
        beginSave(path);
        if (!fileBusy()) return false;
        fileTask.wait();
        pollFileTask();
        return message.empty();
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

    EditorScene::FileResult EditorScene::readProcedural(const std::string& path,
                                                        const LoadLayers& layers,
                                                        const std::atomic<bool>& cancel) {
        auto candidate = std::make_unique<entt::registry>();
        std::ifstream input(core::assetInput(path), std::ios::binary);
        if (!input) return {path, "Cannot read the scene file.", nullptr};
        const auto document = Json::parse(input);
        const auto directory = editDirectory(path, document);
        if (directory.empty() || !core::SceneSerializer::fromJson(*candidate, document.dump())
            || !validateSnapshot(document, directory, *candidate, cancel))
            return {path, "Invalid scene or incomplete voxel snapshot.", nullptr};
        if (cancel.load()) return {path, "Open cancelled.", nullptr};
        if (const auto* binding=candidate->ctx().find<core::masks::Binding>()) {
            if (binding->snapshot && !document.contains("voxelSnapshot"))
                return {path,"Missing mask snapshot.",nullptr};
            const auto parent=binding->snapshot ? directory : fs::path(path).parent_path();
            auto reader=std::make_shared<core::masks::Store>();
            if (!reader->open(core::assetInput(parent / binding->file)) ||
                binding->channelNames.size()>4*reader->header().groups)
                return {path,"Invalid or missing voxel mask dataset.",nullptr};
            candidate->ctx().insert_or_assign(std::move(reader));
        }
        if (const auto* binding=candidate->ctx().find<core::masks::ColorBinding>()) {
            if (binding->snapshot && !document.contains("voxelSnapshot"))
                return {path,"Missing colormap snapshot.",nullptr};
            const auto parent=binding->snapshot ? directory : fs::path(path).parent_path();
            auto reader=std::make_shared<core::masks::Store>();
            if (!reader->openColor(core::assetInput(parent / binding->file)))
                return {path,"Invalid or missing virtual voxel colormap.",nullptr};
            candidate->ctx().insert_or_assign(core::masks::ColorReader{std::move(reader)});
        }
        core::fields::Library fields;
        if (document.contains("volumetricFields") && (!document.contains("voxelSnapshot") ||
            !fields.load(core::assetInput(directory / "fields.vvf"))))
            return {path,"Invalid or missing volumetric fields.",nullptr};
        const auto* seed=std::getenv("ISOLITH_GEO_FIELDS");
        const auto name=fs::path(path).stem();
        const bool mappedSeed=seed && *seed && !document.contains("volumetricFields") &&
            (name=="Mountain" || name=="MountainCaves") && core::assetInput(path)!=fs::path(path);
        fs::path source;
        if (mappedSeed) source=seed;
#ifdef VOXEL_DX12_ONLY
        // A saved scene carries lighting and its own snapshot identity.
        // Never recreate intentionally deleted user fields on reopen.
        const bool mountain = name=="Mountain" && !document.contains("voxelSnapshot");
        const bool caves = name=="MountainCaves" && document.contains("voxelSnapshot") &&
            document.at("voxelSnapshot").value("id","")=="47b015f24c1fe1db";
        const bool sample = (mountain || caves) && document.value("name","")==name.string() &&
            fs::absolute(path).lexically_normal()==fs::absolute("assets/scenes")/fs::path(path).filename() &&
            fs::path(path).extension()==".scene" &&
            !document.contains("virtualMaterial") && !document.contains("volumetricFields") &&
            !document.contains("lighting") && !std::getenv("ISOLITH_MOUNTAIN_FIELDS") &&
            !std::getenv("ISOLITH_MATERIAL_FIELD");
        if (sample) {
            source = seed && *seed ? fs::path(seed) :
                fs::path(core::getAssetFullPath(L"shaders/Mountain.vvf"));
            candidate->ctx().emplace<material::MountainSample>();
        }
#endif
        if (!source.empty()) {
            if (!core::fields::geology::loadSeed(fields,source))
                return {path,"Invalid or missing Mountain geology fields.",nullptr};
            // An explicit mapped import remains an authoring operation.
            // Opening the bundled sample alone should leave it clean.
            if (mappedSeed) candidate->ctx().emplace<core::fields::geology::Imported>();
            LOG_INFO("[Geology] Loaded four editable Mountain fields from {}",source.string());
        }
        // Parse and validate the entire stack before replacing any live state.
        // Legacy recipes use their effective granite setting after material::load.
        if (document.contains("proceduralMaterials")) {
            candidate->ctx().insert_or_assign(
                isolith::materials::io::readStack(document.at("proceduralMaterials"),path));
        }
        candidate->ctx().insert_or_assign(std::move(fields));
        auto edits = openEditsIn(directory);
        if (!edits || (document.contains("voxelSnapshot")
                    && (edits->generation() != document.at("voxelSnapshot").at("revision").get<uint64_t>()
                       || edits->terrain().generation() != document.at("voxelSnapshot").value("terrainRevision", uint64_t{}))))
            return {path, "Failed to verify the voxel edit journal.", nullptr};
        if (!bindEditGrid(edits, core::SceneSerializer::voxelSettingsOf(*candidate)))
            return {path, "Stored voxel edits have incompatible dimensions, origin or pitch.", nullptr};
        if (!loadLayerSettings(edits,document))
            return {path, "Invalid voxel layer properties.", nullptr};
        candidate->ctx().insert_or_assign(std::move(edits));
        if (layers && !layers(*candidate, directory))
            return {path, "Failed to open a voxel layer.", nullptr};
#ifdef VOXEL_DX12_ONLY
        if (!layers && !dxcompute::Density::loadLayers(*candidate, directory))
            return {path, "Failed to open a DX12 voxel layer.", nullptr};
        auto reason = dxcompute::Density::unsupportedReason(*candidate);
        if (!reason.empty()) return {path, std::move(reason), nullptr};
#else
        if (!layers && !layerNames(*candidate).empty())
            return {path, "No voxel layer reader is available.", nullptr};
#endif
        return {path, {}, std::move(candidate), document.value("virtualMaterial", Json()),
                document.contains("voxelSnapshot") ? document.at("voxelSnapshot").at("id").get<std::string>() : ""};
    }

    void EditorScene::beginOpen(const std::string& path) {
        if (fileBusy()) return;
        message.clear();
        if (core::fields::painter().active() || (prepareEdits && !prepareEdits())) {
            message = "Finish pending brush work before opening a scene.";
            return;
        }
        fileSerial = editSerial;
        auto edits = editsOf(world);
        fileGeneration = edits ? edits->contentGeneration() : 0;
        cancelFile = std::make_shared<std::atomic<bool>>(false);
        fileTask = std::async(std::launch::async, [path, layers = loadLayers, cancel = cancelFile] {
            return readProcedural(path, layers, *cancel);
        });
    }

    void EditorScene::beginSave(const std::string& path) {
        if (fileBusy()) return;
        message.clear();
        try {
            if (core::fields::painter().active() || (prepareEdits && !prepareEdits())) {
                message = "Finish pending brush work before saving.";
                return;
            }
            if (preSave) preSave(world);
#ifdef VOXEL_DX12_ONLY
            message = dxcompute::Density::unsupportedReason(world);
            if (!message.empty()) return;
#endif
            const auto edits = editsOf(world);
            if (edits && !bindEditGrid(edits, core::SceneSerializer::voxelSettingsOf(world))) {
                message = "The edited grid dimensions, origin or pitch changed. Save cancelled.";
                return;
            }
            fileSerial = editSerial;
            fileGeneration = edits ? edits->contentGeneration() : 0;
            auto names = layerNames(world);
            core::masks::Reader masks;
            if (const auto* reader=world.ctx().find<core::masks::Reader>()) masks=*reader;
            if (bool(masks)!=world.ctx().contains<core::masks::Binding>()) {
                message="Cannot snapshot an unresolved voxel mask.";
                return;
            }
            core::masks::Reader colormap;
            if (const auto* reader=world.ctx().find<core::masks::ColorReader>()) colormap=reader->store;
            if (bool(colormap)!=world.ctx().contains<core::masks::ColorBinding>()) {
                message="Cannot snapshot an unresolved virtual voxel colormap.";
                return;
            }
            LayerWriter writer;
            if (captureLayers) writer = captureLayers(world);
#ifdef VOXEL_DX12_ONLY
            else if (!names.empty()) writer = dxcompute::Density::saveLayers(world);
#endif
            if (!names.empty() && !writer) {
                message = "Cannot snapshot the required voxel layers.";
                return;
            }
            // Snapshot material and geometry together, including Save As over a
            // previously materialized scene. Explicitly disable its stale recipe.
            Json recipe;
            if (material::authored || material::unresolved || wave6::settings.enabled ||
                fs::exists(core::assetInput(material::sidecar(path))))
                recipe = material::capture(path);
            auto captured = core::captureScene(world, fs::path(path).stem().string());
            auto properties=captureLayerSettings(edits);
            auto& document=captured.document;
            if (!properties.empty()) document["voxelLayerSettings"]=std::move(properties);
            // Capture the same UI-thread revision as fields and terrain. No
            // pointers into mutable editor state escape into the file job.
            document["proceduralMaterials"]=isolith::materials::io::encode(isolith::materials::current());
            cancelFile = std::make_shared<std::atomic<bool>>(false);
            fileTask = std::async(std::launch::async, [path, captured = std::move(captured), edits, masks, colormap, fields=core::fields::library(),
                recipe = std::move(recipe), revision = edits ? edits->generation() : 0,
                terrainRevision = edits ? edits->terrain().generation() : 0, writer = std::move(writer), names = std::move(names),
                cancel = cancelFile]() mutable {
                FileResult result{path, {}, nullptr};
                if (!writeScene(path, captured, recipe, edits, revision, terrainRevision, writer, names, masks, colormap, fields, *cancel)) {
                    result.error = cancel->load() ? "Save cancelled." : "Could not commit " + path;
                } else if (!recipe.is_null()) {
                    // Older editors need this mirror. The committed scene already
                    // contains the full recipe even if the mirror is unwritable.
                    try { material::writeSidecar(path, recipe); }
                    catch (const std::exception& e) {
                        result.warning = std::string("Scene saved. Legacy material sidecar failed. ") + e.what();
                        LOG_WARN("[Materials] {} {}", path, result.warning);
                    }
                }
                return result;
            });
        } catch (const std::exception& e) { message = e.what(); }
    }

    bool EditorScene::acceptResult(FileResult result) {
        if (!result.error.empty()) {
            message = std::move(result.error);
            return false;
        }
        const auto edits = editsOf(world);
        if (result.loaded) {
            if (cancelFile->load() || (prepareEdits && !prepareEdits())
                || fileSerial != editSerial || fileGeneration != (edits ? edits->contentGeneration() : 0)) {
                message = "Open cancelled because the current scene changed during loading.";
                return false;
            }
            auto previous = std::move(world);
            const auto priorSelection = selected;
            const auto priorSet = selectionSet;
            const auto priorPath = scenePath;
            const auto priorSerial = editSerial;
            const auto priorDirty = dirty;
            world = std::move(*result.loaded);
            try {
                finishLoad(result.path);
                material::load(result.path, result.recipe, result.snapshot,
                               world.ctx().contains<material::MountainSample>());
                const auto* reader=world.ctx().find<core::masks::Reader>();
                const auto* color=world.ctx().find<core::masks::ColorReader>();
                const auto* binding=world.ctx().find<core::masks::ColorBinding>();
                core::masks::activate(reader ? *reader : nullptr,color ? color->store : nullptr,
                                      binding ? binding->fallback : std::array<float,3>{});
                core::fields::painter().clear();
                auto& fields=core::fields::library();
                fields=world.ctx().get<core::fields::Library>();
                if (world.ctx().contains<core::fields::geology::Imported>()) markDirty();
                auto& display=core::fields::overlay();
                display={};
                // Explicit authoring fixture only. Never alter the input scene on disk.
                if (const char* demo=std::getenv("ISOLITH_MOUNTAIN_FIELDS")) {
                    if (fields.list().empty() && fs::path(result.path).stem()=="Mountain" &&
                        core::fields::mountainDemo({-105.47f,30.58f,19.53f})) markDirty();
                    for (auto& f:fields.list()) {
                        const bool scalar=std::string(demo)=="weight";
                        if (f.name!=(scalar ? "Mountain / mineral weight" : "Mountain / formations")) continue;
                        display={f.id,scalar ? core::fields::Display::Gray : core::fields::Display::RGB,
                                 1,std::string(demo)!="surface",std::string(demo)!="surface" && std::string(demo)!="off",2,19.53f};
                        if (std::string(demo)=="off") display.display=core::fields::Display::Off;
                    }
                }
                auto* authored=world.ctx().find<isolith::materials::Stack>();
                auto stack=authored ? std::move(*authored) : isolith::materials::migrate(
                    core::fields::geology::bindings(fields),wave6::settings.granite);
                if(!authored && world.ctx().contains<material::MountainSample>() && reader && color) {
                    namespace pm=isolith::materials;
                    stack.distributions.push_back({pm::newId(),"Grass",0,0,0,1,true,false,pm::grassUri});
                    // Only explicitly requested demonstrations create fields.
                    // An authored scene always retains its original assignments.
                    const auto& samples=isolith::vegetation::sampleUris;
                    if(!samples.empty()) {
                        namespace vf=core::fields;
                        vf::Desc mask;
                        mask.name="Meadow / density";
                        mask.resolution=.25f;
                        auto density=fields.create(mask);
                        vf::Desc paint;
                        paint.name="Meadow / tint";
                        paint.role=vf::Role::Color;
                        paint.format=vf::Format::RGBA8;
                        auto pigment=fields.create(paint);
                        if(!density || !pigment) throw std::runtime_error(fields.error());
                        pm::Assignment stroke{pm::newId(),"Paint wildflowers",0,density,0,.45f,true,false,samples.front()};
                        stroke.vegetationColor=pigment;
                        stack.distributions.insert(stack.distributions.begin(),stroke);
                        for(auto& uri:samples) {
                            auto name=uri.substr(7);
                            float amount=name=="Shrub"?.009f:name=="Rock"?.015f:name=="Fern"?.022f:
                                name=="TallGrass"?.04f:name=="ShortGrass"?.11f:.035f;
                            pm::Assignment layer{pm::newId(),name,0,0,0,amount,true,false,uri};
                            layer.scaleMin=.82f;
                            layer.scaleMax=1.18f;
                            layer.slopeMax=60;
                            layer.vegetationColor=pigment;
                            stack.distributions.push_back(layer);
                        }
                        markDirty();
                    }
                    stack.colors.push_back({pm::newId(),"Surface color",0,0,0,1,false});
                    auto& row=stack.colors.back();
                    row.blend=pm::Blend::LowFrequency;
                    row.chroma=.76f;
                    row.luminance=.55f;
                    // Reproducible, opt-in comparisons for the sample only.
                    if(const char* variant=std::getenv("ISOLITH_GEO_MATCH")) {
                        std::string choice(variant);
                        if(choice=="palette" || choice=="combined") {
                            auto count=pm::calibrate(stack,pm::SourceSurface(*color->store),fields,true);
                            LOG_INFO("[Calibration] matched {} assignments including residual",count);
                        }
                        row.enabled=choice=="combined" || choice=="spatial" || choice=="source";
                        if(choice=="source") {
                            row.blend=pm::Blend::Replace;
                            row.chroma=row.luminance=1;
                        }
                    }
                }
#ifdef VOXEL_DX12_ONLY
                const char* demo=std::getenv("ISOLITH_COATING");
                if(demo && std::string(demo)=="1" && result.snapshot=="fdcac5c0c5b5e6dd" &&
                   fs::path(result.path).stem()=="Mountain" && reader && *reader && stack.surfaces.empty()) {
                    if(isolith::materials::seedMountainSurface(stack,fields,**reader)) {
                        if(const char* graph=std::getenv("ISOLITH_COATING_GRAPH")) stack.surfaceGraph=graph;
                        markDirty();
                        LOG_INFO("[Surface] Mountain fixture has {} editable surface masks",stack.surfaces.size());
                    } else LOG_WARN("[Surface] Mountain coating could not be initialized");
                }
                if(std::getenv("ISOLITH_FIELD_CASE")) for(const auto& row:stack.surfaces) {
                    const auto stats=fields.stats(row.field);
                    const auto sheet=fields.heightfield(row.field);
                    LOG_INFO("[FieldCase] id={} pitch={} tiles={} overrides={} ram={} backing={}",
                        row.field,fields.get(row.field).pitch(),sheet?sheet->tiles.size():0,
                        fields.overrides(row.field).size(),stats.ramBytes,stats.diskBytes);
                }
#endif
                LOG_INFO("[Procedural] {} {} assets, {} assignments, fallback={}",
                         authored?"Loaded":"Migrated",stack.assets.size(),stack.layers.size(),
                         core::uuidToString(stack.fallback));
                if (authored) world.ctx().erase<isolith::materials::Stack>();
                isolith::materials::replaceDocument(std::move(stack));
            } catch (...) {
                world = std::move(previous);
                selected = priorSelection;
                selectionSet = priorSet;
                scenePath = priorPath;
                editSerial = priorSerial;
                dirty = priorDirty;
                throw;
            }
            return true;
        }
        scenePath = result.path;
        dirty = fileSerial != editSerial || fileGeneration != (edits ? edits->contentGeneration() : 0);
        if (!result.warning.empty()) material::message = std::move(result.warning);
        else if (!dirty && material::authored) material::message = "Recipe saved";
        return false;
    }

    bool EditorScene::pollFileTask() {
        using namespace std::chrono_literals;
        if (!fileBusy() || fileTask.wait_for(0ms) != std::future_status::ready) return false;
        try { return acceptResult(fileTask.get()); }
        catch (const std::exception& e) { message = e.what(); }
        return false;
    }

    void EditorScene::cancelFileTask() {
        if (fileBusy()) cancelFile->store(true);
    }

    void EditorScene::finishFileTask() {
        if (!fileBusy()) return;
        try {
            auto result = fileTask.get();
            if (!result.error.empty()) message = std::move(result.error);
        }
        catch (const std::exception& e) { message = e.what(); }
    }

    bool EditorScene::loadFromFile(const std::string& path) {
        if (fileBusy()) return false;
        beginOpen(path);
        if (!fileBusy()) return false;
        fileTask.wait();
        return pollFileTask();
    }

    void EditorScene::finishLoad(const std::string& path) {
        ++editSerial;
        message.clear();
        clearSelection();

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

        select(findByUUID(snapshotSelectionUuid));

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
