#include "editor/editorScene.h"

#include "compute/svo/csgTree.h"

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

    void EditorScene::refreshCsgTree() {
        const auto settings = core::SceneSerializer::voxelSettingsOf(world);
        csgTreeState->rebuild(world, compute::svo::csgContextFromSettings(settings));
    }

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

    // ==========================================================================
    // CSG TREE NODES
    //
    // The three factories below differ from the three above them in exactly one
    // component: VoxelNodeComponent, whose presence is what makes an entity part
    // of the voxel expression. Everything else -- the identity, the transform,
    // the absence of a rigid body -- is the same object.
    // ==========================================================================
    entt::entity EditorScene::instantiateCsgOperator(core::VoxelBlendMode op,
                                                     const std::string& displayName,
                                                     const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        core::VoxelOperatorComponent combiner;
        combiner.op = op;

        // Both slots empty, and that is the useful state rather than an
        // incomplete one: an operator with an empty slot compiles as if that
        // operand were EMPTY, so a freshly created node is inert rather than an
        // error, and the Outliner can show the shape of the expression before
        // the operands are dropped in.
        //
        // A default fillet on the smooth variants, for the reason the cave's
        // blendRadius defaults non-zero: a mode named Smooth that produces a
        // hard crease has nothing on screen to explain itself.
        if (core::voxelBlendModeIsSmooth(op)) combiner.blendRadius = 2.0f;

        world.emplace<core::VoxelOperatorComponent>(entity, combiner);

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::instantiateProceduralLayer(core::VoxelBlendMode blend,
                                                         const std::string& displayName,
                                                         uint64_t content) {
        // At the origin and with an identity transform. A layer is a
        // COMPOSITOR, not geometry: its transform would compose onto everything
        // in it, so a layer that had been dragged somewhere would silently move
        // an entire subtree. Nothing in the editor offers to move one.
        const entt::entity entity = createEmpty(displayName, { 0.0f, 0.0f, 0.0f });

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        core::ProceduralLayerComponent layer;
        layer.blendMode = blend;
        layer.content   = content;

        // A default fillet on the smooth variants, for the reason the operator's
        // does: a mode named Smooth that produces a hard crease has nothing on
        // screen to explain itself.
        if (core::voxelBlendModeIsSmooth(blend)) layer.blendRadius = 2.0f;

        world.emplace<core::ProceduralLayerComponent>(entity, layer);

        dirty = true;
        return entity;
    }

    entt::entity EditorScene::wrapInProceduralLayer(entt::entity node) {
        if (!world.valid(node) || !world.all_of<core::VoxelNodeComponent>(node)) {
            return entt::null;
        }

        const uint64_t nodeUuid = uuidOf(node);
        if (nodeUuid == 0) return entt::null;

        // "Layer: Sphere" over "Sphere". Named after what it holds so the pair
        // reads as one thing rather than as two unrelated objects, and PREFIXED
        // so the two rows are still tellable apart -- naming both of them
        // "Sphere" was worse than naming the layer nothing at all, because the
        // Outliner then showed two identical rows and only the indent said which
        // was which.
        //
        // The prefix is a starting point, not a scheme. Renaming either half is
        // a rename like any other, and nothing downstream parses this string.
        return instantiateProceduralLayer(core::VoxelBlendMode::Union,
                                          "Layer: " + displayName(node), nodeUuid);
    }

    entt::entity EditorScene::instantiateCsgPrimitive(core::VoxelPrimitiveKind kind,
                                                      const std::string& displayName,
                                                      const XMFLOAT3& position) {
        const entt::entity entity = createEmpty(displayName, position);

        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});
        world.emplace<core::VoxelPrimitiveComponent>(entity, core::VoxelPrimitiveComponent{ kind });

        // The shape component the kind names. Straight defaults, with the rock's
        // one exception carried over: its seed comes from the entity's own
        // stable id, because two rocks dropped in a row with the shared default
        // seed would be the same rock twice.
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
            // Unreachable through toVoxelPrimitiveKind(). A node with no shape
            // bounds to nothing and compiles to EMPTY, which is the safe
            // outcome, so this is not an error to report.
            break;
        }

        dirty = true;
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

        // Nothing to order it by and nothing to order it against: the canvas is
        // a root like any other and roots are implicitly unioned. It used to
        // take rootOrder INT32_MIN to sit beneath everything, which mattered
        // only while roots folded onto each other by an authored operator.
        world.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        core::VoxelLayerComponent layer;
        layer.source = core::VoxelLayerSource::Canvas;
        world.emplace<core::VoxelLayerComponent>(entity, layer);

        // No shape component and no primitive kind. The canvas is a leaf that
        // samples a heightfield rather than evaluating an SDF, and it keeps its
        // own opcode for that reason -- two opcodes, one Outliner concept.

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

        // ====================================================================
        // THE CSG NODE, AND THE EDGES THAT MUST NOT COME WITH IT
        //
        // Everything about WHAT a node is copies; everything about WHERE it sits
        // does not. Copying an operator's operand slots would give those
        // children a second parent, and a node claimed twice is dropped by the
        // tree's first-claimant rule -- so a duplicated Subtract would silently
        // steal its original's operands or silently lose its own, depending on
        // which entity the sorted sweep reached first.
        //
        // The copy therefore lands as an EMPTY-slotted root. That is also what
        // the Outliner's tooltip promises.
        // ====================================================================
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

        // Same rule for the layer's single content edge, and the same reason.
        // The blend mode and the stack position DO copy: they are what the layer
        // is, and a duplicate that composited differently from its original
        // would not be a duplicate.
        if (const auto* layer = world.try_get<core::ProceduralLayerComponent>(source)) {
            core::ProceduralLayerComponent copied = *layer;
            copied.content = 0;
            world.emplace<core::ProceduralLayerComponent>(copy, copied);
        }

        // The remaining shape components. The three above (rock, sphere, and the
        // cave below) predate the tree and are handled separately only because
        // they carry the flat path's blend fields as well.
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

        // NOT VoxelLayerComponent. The canvas is a singleton -- there is one
        // terrain -- and a second canvas node would be a second claim on the
        // same heightfield with no way to tell them apart.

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

    // ==========================================================================
    // THE DELETION SET
    //
    // See the comment on CsgDeletion in the header for why deleting one entity
    // is the wrong unit. Three questions, answered in this order because each
    // depends on the one before it:
    //
    //   1. Is the node wrapped in a procedural layer that holds nothing else?
    //      Then the delete starts at the layer, not at the node -- the pair was
    //      created as one thing and comes out as one thing.
    //   2. What does the walk down the slots reach? Operators have two slots,
    //      layers one; everything below is part of the expression being removed.
    //   3. Is anything that SURVIVES still naming a member of that set? Then its
    //      slot has to be cleared.
    //
    // The walk is bounded by `seen` rather than by trusting the tree to be a
    // tree. Slots come from a .scene file, which is user-editable text, and a
    // cycle there would otherwise be an infinite loop inside a Delete.
    // ==========================================================================
    EditorScene::CsgDeletion EditorScene::planCsgDeletion(entt::entity root) const {
        CsgDeletion plan;
        if (!world.valid(root)) return plan;

        if (!world.all_of<core::VoxelNodeComponent>(root)) {
            // Not part of the expression. One entity, no slots, no scaffolding.
            plan.entities.push_back(root);
            return plan;
        }

        // --- who holds this node, and is that holder mere scaffolding? --------
        entt::entity start  = root;
        entt::entity holder = csgSlotHolderOf(uuidOf(root));

        // A procedural layer whose content is this node has no other content --
        // it has exactly one slot -- so it is left an empty compositor. That is
        // the object the user never asked for, and the mirror image of
        // recordCreateWrapped(): the pair goes in together and comes out
        // together. An OPERATOR is not taken this way, because its other slot may
        // hold geometry the user still wants.
        if (holder != entt::null && world.all_of<core::ProceduralLayerComponent>(holder)) {
            start  = holder;
            holder = csgSlotHolderOf(uuidOf(holder));
        }

        // --- the subtree, deepest first --------------------------------------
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

        // Deepest first. The walk emits parents before children, and the undo
        // record replays this order forwards and reverses it to restore -- so
        // reversing here is what puts a parent back before the slot naming its
        // child is written.
        std::reverse(plan.entities.begin(), plan.entities.end());

        // --- the surviving reference -----------------------------------------
        //
        // Only when the holder is NOT itself going away. Clearing a slot on an
        // entity that is about to be destroyed is a write with no reader, and
        // recording it would put a step in the history that resolves to nothing.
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

        // The slot first, so the tree never observes a holder naming an entity
        // that has already gone. Inert either way -- a dangling slot compiles as
        // an empty one -- but the order costs nothing and removes the question.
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

        // AFTER the path has moved, so a Save As writes its sidecars beside the
        // new file rather than beside the old one.
        if (postSave) postSave(world, path);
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

        // AFTER the registry has been replaced, because what the hook does is
        // reconcile engine-side assets against the entities that claim them --
        // and every one of those entities has only just been created.
        if (postLoad) postLoad(world, path);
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
