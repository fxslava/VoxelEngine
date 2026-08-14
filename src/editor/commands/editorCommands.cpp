#include "editor/commands/editorCommands.h"

#include "compute/svo/csgTree.h"
#include "core/logger.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"

namespace editor {

    namespace {

        /// The composed object-to-world of `uuid`, or identity for a root.
        /// Identity is the right answer rather than a fallback: a root's frame IS
        /// the world.
        DirectX::XMMATRIX frameOf(const compute::svo::CsgTree& tree, uint64_t uuid) {
            if (uuid == 0) return DirectX::XMMatrixIdentity();

            const auto* resolved = tree.globalTransform(uuid);
            if (!resolved || resolved->singular) return DirectX::XMMatrixIdentity();

            return compute::svo::affineToMatrix(resolved->objectToWorld);
        }

    } // namespace

    std::unique_ptr<EntityLifetimeCommand> EntityLifetimeCommand::capture(const char* label,
                                                                          Sense sense,
                                                                          EditorScene& scene,
                                                                          entt::entity entity) {
        const uint64_t uuid = scene.uuidOf(entity);
        if (uuid == 0) {
            // No stable id means no way to find the entity again after a
            // Play/Stop cycle, so there is no honest undo to offer. Every entity
            // EditorScene creates has one; this only fires for an entity made
            // outside it.
            LOG_WARN("[Editor] '{}' is not undoable: the entity carries no stable id.", label);
            return nullptr;
        }

        std::string record = core::SceneSerializer::entityToJson(scene.registry(), entity);
        if (record.empty()) {
            LOG_WARN("[Editor] '{}' is not undoable: the entity has nothing that can be serialised.", label);
            return nullptr;
        }

        return std::make_unique<EntityLifetimeCommand>(label, sense, uuid, std::move(record));
    }

    bool EntityLifetimeCommand::recreate(CommandContext& ctx) {
        if (!ctx.scene) return false;

        // Already there is success, not failure: a redo that runs twice, or a
        // scene reloaded between undo and redo that happens to contain the
        // entity, both land here and both leave the document in the state the
        // command asks for.
        if (ctx.scene->findByUUID(uuid) != entt::null) return true;

        const entt::entity restored =
            core::SceneSerializer::entityFromJson(ctx.scene->registry(), serialized);

        if (restored == entt::null) return false;

        // Whatever the entity referenced -- a mesh, a material, its texture maps
        // -- has to be asked for again. The handles are gone with the entity, and
        // the AssetManager caches by URI, so this is a lookup rather than a load
        // for anything still resident.
        ctx.scene->refreshAssetsFor(restored);

        ctx.scene->select(restored);
        ctx.scene->markDirty();
        return true;
    }

    bool EntityLifetimeCommand::remove(CommandContext& ctx) {
        if (!ctx.scene) return false;

        const entt::entity entity = ctx.scene->findByUUID(uuid);
        if (entity == entt::null) return true;   // already gone; see recreate()

        ctx.scene->destroyEntity(entity);
        ctx.scene->markDirty();
        return true;
    }

    // ==========================================================================
    // REPARENTING A CSG NODE
    // ==========================================================================
    std::unique_ptr<ReparentCsgNodeCommand> ReparentCsgNodeCommand::capture(EditorScene& scene,
                                                                            uint64_t node,
                                                                            uint64_t newParent,
                                                                            int newSlot) {
        if (node == 0 || node == newParent) return nullptr;
        if (newSlot < 0 || newSlot > 1) return nullptr;

        entt::registry& world = scene.registry();

        const entt::entity nodeEntity = scene.findByUUID(node);
        if (nodeEntity == entt::null || !world.all_of<core::VoxelNodeComponent>(nodeEntity)) {
            return nullptr;
        }

        auto command = std::make_unique<ReparentCsgNodeCommand>();
        command->movedNode = node;

        // --- who currently holds it ------------------------------------------
        //
        // Found by sweeping the slot holders rather than by asking a CsgTree,
        // deliberately: this command has to be correct against a registry that
        // has been edited since the tree was last rebuilt -- which, during a
        // drag, it always has.
        //
        // BOTH KINDS OF HOLDER are swept. A node can be sitting in an operator's
        // slot or in a procedural layer's content, and a sweep that knew only
        // about operators would leave the layer still naming a node that had
        // moved somewhere else -- two parents for one child, which the tree
        // resolves by dropping the second claim, so the drag would appear to do
        // nothing at all.
        uint64_t oldParent = 0;
        {
            const auto operators = world.view<core::VoxelOperatorComponent, core::UUIDComponent>();
            for (const entt::entity entity : operators) {
                const auto& op = operators.get<core::VoxelOperatorComponent>(entity);
                if (op.operandA != node && op.operandB != node) continue;

                oldParent = operators.get<core::UUIDComponent>(entity).value;
                break;
            }
        }
        if (oldParent == 0) {
            const auto layers = world.view<core::ProceduralLayerComponent, core::UUIDComponent>();
            for (const entt::entity entity : layers) {
                if (layers.get<core::ProceduralLayerComponent>(entity).content != node) continue;

                oldParent = layers.get<core::UUIDComponent>(entity).value;
                break;
            }
        }

        // A node moving between the two slots of its OWN parent needs no special
        // case: both halves name the same holder, and recordHolder() below
        // amends the existing record rather than opening a second one, so the
        // before-value stays the state from before the whole move.
        const auto recordHolder = [&](uint64_t uuid, auto&& mutateOp, auto&& mutateLayer) {
            if (uuid == 0) return;

            const entt::entity entity = scene.findByUUID(uuid);
            if (entity == entt::null) return;

            auto* op    = world.try_get<core::VoxelOperatorComponent>(entity);
            auto* layer = op ? nullptr : world.try_get<core::ProceduralLayerComponent>(entity);
            if (!op && !layer) return;

            // A holder already recorded -- the case where the old and new parent
            // are the same node -- is amended in place rather than recorded
            // twice, so `before` stays the value from before the whole move
            // rather than from between its two halves.
            for (int i = 0; i < command->editCount; ++i) {
                if (command->edits[i].uuid != uuid) continue;

                if (command->edits[i].isLayer) mutateLayer(command->edits[i].layerAfter);
                else                           mutateOp(command->edits[i].opAfter);
                return;
            }

            if (command->editCount >= 2) return;

            SlotEdit& edit = command->edits[command->editCount++];
            edit.uuid    = uuid;
            edit.isLayer = (layer != nullptr);

            if (layer) {
                edit.layerBefore = *layer;
                edit.layerAfter  = *layer;
                mutateLayer(edit.layerAfter);
            } else {
                edit.opBefore = *op;
                edit.opAfter  = *op;
                mutateOp(edit.opAfter);
            }
        };

        // Clear first, then set. The order matters when both are the same holder
        // and the node is moving from A to B: clearing afterwards would undo the
        // assignment.
        recordHolder(oldParent,
            [&](core::VoxelOperatorComponent& op) {
                if (op.operandA == node) op.operandA = 0;
                if (op.operandB == node) op.operandB = 0;
            },
            [&](core::ProceduralLayerComponent& layer) {
                if (layer.content == node) layer.content = 0;
            });

        recordHolder(newParent,
            // Whatever was in the target slot is evicted and becomes a root. No
            // separate record is needed: the holder's before-value already names
            // it, so an undo puts it straight back.
            [&](core::VoxelOperatorComponent& op) {
                (newSlot == 0 ? op.operandA : op.operandB) = node;
            },
            // A layer has ONE slot, whichever index the caller asked for. The
            // Outliner only ever offers slot 0 for a layer; ignoring the index
            // here rather than refusing means a drop that came from the "first
            // empty slot" path (slot -1, resolved to 1 by an operator's rules)
            // still lands rather than silently doing nothing.
            [&](core::ProceduralLayerComponent& layer) {
                layer.content = node;
            });

        if (command->editCount == 0) return nullptr;

        // --- keep the node where it looks like it is -------------------------
        //
        // The tree is refreshed first because this runs at the END of the
        // outliner's draw, after rows that may have created entities -- and a
        // frame taken from a stale tree would re-express the transform against a
        // parent that has since moved.
        //
        // Both frames are read BEFORE the slot edits are applied, which is
        // correct for each: the node's current world needs its OLD parent, and
        // the new parent's own global does not depend on what is in its slots.
        if (auto* xf = world.try_get<core::transform>(nodeEntity)) {
            scene.refreshCsgTree();
            const compute::svo::CsgTree& tree = scene.csgTree();

            const DirectX::XMMATRIX worldMatrix =
                DirectX::XMMatrixMultiply(xf->getMatrix(), frameOf(tree, oldParent));

            DirectX::XMVECTOR determinant{};
            const DirectX::XMMATRIX newFrameInverse =
                DirectX::XMMatrixInverse(&determinant, frameOf(tree, newParent));

            DirectX::XMVECTOR scale, rotation, translation;

            // A new parent with a collapsed axis has no invertible frame, so
            // there is no honest local transform to express the pose in. The
            // move still happens; the transform is simply left alone, which
            // leaves the node authored where it was rather than at NaN.
            if (DirectX::XMVectorGetX(DirectX::XMVectorAbs(determinant)) >= 1e-12f &&
                DirectX::XMMatrixDecompose(&scale, &rotation, &translation,
                                           DirectX::XMMatrixMultiply(worldMatrix, newFrameInverse))) {

                command->rewritesTransform = true;
                command->xfBefore = *xf;
                command->xfAfter  = *xf;

                DirectX::XMStoreFloat3(&command->xfAfter.position, translation);
                DirectX::XMStoreFloat3(&command->xfAfter.scale, scale);
                command->xfAfter.setRotationFromQuaternion(rotation);
                command->xfAfter.currentMatrix = command->xfAfter.getMatrix();
            }
        }

        // Performed here rather than left to the caller, matching how the
        // history is fed elsewhere: push() takes a command whose effect has
        // already happened. Checked rather than assumed -- the alternative is a
        // history entry for a move that did not occur, which undoes into a state
        // the document was never in.
        CommandContext context{ &scene };
        if (!command->apply(context)) return nullptr;

        return command;
    }

    bool ReparentCsgNodeCommand::write(CommandContext& ctx, bool after) {
        if (!ctx.scene) return false;

        bool wroteAnything = false;

        for (int i = 0; i < editCount; ++i) {
            const entt::entity entity = ctx.scene->findByUUID(edits[i].uuid);
            if (entity == entt::null) continue;

            // emplace_or_replace rather than get, matching ComponentValueCommand:
            // an undo may be putting back a holder a later command removed, and
            // this has no way to know which of the two it is.
            if (edits[i].isLayer) {
                ctx.scene->registry().emplace_or_replace<core::ProceduralLayerComponent>(
                    entity, after ? edits[i].layerAfter : edits[i].layerBefore);
            } else {
                ctx.scene->registry().emplace_or_replace<core::VoxelOperatorComponent>(
                    entity, after ? edits[i].opAfter : edits[i].opBefore);
            }

            wroteAnything = true;
        }

        // The moved node's own transform, re-expressed in whichever frame this
        // direction of the command puts it in.
        if (rewritesTransform) {
            const entt::entity entity = ctx.scene->findByUUID(movedNode);
            if (entity != entt::null) {
                // The cached matrices are rebuilt rather than copied, matching
                // ComponentValueCommand<core::transform>: a restored cache that
                // disagrees with the TRS beside it is one frame of smear in the
                // motion vectors TAA reprojects through.
                core::transform restored = after ? xfAfter : xfBefore;
                restored.currentMatrix  = restored.getMatrix();
                restored.previousMatrix = restored.currentMatrix;

                ctx.scene->registry().emplace_or_replace<core::transform>(entity, restored);
                wroteAnything = true;
            }
        }

        if (wroteAnything) ctx.scene->markDirty();
        return wroteAnything;
    }
}
