#include "editor/commands/editorCommands.h"

#include "compute/svo/csgTree.h"
#include "core/logger.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"

namespace editor {
    namespace {
        DirectX::XMMATRIX frameOf(const compute::svo::CsgTree& tree, uint64_t uuid) {
            if (uuid == 0) return DirectX::XMMatrixIdentity();

            const auto* resolved = tree.globalTransform(uuid);
            if (!resolved || resolved->singular) return DirectX::XMMatrixIdentity();

            return compute::svo::affineToMatrix(resolved->objectToWorld);
        }

    }

    std::unique_ptr<EntityLifetimeCommand> EntityLifetimeCommand::capture(const char* label,
                                                                          Sense sense,
                                                                          EditorScene& scene,
                                                                          entt::entity entity) {
        const uint64_t uuid = scene.uuidOf(entity);
        if (uuid == 0) {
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

        if (ctx.scene->findByUUID(uuid) != entt::null) return true;

        const entt::entity restored =
            core::SceneSerializer::entityFromJson(ctx.scene->registry(), serialized);

        if (restored == entt::null) return false;

        ctx.scene->refreshAssetsFor(restored);

        ctx.scene->select(restored);
        ctx.scene->markDirty();
        return true;
    }

    bool EntityLifetimeCommand::remove(CommandContext& ctx) {
        if (!ctx.scene) return false;

        const entt::entity entity = ctx.scene->findByUUID(uuid);
        if (entity == entt::null) return true;

        ctx.scene->destroyEntity(entity);
        ctx.scene->markDirty();
        return true;
    }

    std::unique_ptr<ReparentCsgNodeCommand> ReparentCsgNodeCommand::capture(EditorScene& scene,
                                                                            uint64_t node,
                                                                            uint64_t newParent,
                                                                            int newSlot,
                                                                            Placement placement) {
        if (node == 0 || node == newParent) return nullptr;
        if (newSlot < 0 || newSlot > 1) return nullptr;

        entt::registry& world = scene.registry();

        const entt::entity nodeEntity = scene.findByUUID(node);
        if (nodeEntity == entt::null || !world.all_of<core::VoxelNodeComponent>(nodeEntity)) {
            return nullptr;
        }

        scene.refreshCsgTree();
        const auto& tree=scene.csgTree();
        if (!tree.canParent(node,newParent) || scene.locked(nodeEntity)) return nullptr;
        if (auto* parent=tree.find(newParent)) {
            const auto occupied=parent->isOperator ? (newSlot ? parent->operandB : parent->operandA) : parent->layerContent;
            if (scene.locked(parent->entity) || occupied || parent->isGroup) return nullptr;
        }
        auto command = std::make_unique<ReparentCsgNodeCommand>();
        command->movedNode = node;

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

        const auto recordHolder = [&](uint64_t uuid, auto&& mutateOp, auto&& mutateLayer) {
            if (uuid == 0) return;

            const entt::entity entity = scene.findByUUID(uuid);
            if (entity == entt::null) return;

            auto* op    = world.try_get<core::VoxelOperatorComponent>(entity);
            auto* layer = op ? nullptr : world.try_get<core::ProceduralLayerComponent>(entity);
            if (!op && !layer) return;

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

        recordHolder(oldParent,
            [&](core::VoxelOperatorComponent& op) {
                if (op.operandA == node) op.operandA = 0;
                if (op.operandB == node) op.operandB = 0;
            },
            [&](core::ProceduralLayerComponent& layer) {
                if (layer.content == node) layer.content = 0;
            });

        recordHolder(newParent,

            [&](core::VoxelOperatorComponent& op) {
                (newSlot == 0 ? op.operandA : op.operandB) = node;
            },

            [&](core::ProceduralLayerComponent& layer) {
                layer.content = node;
            });

        if (command->editCount == 0) return nullptr;

        if (auto* xf = world.try_get<core::transform>(nodeEntity);
            xf && placement == Placement::KeepWorld) {
            if (auto* frame=tree.globalTransform(newParent); frame && frame->singular) return nullptr;

            const DirectX::XMMATRIX worldMatrix =
                DirectX::XMMatrixMultiply(xf->getMatrix(), frameOf(tree, oldParent));

            DirectX::XMVECTOR determinant{};
            const DirectX::XMMATRIX newFrameInverse =
                DirectX::XMMatrixInverse(&determinant, frameOf(tree, newParent));

            DirectX::XMVECTOR scale, rotation, translation;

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
                const auto expected=DirectX::XMMatrixMultiply(worldMatrix,newFrameInverse);
                for (int i=0;i<4;++i)
                    if (!DirectX::XMVector4NearEqual(expected.r[i],command->xfAfter.currentMatrix.r[i],
                            DirectX::XMVectorReplicate(.0005f))) return nullptr;
            } else return nullptr;
        }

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

            if (edits[i].isLayer) {
                ctx.scene->registry().emplace_or_replace<core::ProceduralLayerComponent>(
                    entity, after ? edits[i].layerAfter : edits[i].layerBefore);
            } else {
                ctx.scene->registry().emplace_or_replace<core::VoxelOperatorComponent>(
                    entity, after ? edits[i].opAfter : edits[i].opBefore);
            }

            wroteAnything = true;
        }

        if (rewritesTransform) {
            const entt::entity entity = ctx.scene->findByUUID(movedNode);
            if (entity != entt::null) {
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
