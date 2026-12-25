#include "editor/commands/editorUndo.h"

#include "core/logger.h"
#include "editor/editorScene.h"

namespace editor {
    CommandContext EditorUndo::context() {
        CommandContext ctx;
        ctx.scene = scene;
        return ctx;
    }

    uint64_t EditorUndo::uuidOf(entt::entity entity) const {
        return scene ? scene->uuidOf(entity) : 0;
    }

    void EditorUndo::selectTarget(uint64_t uuid) {
        if (!scene || uuid == 0) return;

        const entt::entity target = scene->findByUUID(uuid);
        if (target != entt::null) {
            scene->select(target);
            return;
        }

        if (!scene->hasSelection()) scene->clearSelection();
    }

    bool EditorUndo::undo() {
        pending.reset();
        pendingKey = 0;

        const uint64_t target = history.undoTarget();

        CommandContext ctx = context();
        if (!history.undo(ctx)) return false;

        selectTarget(target);
        return true;
    }

    bool EditorUndo::redo() {
        pending.reset();
        pendingKey = 0;

        const uint64_t target = history.redoTarget();

        CommandContext ctx = context();
        if (!history.redo(ctx)) return false;

        selectTarget(target);
        return true;
    }

    void EditorUndo::clear() {
        pending.reset();
        pendingKey = 0;
        history.clear();
    }

    void EditorUndo::recordCreate(entt::entity entity, const char* label) {
        if (!scene) return;

        if (auto command = EntityLifetimeCommand::capture(
                label, EntityLifetimeCommand::Sense::Create, *scene, entity)) {
            history.push(std::move(command),  false);
        }
    }

    void EditorUndo::recordDestroyTree(entt::entity entity, const char* label) {
        if (!scene) return;

        const EditorScene::CsgDeletion plan = scene->planCsgDeletion(entity);
        if (plan.entities.empty()) return;

        const uint64_t primary = scene->uuidOf(entity);

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.reserve(plan.entities.size() + 1);

        for (const entt::entity member : plan.entities) {
            if (auto step = EntityLifetimeCommand::capture(
                    label, EntityLifetimeCommand::Sense::Destroy, *scene, member)) {
                steps.push_back(std::move(step));
            }
        }

        if (plan.slotHolder != entt::null) {
            const uint64_t holderUuid = scene->uuidOf(plan.slotHolder);
            entt::registry& world = scene->registry();

            const auto* opBefore    = world.try_get<core::VoxelOperatorComponent>(plan.slotHolder);
            const auto* layerBefore = world.try_get<core::ProceduralLayerComponent>(plan.slotHolder);

            const core::VoxelOperatorComponent   opWas    = opBefore    ? *opBefore    : core::VoxelOperatorComponent{};
            const core::ProceduralLayerComponent layerWas = layerBefore ? *layerBefore : core::ProceduralLayerComponent{};

            scene->clearCsgSlotsNaming(plan.slotHolder, plan.entities);

            if (holderUuid != 0 && opBefore) {
                steps.push_back(std::make_unique<ComponentValueCommand<core::VoxelOperatorComponent>>(
                    label, holderUuid, opWas,
                    world.get<core::VoxelOperatorComponent>(plan.slotHolder)));
            }
            if (holderUuid != 0 && layerBefore) {
                steps.push_back(std::make_unique<ComponentValueCommand<core::ProceduralLayerComponent>>(
                    label, holderUuid, layerWas,
                    world.get<core::ProceduralLayerComponent>(plan.slotHolder)));
            }
        }

        for (const entt::entity member : plan.entities) scene->destroyEntity(member);

        if (steps.empty()) return;

        history.push(std::make_unique<CsgCompositeCommand>(label, primary, std::move(steps)),
                      false);
    }

    bool EditorUndo::reparentCsgNode(uint64_t node, uint64_t newParent, int newSlot) {
        if (!scene) return false;

        auto command = ReparentCsgNodeCommand::capture(*scene, node, newParent, newSlot);
        if (!command) return false;

        history.push(std::move(command),  false);
        return true;
    }

    void EditorUndo::recordCreateInSlot(entt::entity created, uint64_t parent, int slot,
                                        const char* label) {
        if (!scene) return;

        const uint64_t uuid = scene->uuidOf(created);

        auto lifetime = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, created);

        // A new child starts at the operator's origin. Only moving an existing
        // node should compensate its transform to keep it fixed in the world.
        auto reparent = ReparentCsgNodeCommand::capture(
            *scene, uuid, parent, slot, ReparentCsgNodeCommand::Placement::KeepLocal);

        if (!reparent) {
            if (lifetime) history.push(std::move(lifetime),  false);
            return;
        }
        if (!lifetime) {
            history.push(std::move(reparent),  false);
            return;
        }

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.push_back(std::move(lifetime));
        steps.push_back(std::move(reparent));

        history.push(std::make_unique<CsgCompositeCommand>(label, uuid, std::move(steps)),
                      false);
    }

    void EditorUndo::recordCreateWrapped(entt::entity node, entt::entity layer,
                                         const char* label) {
        if (!scene) return;

        auto layerStep = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, layer);
        auto nodeStep = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, node);

        if (!layerStep || !nodeStep) {
            if (layerStep) history.push(std::move(layerStep),  false);
            if (nodeStep)  history.push(std::move(nodeStep),   false);
            return;
        }

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.push_back(std::move(layerStep));
        steps.push_back(std::move(nodeStep));

        history.push(std::make_unique<CsgCompositeCommand>(label, scene->uuidOf(node),
                                                           std::move(steps)),
                      false);
    }

    void EditorUndo::beginInteraction(uint64_t key, std::unique_ptr<IEditorCommand> command) {
        if (pending && pendingKey != key) {
            pending.reset();
        }

        pending = std::move(command);
        pendingKey = key;
    }

    void EditorUndo::endInteraction(uint64_t key) {
        if (!pending || pendingKey != key) return;

        CommandContext ctx = context();

        if (!pending->captureResult(ctx)) {
            LOG_WARN("[Editor] Dropping the '{}' edit: its target went away mid-gesture.",
                     pending->name());
            pending.reset();
            pendingKey = 0;
            return;
        }

        history.push(std::move(pending),  true);
        pendingKey = 0;
    }
}
