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

    // ==========================================================================
    // WHAT THE USER SEES AFTER A CTRL+Z
    //
    // The edit the history just reversed, selected. Without this a press that
    // moves an object the user is not looking at is indistinguishable from a
    // press that did nothing at all -- which is the complaint every undo
    // implementation without it eventually gets.
    //
    // Read the target *before* the call: the entry moves to the other stack, so
    // afterwards there is nothing left to ask.
    // ==========================================================================
    void EditorUndo::selectTarget(uint64_t uuid) {
        if (!scene || uuid == 0) return;

        const entt::entity target = scene->findByUUID(uuid);
        if (target != entt::null) {
            scene->select(target);
            return;
        }

        // The command destroyed its own target -- undoing a create, redoing a
        // delete. There is nothing to point at, and the handle the scene is
        // holding now names a dead slot, so it goes.
        if (!scene->hasSelection()) scene->clearSelection();
    }

    bool EditorUndo::undo() {
        // An interaction in flight is abandoned rather than committed. The user
        // is holding a slider and has pressed Ctrl+Z: what they are asking to
        // undo is the edit before this one, and completing the half-finished
        // gesture first would put an entry on the stack they never released.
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
            history.push(std::move(command), /*allowMerge*/ false);
        }
    }

    void EditorUndo::recordDestroy(entt::entity entity, const char* label) {
        if (!scene) return;

        if (auto command = EntityLifetimeCommand::capture(
                label, EntityLifetimeCommand::Sense::Destroy, *scene, entity)) {
            history.push(std::move(command), /*allowMerge*/ false);
        }
    }

    bool EditorUndo::reparentCsgNode(uint64_t node, uint64_t newParent, int newSlot) {
        if (!scene) return false;

        auto command = ReparentCsgNodeCommand::capture(*scene, node, newParent, newSlot);
        if (!command) return false;

        // No merging. Two consecutive moves of the same node are two decisions,
        // and collapsing them would make Ctrl+Z skip past a slot the user
        // deliberately parked something in.
        history.push(std::move(command), /*allowMerge*/ false);
        return true;
    }

    void EditorUndo::recordCreateInSlot(entt::entity created, uint64_t parent, int slot,
                                        const char* label) {
        if (!scene) return;

        const uint64_t uuid = scene->uuidOf(created);

        // Captured BEFORE the reparent, because the record is a serialisation of
        // the entity and the reparent writes the PARENT -- so the order does not
        // affect what is captured, but the composite's replay order does, and
        // building the vector in apply-order is what makes revert() correct by
        // reversing it.
        auto lifetime = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, created);

        auto reparent = ReparentCsgNodeCommand::capture(*scene, uuid, parent, slot);

        if (!reparent) {
            // The slot could not be filled -- the parent went away, or it is not
            // an operator. The entity still exists and still has to be
            // undoable, so the creation is recorded on its own.
            if (lifetime) history.push(std::move(lifetime), /*allowMerge*/ false);
            return;
        }
        if (!lifetime) {
            // Nothing serialisable about the entity, which EntityLifetimeCommand
            // has already logged. The slot assignment happened and is worth
            // keeping on its own.
            history.push(std::move(reparent), /*allowMerge*/ false);
            return;
        }

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.push_back(std::move(lifetime));
        steps.push_back(std::move(reparent));

        history.push(std::make_unique<CsgCompositeCommand>(label, uuid, std::move(steps)),
                     /*allowMerge*/ false);
    }

    void EditorUndo::recordCreateWrapped(entt::entity node, entt::entity layer,
                                         const char* label) {
        if (!scene) return;

        auto layerStep = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, layer);
        auto nodeStep = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, node);

        // Either half failing leaves the other one undoable on its own rather
        // than leaving an entity the history has never heard of. Same stance
        // recordCreateInSlot() takes when its reparent cannot be built.
        if (!layerStep || !nodeStep) {
            if (layerStep) history.push(std::move(layerStep), /*allowMerge*/ false);
            if (nodeStep)  history.push(std::move(nodeStep),  /*allowMerge*/ false);
            return;
        }

        // Layer first, node second. Revert runs backwards, so the node goes
        // before the layer that names it.
        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.push_back(std::move(layerStep));
        steps.push_back(std::move(nodeStep));

        history.push(std::make_unique<CsgCompositeCommand>(label, scene->uuidOf(node),
                                                           std::move(steps)),
                     /*allowMerge*/ false);
    }

    void EditorUndo::beginInteraction(uint64_t key, std::unique_ptr<IEditorCommand> command) {
        // A different interaction starting while one is live means the previous
        // one never got its release -- the widget went away under an active
        // drag, which happens when the selection changes or a section collapses.
        // Dropping it is right: nothing was ever completed, so there is nothing
        // the user would expect Ctrl+Z to find.
        if (pending && pendingKey != key) {
            pending.reset();
        }

        pending = std::move(command);
        pendingKey = key;
    }

    void EditorUndo::endInteraction(uint64_t key) {
        if (!pending || pendingKey != key) return;

        CommandContext ctx = context();

        // The command was built holding only the pre-drag value. This is where
        // it looks at the document to find out what the drag actually did.
        if (!pending->captureResult(ctx)) {
            LOG_WARN("[Editor] Dropping the '{}' edit: its target went away mid-gesture.",
                     pending->name());
            pending.reset();
            pendingKey = 0;
            return;
        }

        // allowMerge: consecutive gestures on the same component of the same
        // entity fold into one entry, so nudging a slider three times in a row
        // is one Ctrl+Z rather than three.
        history.push(std::move(pending), /*allowMerge*/ true);
        pendingKey = 0;
    }
}
