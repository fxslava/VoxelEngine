#include "editor/commands/commandHistory.h"

#include "core/logger.h"

namespace editor {

    void CommandHistory::push(std::unique_ptr<IEditorCommand> command, bool allowMerge) {
        if (!command) return;

        if (allowMerge && !undoStack.empty() && undoStack.back()->mergeWith(*command)) {
            // Folded into the previous entry. The redo branch still has to go:
            // the document has moved on from wherever that branch started.
            redoStack.clear();
            return;
        }

        undoStack.push_back(std::move(command));
        redoStack.clear();

        if (undoStack.size() > kMaxEntries) {
            undoStack.erase(undoStack.begin());
        }
    }

    bool CommandHistory::execute(std::unique_ptr<IEditorCommand> command, CommandContext& ctx) {
        if (!command) return false;

        if (!command->apply(ctx)) {
            LOG_WARN("[Editor] '{}' could not be applied; it was not added to the history.",
                     command->name());
            return false;
        }

        push(std::move(command), /*allowMerge*/ false);
        return true;
    }

    bool CommandHistory::undo(CommandContext& ctx) {
        if (undoStack.empty()) return false;

        std::unique_ptr<IEditorCommand> command = std::move(undoStack.back());
        undoStack.pop_back();

        if (!command->revert(ctx)) {
            // The target is gone -- a scene was loaded over the top, or the
            // entity was removed by something outside the history. The entry is
            // dropped rather than put back: retrying it on the next Ctrl+Z would
            // fail again and the user would be stuck on a press that does
            // nothing.
            LOG_WARN("[Editor] Cannot undo '{}': its target is no longer in the scene.",
                     command->name());
            return false;
        }

        LOG_INFO("[Editor] Undo: {}", command->name());
        redoStack.push_back(std::move(command));
        return true;
    }

    bool CommandHistory::redo(CommandContext& ctx) {
        if (redoStack.empty()) return false;

        std::unique_ptr<IEditorCommand> command = std::move(redoStack.back());
        redoStack.pop_back();

        if (!command->apply(ctx)) {
            LOG_WARN("[Editor] Cannot redo '{}': its target is no longer in the scene.",
                     command->name());
            return false;
        }

        LOG_INFO("[Editor] Redo: {}", command->name());
        undoStack.push_back(std::move(command));
        return true;
    }

    const char* CommandHistory::undoName() const {
        return undoStack.empty() ? nullptr : undoStack.back()->name();
    }

    const char* CommandHistory::redoName() const {
        return redoStack.empty() ? nullptr : redoStack.back()->name();
    }

    uint64_t CommandHistory::undoTarget() const {
        return undoStack.empty() ? 0 : undoStack.back()->targetUuid();
    }

    uint64_t CommandHistory::redoTarget() const {
        return redoStack.empty() ? 0 : redoStack.back()->targetUuid();
    }

    void CommandHistory::clear() {
        undoStack.clear();
        redoStack.clear();
    }
}
