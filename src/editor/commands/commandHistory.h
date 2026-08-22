#pragma once
#include "editor/commands/iEditorCommand.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace editor {
    class CommandHistory {
    public:
        static constexpr size_t kMaxEntries = 256;

        void push(std::unique_ptr<IEditorCommand> command, bool allowMerge = false);

        bool execute(std::unique_ptr<IEditorCommand> command, CommandContext& ctx);

        bool undo(CommandContext& ctx);
        bool redo(CommandContext& ctx);

        bool canUndo() const { return !undoStack.empty(); }
        bool canRedo() const { return !redoStack.empty(); }

        const char* undoName() const;
        const char* redoName() const;

        uint64_t undoTarget() const;
        uint64_t redoTarget() const;

        void clear();

        size_t undoDepth() const { return undoStack.size(); }
        size_t redoDepth() const { return redoStack.size(); }

    private:
        std::vector<std::unique_ptr<IEditorCommand>> undoStack;
        std::vector<std::unique_ptr<IEditorCommand>> redoStack;
    };
}
