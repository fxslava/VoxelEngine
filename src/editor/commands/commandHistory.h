#pragma once
#include "editor/commands/iEditorCommand.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace editor {

    // ==========================================================================
    // COMMAND HISTORY
    //
    // Two stacks and a lid on how deep they go. Nothing about ImGui, nothing
    // about panels, nothing about the voxel world -- this type knows how to
    // order edits and how to walk that order backwards, and that is all.
    //
    // A COMMAND IS PUSHED ALREADY APPLIED
    //
    // execute() exists for the cases where the history is the thing performing
    // the edit, but the common path in an immediate-mode UI is the opposite: the
    // widget has already written the value by the time anyone knows an edit
    // happened, so push() takes a command whose apply() has effectively already
    // run and records it for undo. Calling apply() again there would be a no-op
    // by construction (commands record absolute values, not deltas), but it
    // would also be a wasted registry write per edit, so push() does not.
    //
    // REDO IS DISCARDED ON A NEW EDIT
    //
    // The standard linear model. Editing after an undo abandons the branch that
    // was undone, because keeping it would require the user to be told a tree
    // exists, and no DCC tool does that.
    // ==========================================================================
    class CommandHistory {
    public:
        /// Entries kept before the oldest is dropped. An entry is a couple of
        /// component copies or one serialised entity, so this is kilobytes, not
        /// megabytes -- the limit is about bounding the memory a long session
        /// accumulates, not about the cost of any one entry.
        static constexpr size_t kMaxEntries = 256;

        /// Records an edit the caller has already performed.
        /// `allowMerge` lets the new command fold into the previous entry when
        /// the two describe the same target -- see IEditorCommand::mergeWith().
        void push(std::unique_ptr<IEditorCommand> command, bool allowMerge = false);

        /// Performs the edit and then records it. Returns false, and records
        /// nothing, when apply() fails -- a half-applied command in the history
        /// is worse than a lost one.
        bool execute(std::unique_ptr<IEditorCommand> command, CommandContext& ctx);

        bool undo(CommandContext& ctx);
        bool redo(CommandContext& ctx);

        bool canUndo() const { return !undoStack.empty(); }
        bool canRedo() const { return !redoStack.empty(); }

        /// Names for the Edit menu. Null when there is nothing to undo or redo.
        const char* undoName() const;
        const char* redoName() const;

        /// Who the next undo or redo is about, as a stable id, or 0. Read before
        /// the call rather than after -- the entry has moved to the other stack
        /// by the time it returns -- so the caller can put the selection on
        /// whatever just changed. See IEditorCommand::targetUuid().
        uint64_t undoTarget() const;
        uint64_t redoTarget() const;

        /// Drops both stacks. Called whenever the document is replaced wholesale
        /// -- a new scene, a load, leaving Play -- because every command in them
        /// describes edits to entities that no longer exist in the form the
        /// command captured them.
        void clear();

        size_t undoDepth() const { return undoStack.size(); }
        size_t redoDepth() const { return redoStack.size(); }

    private:
        std::vector<std::unique_ptr<IEditorCommand>> undoStack;
        std::vector<std::unique_ptr<IEditorCommand>> redoStack;
    };
}
