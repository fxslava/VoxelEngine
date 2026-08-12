#pragma once
#include <entt/entt.hpp>

#include <cstdint>
#include <string>

namespace editor {

    class EditorScene;

    // ==========================================================================
    // WHAT A COMMAND MAY TOUCH
    //
    // One pointer, deliberately. A command edits the document and nothing else:
    // it does not render, it does not dispatch CUDA work, and it does not decide
    // what the viewport shows. Widening this struct is the first symptom of a
    // command that has started doing someone else's job.
    //
    // THE VOXEL WORLD IS NOT IN HERE, AND THAT IS THE DESIGN
    //
    // Undoing a rock's translation has to move the density field as well as the
    // component -- clear the footprint where the rock is now, re-stamp it where
    // it used to be. Nothing below does that, and nothing below should: the
    // editor already has exactly one place that reconciles the voxel world with
    // the registry, EditorVoxelWorld::syncRocks(), and it runs every frame
    // comparing each rock against what it last wrote into the world.
    //
    // So a command that puts the old VoxelRockComponent and the old transform
    // back *is* the voxel undo. The reconciler sees values that differ from what
    // it last stamped, and issues the clear-and-restamp itself, through the same
    // path a gizmo drag or a slider takes. Giving commands a second way to reach
    // the density pool would be a second opinion for that one to disagree with,
    // and the disagreement would show up as a rock that is in the registry and
    // not in the world.
    // ==========================================================================
    struct CommandContext {
        EditorScene* scene = nullptr;
    };

    // ==========================================================================
    // EDITOR COMMAND
    //
    // One undoable edit. The contract is narrow on purpose:
    //
    //   * apply() performs the edit, and is what redo() calls as well. A command
    //     must therefore be idempotent with respect to its own recorded state --
    //     it stores what the result should be, never a delta from wherever the
    //     document happens to be.
    //   * revert() puts back exactly what was there before, from state the
    //     command captured when it was built.
    //   * Both may fail. An entity can be gone by the time an undo reaches it
    //     (a scene was loaded over the top, Play was entered and left), and a
    //     command that cannot find its target must say so rather than half-apply.
    //
    // ENTITIES ARE ADDRESSED BY UUID, NEVER BY HANDLE
    //
    // An entt::entity is a registry slot plus a recycle counter. Leaving Play
    // rebuilds the registry from a JSON snapshot, so every handle taken before
    // that names a different object afterwards -- or none. A history holding
    // handles would, after one Play/Stop cycle, undo an edit onto whatever
    // entity now occupies the slot. core::UUIDComponent is the only identity
    // that survives, so it is the only one commands are allowed to store.
    // ==========================================================================
    class IEditorCommand {
    public:
        virtual ~IEditorCommand() = default;

        /// Shown in the Edit menu and the status bar: "Undo Move Rock".
        virtual const char* name() const = 0;

        /// Performs the edit. Called once when the command is executed and again
        /// on every redo.
        virtual bool apply(CommandContext& ctx) = 0;

        /// Restores the state captured before apply() first ran.
        virtual bool revert(CommandContext& ctx) = 0;

        /// Completes a command that was built when only the "before" state was
        /// known, by re-reading the document for the "after" one.
        ///
        /// This is what makes a dragged slider or a held gizmo cost one history
        /// entry instead of one per frame. The command is created the moment the
        /// widget is grabbed -- which is the only moment the pre-drag value is
        /// still on hand -- and left incomplete until the widget is released,
        /// when the caller asks it to look at where the drag ended up.
        virtual bool captureResult(CommandContext& /*ctx*/) { return true; }

        /// Absorbs `next` into this command when the two are consecutive edits to
        /// the same thing, so a slider that is nudged repeatedly leaves one entry
        /// rather than a dozen. Default is "no", which is always safe.
        virtual bool mergeWith(const IEditorCommand& /*next*/) { return false; }

        /// Entity the command acts on, as a stable id. Used for merge eligibility
        /// and to re-select the target after an undo, so the user can see what
        /// moved. Zero means "not about one entity".
        virtual uint64_t targetUuid() const { return 0; }
    };
}
