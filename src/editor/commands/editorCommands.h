#pragma once
#include "editor/commands/iEditorCommand.h"
#include "editor/editorScene.h"
#include "scene/transform.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace editor {

    // ==========================================================================
    // A COMPONENT'S VALUE, BEFORE AND AFTER
    //
    // The workhorse. Nearly every edit in the inspector and every gizmo drag is
    // "this component held X, now it holds Y", and one template covers all of
    // them: core::transform, core::VoxelRockComponent, core::MaterialAssetComponent,
    // core::RigidBodyComponent, core::NameComponent.
    //
    // WHY A WHOLE-COMPONENT COPY RATHER THAN A FIELD DELTA
    //
    // Because a delta has to be applied to whatever the document currently
    // holds, and by the time an undo runs that is not necessarily what the delta
    // was measured against -- an intervening redo, a scene reload, a Play/Stop
    // cycle. A recorded value is absolute: applying it twice is the same as
    // applying it once, which is exactly what redo needs. Components here are
    // small PODs (or a POD plus a couple of short strings), so the copy costs
    // nothing worth optimising against that guarantee.
    //
    // THE VOXEL SIDE IS NOT MISSING; IT IS SOMEWHERE ELSE
    //
    // Reverting a rock's transform or its parameters writes the component and
    // stops. EditorVoxelWorld::syncRocks() runs at the end of the same frame,
    // notices the values no longer match what it last stamped into the density
    // field, and issues the clear-and-restamp itself. See iEditorCommand.h for
    // why that is the only place allowed to do it.
    // ==========================================================================
    template <typename Component>
    class ComponentValueCommand final : public IEditorCommand {
    public:
        ComponentValueCommand(const char* label,
                              uint64_t entityUuid,
                              Component before,
                              Component after)
            : label(label)
            , uuid(entityUuid)
            , beforeValue(std::move(before))
            , afterValue(std::move(after)) {}

        const char* name() const override { return label; }
        uint64_t targetUuid() const override { return uuid; }

        bool apply(CommandContext& ctx) override { return write(ctx, afterValue); }
        bool revert(CommandContext& ctx) override { return write(ctx, beforeValue); }

        // Built at the start of a drag with after == before; this is where the
        // value the drag landed on is read back off the document.
        bool captureResult(CommandContext& ctx) override {
            if (!ctx.scene) return false;

            const entt::entity entity = ctx.scene->findByUUID(uuid);
            if (entity == entt::null) return false;

            const auto* current = ctx.scene->registry().try_get<Component>(entity);
            if (!current) return false;

            afterValue = *current;
            return true;
        }

        // Two edits to the same component of the same entity collapse into one
        // history entry, keeping the earlier "before" and taking the later
        // "after". This is what stops a slider nudged five times in a row from
        // costing five presses of Ctrl+Z -- the transaction grouping in
        // EditorUndo already collapses a single drag; this collapses a run of
        // separate ones.
        bool mergeWith(const IEditorCommand& next) override {
            const auto* other = dynamic_cast<const ComponentValueCommand<Component>*>(&next);
            if (!other || other->uuid != uuid) return false;

            afterValue = other->afterValue;
            return true;
        }

    private:
        bool write(CommandContext& ctx, const Component& value) {
            if (!ctx.scene) return false;

            const entt::entity entity = ctx.scene->findByUUID(uuid);
            if (entity == entt::null) return false;

            entt::registry& world = ctx.scene->registry();

            // emplace_or_replace rather than get: an undo may be putting back a
            // component a later command removed, and the history has no way to
            // know which of the two it is.
            world.emplace_or_replace<Component>(entity, value);

            ctx.scene->markDirty();
            return true;
        }

        const char* label;
        uint64_t uuid;
        Component beforeValue;
        Component afterValue;
    };

    // core::transform caches two matrices derived from its own TRS. Writing the
    // component back verbatim would restore a cache that disagrees with the TRS
    // it was copied alongside -- harmless for one frame, and visible as a
    // one-frame smear in the motion vectors TAA reprojects through. Rebuilding
    // them on the way in costs one matrix multiply and removes the question.
    template <>
    inline bool ComponentValueCommand<core::transform>::write(CommandContext& ctx,
                                                              const core::transform& value) {
        if (!ctx.scene) return false;

        const entt::entity entity = ctx.scene->findByUUID(uuid);
        if (entity == entt::null) return false;

        core::transform restored = value;
        restored.currentMatrix  = restored.getMatrix();
        restored.previousMatrix = restored.currentMatrix;

        ctx.scene->registry().emplace_or_replace<core::transform>(entity, restored);
        ctx.scene->markDirty();
        return true;
    }

    // ==========================================================================
    // A COMPONENT EXISTING, OR NOT
    //
    // Adding a rigid body and removing one are the same edit with the sense
    // flipped, so they are one class -- the same argument EntityLifetimeCommand
    // below makes about creating and destroying entities.
    //
    // ComponentValueCommand cannot express either of these. Its revert() is an
    // emplace_or_replace, which brings a removed component back correctly but
    // has no way to take an added one away again: a redo of "Remove Rigid Body"
    // would put the body back rather than removing it.
    // ==========================================================================
    template <typename Component>
    class ComponentPresenceCommand final : public IEditorCommand {
    public:
        enum class Sense {
            Add,      ///< apply() adds the component, revert() removes it
            Remove    ///< apply() removes it, revert() adds it back
        };

        ComponentPresenceCommand(const char* label, Sense sense, uint64_t entityUuid, Component value)
            : label(label), sense(sense), uuid(entityUuid), captured(std::move(value)) {}

        const char* name() const override { return label; }
        uint64_t targetUuid() const override { return uuid; }

        bool apply(CommandContext& ctx) override {
            return sense == Sense::Add ? add(ctx) : remove(ctx);
        }
        bool revert(CommandContext& ctx) override {
            return sense == Sense::Add ? remove(ctx) : add(ctx);
        }

    private:
        entt::entity resolve(CommandContext& ctx) const {
            return ctx.scene ? ctx.scene->findByUUID(uuid) : entt::null;
        }

        bool add(CommandContext& ctx) {
            const entt::entity entity = resolve(ctx);
            if (entity == entt::null) return false;

            ctx.scene->registry().emplace_or_replace<Component>(entity, captured);
            ctx.scene->markDirty();
            return true;
        }

        bool remove(CommandContext& ctx) {
            const entt::entity entity = resolve(ctx);
            if (entity == entt::null) return false;

            ctx.scene->registry().remove<Component>(entity);
            ctx.scene->markDirty();
            return true;
        }

        const char* label;
        Sense sense;
        uint64_t uuid;
        Component captured;
    };

    // ==========================================================================
    // MOVING A NODE IN THE CSG TREE
    //
    // A drop into an operator's slot is a MOVE, not a link: each node has at
    // most one parent, so filling a slot with a node that already sits in
    // another one has to clear the old slot in the same breath. That is two
    // component writes on two different entities, and they have to be one
    // history entry -- an undo that put the node back in its new slot while also
    // restoring the old one would duplicate it, which is the one state the
    // single-parent invariant forbids.
    //
    // WHY NOT TWO ComponentValueCommands. Because the history is a stack of
    // independent entries: Ctrl+Z between the two would leave the node in both
    // slots (or in neither), and the tree would have to cope with a state the
    // editor is supposed to make unreachable. Recording the affected operators
    // together is what keeps every point in the undo history a valid tree.
    //
    // Up to two operators are touched -- the one losing the node and the one
    // gaining it -- and either may be absent (unparenting to a root has no new
    // parent; adopting a fresh node has no old one). A node evicted from the
    // target slot simply becomes a root, which needs no record of its own: it is
    // already captured in the target operator's before-value.
    // ==========================================================================
    class ReparentCsgNodeCommand final : public IEditorCommand {
    public:
        /**
         * @brief Records the move and performs it.
         *
         * @param node       UUID of the node being moved.
         * @param newParent  UUID of the operator to drop it into; 0 unparents it
         *                   to a root.
         * @param newSlot    0 for A, 1 for B. Ignored when newParent is 0.
         * @return nullptr when the move is not expressible -- an unknown node, a
         *         target that is not an operator, or a move that would put the
         *         node inside its own subtree. The caller has already disabled
         *         those rows; this is the second line of defence.
         */
        static std::unique_ptr<ReparentCsgNodeCommand> capture(EditorScene& scene,
                                                               uint64_t node,
                                                               uint64_t newParent,
                                                               int newSlot);

        const char* name() const override { return "Move CSG Node"; }
        uint64_t targetUuid() const override { return movedNode; }

        bool apply(CommandContext& ctx) override { return write(ctx, /*after*/ true); }
        bool revert(CommandContext& ctx) override { return write(ctx, /*after*/ false); }

    private:
        /**
         * @brief One slot holder, before and after.
         *
         * TWO KINDS OF PARENT HOLD SLOTS: an operator (two) and a procedural
         * layer (one). Both are recorded here rather than in two parallel
         * arrays, because a single move can span them -- dragging a subtree out
         * of a layer and into an operator touches one of each -- and two arrays
         * would need the "clear then set" ordering below to be got right across
         * both.
         *
         * Only the member matching `isLayer` is meaningful. Two plain members
         * rather than a variant: both are small PODs, there are at most two
         * edits, and the storage saved would buy nothing.
         */
        struct SlotEdit {
            uint64_t uuid    = 0;
            bool     isLayer = false;

            core::VoxelOperatorComponent   opBefore,    opAfter;
            core::ProceduralLayerComponent layerBefore, layerAfter;
        };

        bool write(CommandContext& ctx, bool after);

        uint64_t movedNode = 0;
        SlotEdit edits[2];
        int editCount = 0;

        // ====================================================================
        // THE MOVED NODE'S OWN TRANSFORM, REWRITTEN TO PRESERVE ITS WORLD POSE.
        //
        // A CSG node's core::transform is LOCAL, in its parent operator's frame.
        // So dropping a node into an operator that sits ten metres away, without
        // touching its transform, teleports the geometry ten metres -- the
        // authored numbers did not change, but the frame they are relative to
        // did. What the user did was file a shape under a different parent; what
        // they saw was it fly across the level.
        //
        // The local transform is therefore re-expressed in the new frame:
        //
        //     world    := local * oldParentFrame
        //     newLocal := world * inverse(newParentFrame)
        //
        // Recorded as part of THIS command rather than as a separate history
        // entry, because it is not a separate edit: undoing the move has to put
        // the transform back in the same breath, or the node returns to its old
        // parent carrying coordinates meant for the new one.
        // ====================================================================
        bool rewritesTransform = false;
        core::transform xfBefore;
        core::transform xfAfter;
    };

    // ==========================================================================
    // SEVERAL EDITS, ONE PRESS OF CTRL+Z
    //
    // Creating a node directly into an operand slot is two edits that have no
    // meaning apart: the entity exists, and the parent's slot names it. Left as
    // two history entries, one Ctrl+Z leaves a node the user never asked for
    // sitting loose at the world origin -- and a second one is needed to make it
    // go away, which is not what "undo that" means.
    //
    // Reverted in REVERSE order, which is the whole content of this class and
    // the part that is wrong if it is written the obvious way: the reparent
    // records the parent's slots and the lifetime record destroys the entity, so
    // undoing the destroy first would restore slots that point at a node which
    // does not exist yet.
    // ==========================================================================
    class CsgCompositeCommand final : public IEditorCommand {
    public:
        CsgCompositeCommand(const char* label,
                            uint64_t primaryUuid,
                            std::vector<std::unique_ptr<IEditorCommand>> parts)
            : label(label), uuid(primaryUuid), steps(std::move(parts)) {}

        const char* name() const override { return label; }

        /// The entity the composite is ABOUT, so an undo re-selects it. Not the
        /// last part's target, which for a create-into-slot is the parent
        /// operator rather than the node the user just made.
        uint64_t targetUuid() const override { return uuid; }

        bool apply(CommandContext& ctx) override {
            bool ok = true;
            for (auto& step : steps) ok = step->apply(ctx) && ok;
            return ok;
        }

        bool revert(CommandContext& ctx) override {
            bool ok = true;
            for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
                ok = (*it)->revert(ctx) && ok;
            }
            return ok;
        }

    private:
        const char* label;
        uint64_t uuid;
        std::vector<std::unique_ptr<IEditorCommand>> steps;
    };

    // ==========================================================================
    // AN ENTITY EXISTING, OR NOT
    //
    // Create and destroy are the same command with the sense flipped, which is
    // why they are one class: undoing a create is a destroy, and undoing a
    // destroy is a create from the record captured at the time. Writing them as
    // two types would duplicate the recreate path, and the recreate path is the
    // half with all the subtlety in it.
    //
    // The record is SceneSerializer::entityToJson(), so an undone delete brings
    // back exactly what a save would have preserved -- including the UUID, which
    // is what makes the recreated entity the *same* entity to the voxel world,
    // the material library and any later command in the history.
    // ==========================================================================
    class EntityLifetimeCommand final : public IEditorCommand {
    public:
        enum class Sense {
            Create,   ///< apply() creates, revert() destroys
            Destroy   ///< apply() destroys, revert() creates
        };

        EntityLifetimeCommand(const char* label, Sense sense, uint64_t entityUuid, std::string record)
            : label(label), sense(sense), uuid(entityUuid), serialized(std::move(record)) {}

        /// Captures `entity` as it stands. Returns nullptr when the entity has
        /// nothing worth recording, which is also the only case where an undo
        /// could not put it back.
        static std::unique_ptr<EntityLifetimeCommand> capture(const char* label,
                                                              Sense sense,
                                                              EditorScene& scene,
                                                              entt::entity entity);

        const char* name() const override { return label; }
        uint64_t targetUuid() const override { return uuid; }

        bool apply(CommandContext& ctx) override {
            return sense == Sense::Create ? recreate(ctx) : remove(ctx);
        }
        bool revert(CommandContext& ctx) override {
            return sense == Sense::Create ? remove(ctx) : recreate(ctx);
        }

    private:
        bool recreate(CommandContext& ctx);
        bool remove(CommandContext& ctx);

        const char* label;
        Sense sense;
        uint64_t uuid;
        std::string serialized;
    };
}
