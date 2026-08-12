#pragma once
#include "editor/commands/iEditorCommand.h"
#include "editor/editorScene.h"
#include "scene/transform.h"

#include <memory>
#include <string>
#include <utility>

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
