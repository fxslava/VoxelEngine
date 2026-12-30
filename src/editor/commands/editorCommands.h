#pragma once
#include "editor/commands/iEditorCommand.h"
#include "editor/editorScene.h"
#include "scene/transform.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace editor {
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

        bool captureResult(CommandContext& ctx) override {
            if (!ctx.scene) return false;

            const entt::entity entity = ctx.scene->findByUUID(uuid);
            if (entity == entt::null) return false;

            const auto* current = ctx.scene->registry().try_get<Component>(entity);
            if (!current) return false;

            afterValue = *current;
            return true;
        }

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

            world.emplace_or_replace<Component>(entity, value);

            ctx.scene->markDirty();
            return true;
        }

        const char* label;
        uint64_t uuid;
        Component beforeValue;
        Component afterValue;
    };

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

    template <typename Component>
    class ComponentPresenceCommand final : public IEditorCommand {
    public:
        enum class Sense {
            Add,
            Remove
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

    class ReparentCsgNodeCommand final : public IEditorCommand {
    public:
        enum class Placement { KeepWorld, KeepLocal };

        static std::unique_ptr<ReparentCsgNodeCommand> capture(EditorScene& scene,
                                                               uint64_t node,
                                                               uint64_t newParent,
                                                               int newSlot,
                                                               Placement placement = Placement::KeepWorld);

        const char* name() const override { return "Move CSG Node"; }
        uint64_t targetUuid() const override { return movedNode; }

        bool apply(CommandContext& ctx) override { return write(ctx,  true); }
        bool revert(CommandContext& ctx) override { return write(ctx,  false); }

    private:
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

        bool rewritesTransform = false;
        core::transform xfBefore;
        core::transform xfAfter;
    };

    class CsgCompositeCommand final : public IEditorCommand {
    public:
        CsgCompositeCommand(const char* label,
                            uint64_t primaryUuid,
                            std::vector<std::unique_ptr<IEditorCommand>> parts)
            : label(label), uuid(primaryUuid), steps(std::move(parts)) {}

        const char* name() const override { return label.c_str(); }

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
        std::string label;
        uint64_t uuid;
        std::vector<std::unique_ptr<IEditorCommand>> steps;
    };

    class EntityLifetimeCommand final : public IEditorCommand {
    public:
        enum class Sense {
            Create,
            Destroy
        };

        EntityLifetimeCommand(const char* label, Sense sense, uint64_t entityUuid, std::string record)
            : label(label), sense(sense), uuid(entityUuid), serialized(std::move(record)) {}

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
