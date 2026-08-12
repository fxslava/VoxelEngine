#include "editor/commands/editorCommands.h"

#include "core/logger.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"

namespace editor {

    std::unique_ptr<EntityLifetimeCommand> EntityLifetimeCommand::capture(const char* label,
                                                                          Sense sense,
                                                                          EditorScene& scene,
                                                                          entt::entity entity) {
        const uint64_t uuid = scene.uuidOf(entity);
        if (uuid == 0) {
            // No stable id means no way to find the entity again after a
            // Play/Stop cycle, so there is no honest undo to offer. Every entity
            // EditorScene creates has one; this only fires for an entity made
            // outside it.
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

        // Already there is success, not failure: a redo that runs twice, or a
        // scene reloaded between undo and redo that happens to contain the
        // entity, both land here and both leave the document in the state the
        // command asks for.
        if (ctx.scene->findByUUID(uuid) != entt::null) return true;

        const entt::entity restored =
            core::SceneSerializer::entityFromJson(ctx.scene->registry(), serialized);

        if (restored == entt::null) return false;

        // Whatever the entity referenced -- a mesh, a material, its texture maps
        // -- has to be asked for again. The handles are gone with the entity, and
        // the AssetManager caches by URI, so this is a lookup rather than a load
        // for anything still resident.
        ctx.scene->refreshAssetsFor(restored);

        ctx.scene->select(restored);
        ctx.scene->markDirty();
        return true;
    }

    bool EntityLifetimeCommand::remove(CommandContext& ctx) {
        if (!ctx.scene) return false;

        const entt::entity entity = ctx.scene->findByUUID(uuid);
        if (entity == entt::null) return true;   // already gone; see recreate()

        ctx.scene->destroyEntity(entity);
        ctx.scene->markDirty();
        return true;
    }
}
