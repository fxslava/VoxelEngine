#pragma once
#include "scene/sceneComponents.h"

#include <entt/entt.hpp>

#include <string>

namespace core {

    // ==========================================================================
    // SCENE SERIALISATION
    //
    // Reads and writes an entt::registry as JSON. Component by component, by
    // hand -- not through entt's snapshot machinery, and that is the central
    // decision in this file.
    //
    // entt::snapshot serialises whatever a component's archive operator emits,
    // in registry order, keyed by type. It is fast and it is the right tool for
    // a save game. It is the wrong tool for a *document*: a .scene file is
    // authored, lives in version control, is diffed in review, and has to keep
    // opening after someone adds a field to a component. Enumerating fields
    // explicitly is what buys all four -- an unknown key is skipped, a missing
    // key takes the component's default, and a reordered file still loads.
    //
    // Only authored state is written. core::transform's cached matrices are
    // derived from its TRS and are rebuilt on load; MeshComponent's bindless
    // indices and buffer views are addresses in one process and are restored by
    // resolving MeshAssetComponent's URIs through the AssetManager, which is the
    // editor's job rather than this file's.
    //
    // Nothing here touches the GPU, the asset system or the editor, so it lives
    // in engine_core alongside the components it writes.
    // ==========================================================================
    class SceneSerializer {
    public:
        /// Current on-disk format. Bumped when a change cannot be absorbed by
        /// the field-by-field reader above -- a renamed component, a unit
        /// change -- not for a merely added field.
        static constexpr int kFormatVersion = 1;

        /// Serialises every entity carrying at least one known component.
        /// `sceneName` is written into the header and is purely informational.
        static std::string toJson(const entt::registry& registry,
                                  const std::string& sceneName = "Untitled");

        /// Replaces the registry's contents wholesale. On a parse failure the
        /// registry is left untouched and false is returned, so a corrupt file
        /// cannot destroy what is currently open.
        static bool fromJson(entt::registry& registry, const std::string& json);

        // ----------------------------------------------------------------------
        // ONE ENTITY AT A TIME
        //
        // The same record a whole-scene save writes, for a single entity. Added
        // for the editor's undo history, where deleting an entity has to be
        // reversible: the history stores this string and hands it back on undo.
        //
        // It exists here rather than as a snapshot struct in the editor because
        // this file already enumerates every component an entity can carry, and
        // a second enumeration is one that silently stops covering a component
        // the day one is added. Whatever a save preserves, an undo preserves.
        //
        // The UUID round trips. The recreated entity is therefore the same
        // object to every system keyed on identity -- the voxel world re-stamps
        // its rock under the key it was removed from, and a redo of a later edit
        // still finds its target.
        // ----------------------------------------------------------------------

        /// Empty when the entity is invalid or carries nothing worth writing.
        static std::string entityToJson(const entt::registry& registry, entt::entity entity);

        /// entt::null on a parse failure. A merely sparse record is not a
        /// failure -- it is an entity with few components.
        static entt::entity entityFromJson(entt::registry& registry, const std::string& json);

        // ----------------------------------------------------------------------
        // THE VOXEL WORLD
        //
        // Scene-level state, held in the registry's context rather than on an
        // entity -- there is exactly one voxel grid and it is not an object the
        // user should be able to select and delete. These two accessors are the
        // only supported way to reach it, so nothing outside this file has to
        // know it lives in ctx().
        //
        // A registry that has never been told otherwise reports the defaults,
        // which describe an EMPTY world with no terrain. See GlobalVoxelSettings.
        // ----------------------------------------------------------------------
        static GlobalVoxelSettings voxelSettingsOf(const entt::registry& registry);
        static void setVoxelSettings(entt::registry& registry, const GlobalVoxelSettings& settings);

        /// Both create parent directories as needed and log their own failures.
        static bool saveToFile(const entt::registry& registry,
                               const std::string& path,
                               const std::string& sceneName = "Untitled");
        static bool loadFromFile(entt::registry& registry, const std::string& path);
    };
}
