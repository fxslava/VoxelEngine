#pragma once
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

        /// Both create parent directories as needed and log their own failures.
        static bool saveToFile(const entt::registry& registry,
                               const std::string& path,
                               const std::string& sceneName = "Untitled");
        static bool loadFromFile(entt::registry& registry, const std::string& path);
    };
}
