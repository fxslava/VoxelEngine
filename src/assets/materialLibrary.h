#pragma once
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"

#include <string>
#include <unordered_map>

namespace core {

    class AssetManager;

    // ==========================================================================
    // MATERIAL LIBRARY
    //
    // Turns an authored core::MaterialAsset into the renderer::MaterialData the
    // shaders actually read, and owns the .mat files those assets come from.
    //
    // It sits here, in engine_renderer, rather than beside the component in
    // engine_core, because it is the half that needs AssetManager: the whole job
    // is resolving three texture URIs into three bindless descriptor indices, and
    // engine_core is forbidden from including assets/ (see ProjectSources.cmake).
    // The split is the same one MeshAssetComponent/MeshComponent already draws.
    //
    // Note what this is NOT: it is not core::MaterialManager next door. That type
    // builds a MaterialComponent whose layout comes from shader reflection, keyed
    // by property hash -- powerful, and unserialisable, because the byte offsets
    // it writes are only meaningful against the shader they were reflected from.
    // This one produces a fixed struct that a .scene file can name by URI. Both
    // end up bound at b2; the render passes prefer this one when an entity has
    // it, and fall back to the reflected one otherwise.
    //
    // Not thread-safe. Every caller is on the frame thread.
    // ==========================================================================
    class MaterialLibrary {
    public:
        void initialize(AssetManager* assetManager);

        /// The asset behind `uri`, loading and caching the .mat file on first
        /// call. Null if the file is missing or malformed -- the failure is
        /// cached too, so a broken reference costs one failed read rather than
        /// one per frame.
        const MaterialAsset* find(const std::string& uri);

        /// The material `component` describes: the named asset when it names one
        /// and that asset resolves, and its inline values otherwise. Never null;
        /// a dangling URI falls back to the inline values, which for an entity
        /// that was pointing at a file are the defaults -- visibly plain rather
        /// than invisible.
        const MaterialAsset& resolve(const MaterialAssetComponent& component);

        /// Packs a material into the GPU contract, substituting the fallback
        /// texture for an albedo map that has not arrived yet and index 0 --
        /// which every shader tests for -- for an absent optional map.
        ///
        /// Read-only with respect to the asset system: it looks textures up but
        /// never requests them, so it is safe to call once per draw. Requesting
        /// is requestTextures()'s job and happens when a material is assigned or
        /// loaded, not when it is drawn.
        renderer::MaterialData bake(const MaterialAsset& material) const;
        renderer::MaterialData bake(const MaterialAssetComponent& component);

        /// Asks AssetManager for every map this material names. Idempotent --
        /// the manager caches by URI -- so it is cheap to call whenever a
        /// material is assigned, loaded, or edited.
        void requestTextures(const MaterialAsset& material);
        void requestTextures(const MaterialAssetComponent& component);

        /// The cached asset behind `uri`, mutable. Null on the same terms as
        /// find().
        ///
        /// This is what the inspector edits when an entity references a .mat, and
        /// the aliasing is the feature: every entity naming this URI resolves
        /// through the same cache entry, so a slider drag moves all of them at
        /// once, which is what sharing a material is supposed to look like. The
        /// change is in memory only until save() -- see the Details panel, where
        /// that distinction is spelled out for the user.
        MaterialAsset* edit(const std::string& uri);

        /// Writes `material` to `uri` as JSON and updates the cache, so an entity
        /// already referencing it picks the change up on the next frame.
        bool save(const std::string& uri, const MaterialAsset& material);

        /// Drops the cache so the next find() re-reads from disk.
        ///
        /// Deliberately not wired to the Content Browser's Rescan button: the
        /// cache is where an in-progress material edit lives until Save Asset is
        /// pressed, and a button whose label says "rescan" must not throw that
        /// away. It exists for a caller that genuinely wants disk to win.
        void invalidate();

    private:
        /// The bindless index for `uri`, or `fallback` when it is empty, unknown
        /// or still streaming.
        uint32_t textureIndex(const std::string& uri, uint32_t fallback) const;

        AssetManager* assets = nullptr;

        // A cached miss is stored as an absent optional would be: the key is
        // present with `loaded == false`, which is what stops a dangling URI
        // re-reading a missing file every frame.
        struct Entry {
            MaterialAsset material;
            bool loaded = false;
        };
        std::unordered_map<std::string, Entry> cache;

        // Handed back by resolve() when a URI does not resolve. A member rather
        // than a function-local static so it cannot be mutated by one caller and
        // observed by another.
        MaterialAsset fallbackMaterial;
    };

    // --- .mat file format -----------------------------------------------------
    //
    // Free functions rather than members so the format can be exercised without
    // an AssetManager, and so the editor can write a default material before any
    // library has been stood up.

    std::string materialToJson(const MaterialAsset& material);

    /// False, leaving `outMaterial` untouched, if the text is not a valid
    /// material document. Individual fields are defaulted rather than fatal, the
    /// same way scene records are -- a .mat is user-editable text.
    bool materialFromJson(const std::string& text, MaterialAsset& outMaterial);

    bool saveMaterialFile(const std::string& path, const MaterialAsset& material);
    bool loadMaterialFile(const std::string& path, MaterialAsset& outMaterial);

    /// Strips the "file://" scheme AssetManager URIs carry, so the result can be
    /// handed to std::ifstream. Any other URI is returned unchanged.
    std::string uriToPath(const std::string& uri);
}
