#pragma once
#include "scene/sceneComponents.h"

#include <string>

namespace core {

    // ==========================================================================
    // GLTF MATERIAL IMPORT
    //
    // Reads the surface description out of a .gltf/.glb and hands back the
    // core::MaterialAsset the engine authors, so dropping a model into the editor
    // arrives shaded the way its author shipped it rather than as default grey.
    //
    // It exists as a free function beside MaterialLibrary rather than inside
    // AssetManager's glTF worker on purpose: that worker runs on a background
    // thread and produces GPU buffers, while this produces authored data an
    // editor command can undo, save into a .scene, or copy into a .mat. Mixing
    // the two would put ECS-shaped output on the loader thread.
    //
    // Only the maps the engine's MaterialData contract carries a slot for are
    // read -- base colour, normal, and the packed metallic-roughness image --
    // plus the factors that scale them. Occlusion and emissive maps are parsed by
    // neither this nor MaterialAsset yet, and are deliberately ignored rather
    // than smuggled into a slot that means something else.
    //
    // The important half is the channel routing: glTF *defines* its
    // metallicRoughnessTexture as roughness in G and metallic in B, so a document
    // that names one is authoritative about the packing and this is the one place
    // that can say so without a human having to know it.
    // ==========================================================================

    /// Fills `outMaterial` from the first material in the glTF at `uri`
    /// ("file://assets/DamagedHelmet.gltf" or a bare path).
    ///
    /// False -- leaving `outMaterial` untouched -- when the file cannot be parsed
    /// or declares no materials, which is not an error: plenty of models carry
    /// only geometry, and the caller's default material is the right answer for
    /// them.
    ///
    /// Texture URIs come back resolved against the document's own directory and
    /// re-prefixed with "file://", so they can be handed straight to
    /// AssetManager. An embedded (data: or GLB-buffer) image has no path to
    /// resolve and is skipped, leaving that slot empty.
    bool importGltfMaterial(const std::string& uri, MaterialAsset& outMaterial);

    /// True for the extensions importGltfMaterial() understands. Kept beside it
    /// so a caller does not have to spell the two suffixes out -- and so there is
    /// one place to add .vrm or whatever else cgltf grows support for.
    bool isGltfUri(const std::string& uri);
}
