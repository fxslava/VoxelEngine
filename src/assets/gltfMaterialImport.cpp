#include "assets/gltfMaterialImport.h"

#include "assets/materialLibrary.h"   // uriToPath
#include "core/logger.h"

// Declarations only -- CGLTF_IMPLEMENTATION belongs to assetManager.cpp, which is
// in this same target. The C4996 suppression is still needed: cgltf.h declares
// the CRT calls it uses inline in the header even when the implementation is
// compiled elsewhere.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
#include <cgltf.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <string>

namespace {

    bool endsWithNoCase(const std::string& text, const std::string& suffix) {
        if (text.size() < suffix.size()) return false;

        return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin(),
                          [](char a, char b) {
                              return std::tolower(static_cast<unsigned char>(a)) ==
                                     std::tolower(static_cast<unsigned char>(b));
                          });
    }

    // ------------------------------------------------------------------------
    // One texture reference, as an AssetManager URI.
    //
    // Empty for anything that has no file of its own to point at: an absent map,
    // an embedded buffer view (GLB), or a data: URI. The engine's texture loader
    // takes a path, so a slot it could not open is better left unset -- the
    // shaders' zero sentinel then reads as "no map" instead of as a load failure
    // the user has to go and find in a log.
    //
    // glTF stores image URIs percent-encoded and relative to the document, so
    // both have to be undone here: cgltf_decode_uri rewrites the buffer in place,
    // which is why the name is copied out first.
    // ------------------------------------------------------------------------
    std::string textureUri(const cgltf_texture_view& view, const std::filesystem::path& documentDir) {
        if (!view.texture || !view.texture->image || !view.texture->image->uri) {
            return {};
        }

        std::string relative = view.texture->image->uri;
        if (relative.rfind("data:", 0) == 0) {
            return {};   // embedded, no file to name
        }

        cgltf_decode_uri(relative.data());
        relative.resize(std::strlen(relative.c_str()));

        // generic_string() rather than string(): the URIs the rest of the engine
        // carries use forward slashes, and a mix of separators would make two
        // spellings of the same texture two entries in AssetManager's cache.
        const std::filesystem::path resolved = documentDir / std::filesystem::path(relative);
        return "file://" + resolved.lexically_normal().generic_string();
    }
}

namespace core {

    bool isGltfUri(const std::string& uri) {
        return endsWithNoCase(uri, ".gltf") || endsWithNoCase(uri, ".glb");
    }

    bool importGltfMaterial(const std::string& uri, MaterialAsset& outMaterial) {
        if (!isGltfUri(uri)) return false;

        const std::string filepath = uriToPath(uri);

        // Parsed without cgltf_load_buffers(): every field read below lives in the
        // JSON, and pulling the .bin in would read a few megabytes of vertex data
        // to answer a question about five texture names.
        cgltf_options options = {};
        cgltf_data* data = nullptr;

        if (cgltf_parse_file(&options, filepath.c_str(), &data) != cgltf_result_success) {
            if (data) cgltf_free(data);
            return false;
        }

        if (data->materials_count == 0) {
            // Not a failure. A geometry-only model is normal, and the caller's
            // default material is the right thing to leave in place.
            cgltf_free(data);
            return false;
        }

        // The first material, matching AssetManager's first-mesh/first-primitive
        // simplification -- there is one MaterialAssetComponent per entity, so
        // importing a second one would have nowhere to put it.
        const cgltf_material& source = data->materials[0];

        const std::filesystem::path documentDir =
            std::filesystem::path(filepath).parent_path();

        MaterialAsset material;
        material.normalUri = textureUri(source.normal_texture, documentDir);

        if (source.has_pbr_metallic_roughness) {
            const cgltf_pbr_metallic_roughness& pbr = source.pbr_metallic_roughness;

            material.baseColor = { pbr.base_color_factor[0], pbr.base_color_factor[1],
                                   pbr.base_color_factor[2], pbr.base_color_factor[3] };
            material.roughness = pbr.roughness_factor;
            material.metallic  = pbr.metallic_factor;

            material.albedoUri    = textureUri(pbr.base_color_texture, documentDir);
            material.roughnessUri = textureUri(pbr.metallic_roughness_texture, documentDir);

            // THE POINT OF THIS FILE.
            //
            // glTF 2.0 fixes the packing of metallicRoughnessTexture: roughness in
            // G, metallic in B. So a document that names one has already told us
            // its routing, and setting it here is what stops every imported model
            // from needing a human to know the convention and two combo boxes to
            // express it.
            //
            // Set only when the texture is actually present: the routing is
            // meaningless without a map, and writing G/B into a material that has
            // none would leave a misleading value in the inspector.
            if (!material.roughnessUri.empty()) {
                material.roughnessChannel = TextureChannel::G;
                material.metallicChannel  = TextureChannel::B;
            }
        }

        material.emissive = { source.emissive_factor[0],
                              source.emissive_factor[1],
                              source.emissive_factor[2] };

        // Copied out before the document is freed -- `source` and every string it
        // points at live in cgltf's arena.
        const std::string materialName = source.name ? source.name : "unnamed";

        cgltf_free(data);

        LOG_INFO("[glTF] Imported material '{}' from '{}' (roughness <- {}, metallic <- {}).",
                 materialName, uri,
                 kTextureChannelNames[static_cast<size_t>(material.roughnessChannel)],
                 kTextureChannelNames[static_cast<size_t>(material.metallicChannel)]);

        outMaterial = std::move(material);
        return true;
    }
}
