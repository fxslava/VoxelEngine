#include "assets/gltfMaterialImport.h"

#include "assets/materialLibrary.h"
#include "core/logger.h"
#include "core/assetInput.h"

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

    std::string textureUri(const cgltf_texture_view& view, const std::filesystem::path& documentDir) {
        if (!view.texture || !view.texture->image || !view.texture->image->uri) {
            return {};
        }

        std::string relative = view.texture->image->uri;
        if (relative.rfind("data:", 0) == 0) {
            return {};
        }

        cgltf_decode_uri(relative.data());
        relative.resize(std::strlen(relative.c_str()));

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

        cgltf_options options = {};
        cgltf_data* data = nullptr;

        // Resolve only the read. Keep persisted texture URIs relative to the
        // logical document so a moved scene can use its own asset map.
        const auto sourcePath=core::assetInput(filepath).string();
        if (cgltf_parse_file(&options, sourcePath.c_str(), &data) != cgltf_result_success) {
            if (data) cgltf_free(data);
            return false;
        }

        if (data->materials_count == 0) {
            cgltf_free(data);
            return false;
        }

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

            if (!material.roughnessUri.empty()) {
                material.roughnessChannel = TextureChannel::G;
                material.metallicChannel  = TextureChannel::B;
            }
        }

        material.emissiveUri = textureUri(source.emissive_texture, documentDir);
        material.emissive = { source.emissive_factor[0],
                              source.emissive_factor[1],
                              source.emissive_factor[2] };

        if (source.emissive_texture.texture && material.emissiveUri.empty())
            material.emissive = {0, 0, 0}; // Embedded image without a resolvable URI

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
