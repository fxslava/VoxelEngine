#include "core/assetManager.h"
#include <iostream>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

namespace core {

    void AssetManager::initialize(rhi::graphicsDevice* dev, rhi::stagingManager* st, entt::registry* reg) {
        device = dev;
        stager = st;
        sceneRegistry = reg;
    }

    void AssetManager::destroy() {
        for (auto& tex : textures) {
            tex->destroy();
        }
        for (auto& buf : buffers) {
            buf->destroy();
        }
        textures.clear();
        buffers.clear();
    }

    bool AssetManager::loadGLTF(const std::string& filepath) {
        cgltf_options options = {};
        cgltf_data* data = nullptr;
        
        cgltf_result result = cgltf_parse_file(&options, filepath.c_str(), &data);
        if (result != cgltf_result_success) {
            std::cerr << "Failed to load glTF: " << filepath << std::endl;
            return false;
        }

        result = cgltf_load_buffers(&options, data, filepath.c_str());
        if (result != cgltf_result_success) {
            cgltf_free(data);
            std::cerr << "Failed to load glTF buffers: " << filepath << std::endl;
            return false;
        }

        std::cout << "Successfully parsed glTF: " << filepath << std::endl;
        std::cout << "Meshes: " << data->meshes_count << ", Materials: " << data->materials_count << std::endl;
        
        cgltf_free(data);
        return true;
    }

}