#pragma once
#include <string>
#include <vector>
#include <entt/entt.hpp>
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h"

namespace core {

    class AssetManager {
    private:
        rhi::graphicsDevice* device;
        rhi::stagingManager* stager;
        entt::registry* sceneRegistry;

        std::vector<std::unique_ptr<rhi::gpuBuffer>> buffers;
        std::vector<std::unique_ptr<rhi::gpuTexture>> textures;

    public:
        void initialize(rhi::graphicsDevice* dev, rhi::stagingManager* st, entt::registry* reg);
        void destroy();

        bool loadGLTF(const std::string& filepath);
    };

}