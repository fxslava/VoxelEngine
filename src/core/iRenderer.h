#pragma once
#include <windows.h>
#include <entt/entt.hpp>
#include "scene/components.h"
#include "assets/AssetManager.h"
#include "rhi/device/graphicsSettings.h"

namespace compute::render
{
	class VoxelRenderManager;
}

namespace core {
    class iRenderer {
    public:
        virtual ~iRenderer() = default;

        virtual void initialize(HWND hwnd, const rhi::graphicsSettings& settings) = 0;
        virtual void initializePipelines(core::AssetManager* assetManager, compute::render::VoxelRenderManager* vManager) = 0;
        virtual void destroy() = 0;

        virtual void beginFrame() = 0;

        virtual bool render(entt::registry& registry, uint64_t waitSimValue = 0, uint64_t signalSimValue = 0) = 0;
        
        virtual void resize(int width, int height) = 0;
        virtual void setRenderResolution(int width, int height) = 0;
        virtual bool isDeviceLost() = 0;
    };
}
