#pragma once
#include "assets/assetManager.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/stagingManager.h"

namespace core {
    class SystemAssetFactory {
    public:
        static void buildFallbacks(rhi::graphicsDevice* device, rhi::stagingManager* stager, AssetManager* am);
    };
}
