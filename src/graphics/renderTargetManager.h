#pragma once
#include "graphics/graphicsDevice.h"
#include "graphics/gpuTexture.h"
#include "graphics/textureDesc.h"
#include <vector>
#include <memory>
#include <string>

namespace graphics {
    
    class renderTargetManager {
    private:
        graphicsDevice* device = nullptr;

        struct PooledTexture {
            std::unique_ptr<gpuTexture> texture;
            textureDesc desc;
            uint64_t lastUsedFrame = 0;
            bool isFree = true;
        };

        std::vector<PooledTexture> pool;

    public:
        void initialize(graphicsDevice* dev);
        void destroy();

        gpuTexture* acquire(const textureDesc& desc, const std::string& name);
        
        void release(gpuTexture* texture);
        
        void garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames = 10);
    };

}