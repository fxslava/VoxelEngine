#pragma once
#include "graphics/graphicsDevice.h"
#include "graphics/gpuTexture.h"
#include "graphics/textureDesc.h"
#include "graphics/poolDescriptorAllocator.h"
#include <vector>
#include <memory>
#include <string>

namespace graphics {
    
    struct managedRenderTarget {
        gpuTexture* texture = nullptr;
        descriptorHandle rtv;
        descriptorHandle srv;
    };

    class renderTargetManager {
    private:
        graphicsDevice* device = nullptr;
        poolDescriptorAllocator* rtvHeap = nullptr;
        poolDescriptorAllocator* srvHeap = nullptr;

        struct PooledTexture {
            std::unique_ptr<gpuTexture> texture;
            textureDesc desc;
            
            descriptorHandle rtv;
            descriptorHandle srv;
            
            uint64_t lastUsedFrame = 0;
            bool isFree = true;
        };

        std::vector<PooledTexture> pool;

    public:
        void initialize(graphicsDevice* dev, poolDescriptorAllocator* rtvAllocator, poolDescriptorAllocator* srvAllocator);
        void destroy();

        managedRenderTarget acquire(const textureDesc& desc, const std::string& name);
        
        void release(gpuTexture* texture);
        void garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames = 10);
    };

}