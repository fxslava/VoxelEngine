#pragma once
#include "rhi/device/graphicsDevice.h"
#include "rhi/resources/gpuTexture.h"
#include "rhi/resources/gpuResource.h"
#include "renderer/memory/textureDesc.h"
#include "renderer/memory/bufferDesc.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include <vector>
#include <memory>
#include <string>

namespace renderer {
    using namespace rhi;
    
    struct managedRenderTarget {
        gpuTexture* texture = nullptr;
        descriptorHandle rtv;
        bindlessIndex srv;
    };

    struct managedBuffer {
        gpuBuffer* buffer = nullptr;
        bindlessIndex srv;
        bindlessIndex uav;
    };

    class renderTargetManager {
    private:
        graphicsDevice* device = nullptr;
        poolDescriptorAllocator* rtvHeap = nullptr;
        bindlessRegistry* registry = nullptr;

        struct PooledTexture {
            std::unique_ptr<gpuTexture> texture;
            textureDesc desc;
            
            descriptorHandle rtv;
            bindlessIndex srv;
            
            uint64_t lastUsedFrame = 0;
            bool isFree = true;
        };

        struct PooledBuffer {
            std::unique_ptr<gpuBuffer> buffer;
            bufferDesc desc;
            bindlessIndex srv;
            bindlessIndex uav;
            uint64_t lastUsedFrame = 0;
            bool isFree = true;
        };

        std::vector<PooledTexture> texturePool;
        std::vector<PooledBuffer> bufferPool;

    public:
        void initialize(graphicsDevice* dev, poolDescriptorAllocator* rtvAllocator, bindlessRegistry* bindlessReg);
        void destroy();

        managedRenderTarget acquire(const textureDesc& desc, const std::string& name);
        void release(gpuTexture* texture);

        managedBuffer acquireBuffer(const bufferDesc& desc, const std::string& name);
        void releaseBuffer(gpuBuffer* buffer);

        void garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames = 10);
    };

}