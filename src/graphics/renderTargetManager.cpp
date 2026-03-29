#include "graphics/renderTargetManager.h"

namespace graphics {

    void renderTargetManager::initialize(graphicsDevice* dev) {
        device = dev;
    }

    void renderTargetManager::destroy() {
        pool.clear();
    }

    gpuTexture* renderTargetManager::acquire(const textureDesc& desc, const std::string& name) {
        for (auto& pt : pool) {
            if (pt.isFree && pt.desc == desc) {
                pt.isFree = false;
                pt.texture->setName(name.c_str());
                return pt.texture.get();
            }
        }

        PooledTexture newPt;
        newPt.texture = std::make_unique<gpuTexture>();
        newPt.desc = desc;
        newPt.isFree = false;

        D3D12_CLEAR_VALUE clearVal = {};
        clearVal.Format = desc.format;

        if (!desc.isDepthStencil) {
            std::copy(std::begin(desc.clearColor), std::end(desc.clearColor), clearVal.Color);
            
            newPt.texture->createTexture2D(
                device->getAllocator(), 
                desc.width, desc.height, 
                desc.format, 
                D3D12_RESOURCE_STATE_COMMON, 
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 
                &clearVal
            );
        } else {
            clearVal.DepthStencil.Depth = 1.0f;
            clearVal.DepthStencil.Stencil = 0;
        }
        
        newPt.texture->setName(name.c_str());
        
        gpuTexture* result = newPt.texture.get();
        pool.push_back(std::move(newPt));
        
        return result;
    }

    void renderTargetManager::release(gpuTexture* texture) {
        if (!texture) return;

        for (auto& pt : pool) {
            if (pt.texture.get() == texture) {
                pt.isFree = true;
                pt.lastUsedFrame = device->getFrameIndex();
                return;
            }
        }
    }

    void renderTargetManager::garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames) {
        pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const PooledTexture& pt) {
            return pt.isFree && (currentFrame - pt.lastUsedFrame > maxUnusedFrames);
        }), pool.end());
    }

}