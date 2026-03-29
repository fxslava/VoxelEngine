#include "graphics/renderTargetManager.h"

namespace graphics {

    void renderTargetManager::initialize(graphicsDevice* dev, poolDescriptorAllocator* rtvAllocator, bindlessRegistry* bindlessReg) {
        device = dev;
        rtvHeap = rtvAllocator;
        registry = bindlessReg;
    }

    void renderTargetManager::destroy() {
        for (auto& pt : pool) {
            if (pt.rtv.isValid()) rtvHeap->free(pt.rtv);
            if (pt.srv.isValid()) registry->free(pt.srv);
        }
        pool.clear(); 
    }

    managedRenderTarget renderTargetManager::acquire(const textureDesc& desc, const std::string& name) {
        for (auto& pt : pool) {
            if (pt.isFree && pt.desc == desc) {
                pt.isFree = false;
                pt.texture->setName(name);
                return { pt.texture.get(), pt.rtv, pt.srv }; 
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
                device->getAllocator(), desc.width, desc.height, 
                desc.format, D3D12_RESOURCE_STATE_COMMON, 
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &clearVal
            );
        }
        
        newPt.texture->setName(name);

        if (rtvHeap && !desc.isDepthStencil) {
            D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
            rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            rtvDesc.Format = desc.format;
            newPt.rtv = rtvHeap->allocate();
            device->getNativeDevice()->CreateRenderTargetView(newPt.texture->getNative(), &rtvDesc, newPt.rtv.cpuHandle);
        }

        if (registry && !desc.isDepthStencil) {
            newPt.srv = registry->allocate();
            registry->createSrvTexture2D(device->getNativeDevice(), newPt.texture->getNative(), desc.format, newPt.srv);
        }
        
        managedRenderTarget result = { newPt.texture.get(), newPt.rtv, newPt.srv };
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
        pool.erase(std::remove_if(pool.begin(), pool.end(), [&](PooledTexture& pt) {
            if (pt.isFree && (currentFrame - pt.lastUsedFrame > maxUnusedFrames)) {
                if (pt.rtv.isValid()) rtvHeap->free(pt.rtv);
                if (pt.srv.isValid()) registry->free(pt.srv);
                return true; 
            }
            return false;
        }), pool.end());
    }
}