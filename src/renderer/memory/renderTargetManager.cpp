#include "renderer/memory/renderTargetManager.h"

namespace renderer {

    renderTargetManager::PooledTexture renderTargetManager::createTextureInternal(const textureDesc& desc, const std::string& name) {
        PooledTexture newPt;
        newPt.texture = std::make_unique<gpuTexture>();
        newPt.desc = desc;
        newPt.isFree = false;

        if (!desc.isDepthStencil) {
            D3D12_CLEAR_VALUE clearVal = {};
            clearVal.Format = desc.format;
            std::copy(std::begin(desc.clearColor), std::end(desc.clearColor), clearVal.Color);
            
            newPt.texture->createTexture2DWithViews(
                device->getNativeDevice(),
                device->getAllocator(),
                registry,
                rtvHeap,
                desc.width, desc.height, 
                desc.format, 
                desc.allowUAV,
                D3D12_RESOURCE_STATE_COMMON, 
                D3D12_RESOURCE_FLAG_NONE,
                &clearVal
            );
        } else {
            newPt.texture->createDepthWithViews(
                device->getNativeDevice(),
                device->getAllocator(),
                nullptr,
                desc.width, desc.height, desc.format
            );
        }
        
        newPt.texture->setName(name);
        return newPt;
    }

    void renderTargetManager::initialize(graphicsDevice* dev, poolDescriptorAllocator* rtvAllocator, bindlessRegistry* bindlessReg) {
        device = dev;
        rtvHeap = rtvAllocator;
        registry = bindlessReg;
    }

    void renderTargetManager::destroy() {
        clearAll();
    }

    void renderTargetManager::clearAll() {
        texturePool.clear(); 
        bufferPool.clear();
    }

    void renderTargetManager::clearPersistent() {
        texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(), [&](PooledTexture& pt) {
            return pt.isPersistent;
        }), texturePool.end());
    }

    void renderTargetManager::garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames) {
        texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(), [&](PooledTexture& pt) {
            return pt.isFree && !pt.isPersistent && (currentFrame - pt.lastUsedFrame > maxUnusedFrames);
        }), texturePool.end());

        bufferPool.erase(std::remove_if(bufferPool.begin(), bufferPool.end(), [&](PooledBuffer& pb) {
            return pb.isFree && (currentFrame - pb.lastUsedFrame > maxUnusedFrames);
        }), bufferPool.end());
    }
    // ==========================================

    managedRenderTarget renderTargetManager::acquire(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (pt.isFree && !pt.isPersistent && pt.desc == desc) {
                pt.isFree = false;
                pt.texture->setName(name);
                return { pt.texture.get(), pt.texture->getRtv(), pt.texture->getSrv(), pt.texture->getUav() }; 
            }
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        managedRenderTarget result = { newPt.texture.get(), newPt.texture->getRtv(), newPt.texture->getSrv(), newPt.texture->getUav() };
        texturePool.push_back(std::move(newPt));
        
        return result;
    }

    managedRenderTarget renderTargetManager::getPersistentTarget(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (pt.isPersistent && pt.texture->getName() == name) {
                return { pt.texture.get(), pt.texture->getRtv(), pt.texture->getSrv(), pt.texture->getUav() };
            }
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        newPt.isPersistent = true;
        
        managedRenderTarget result = { newPt.texture.get(), newPt.texture->getRtv(), newPt.texture->getSrv(), newPt.texture->getUav() };
        texturePool.push_back(std::move(newPt));
        
        return result;
    }

    void renderTargetManager::release(gpuTexture* texture) {
        if (!texture) return;
        for (auto& pt : texturePool) {
            if (pt.texture.get() == texture) {
                pt.isFree = true;
                pt.lastUsedFrame = device->getFrameIndex();
                return;
            }
        }
    }

    managedBuffer renderTargetManager::acquireBuffer(const bufferDesc& desc, const std::string& name) {
        for (auto& pb : bufferPool) {
            if (pb.isFree && pb.desc == desc) {
                pb.isFree = false;
                pb.buffer->setName(name);
                return { pb.buffer.get(), pb.buffer->getSrv(), pb.buffer->getUav() }; 
            }
        }

        PooledBuffer newPb;
        newPb.buffer = std::make_unique<gpuBuffer>();
        newPb.desc = desc;
        newPb.isFree = false;

        size_t bufferSize = static_cast<size_t>(desc.numElements) * desc.elementStride;
        
        newPb.buffer->createWithViews(
            device->getNativeDevice(),
            device->getAllocator(),
            registry,
            bufferSize,
            desc.elementStride,
            desc.isUAV,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON
        );
        newPb.buffer->setName(name);

        managedBuffer result = { newPb.buffer.get(), newPb.buffer->getSrv(), newPb.buffer->getUav() };
        bufferPool.push_back(std::move(newPb));
        
        return result;
    }

    void renderTargetManager::releaseBuffer(gpuBuffer* buffer) {
        if (!buffer) return;
        for (auto& pb : bufferPool) {
            if (pb.buffer.get() == buffer) {
                pb.isFree = true;
                pb.lastUsedFrame = device->getFrameIndex();
                return;
            }
        }
    }
}