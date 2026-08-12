#include "rhi/memory/renderTargetManager.h"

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

    renderTargetManager::PooledBuffer renderTargetManager::createBufferInternal(const bufferDesc& desc, const std::string& name) {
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
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_NONE,
            desc.isShared
        );
        newPb.buffer->setName(name);
        return newPb;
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

        bufferPool.erase(std::remove_if(bufferPool.begin(), bufferPool.end(), [&](PooledBuffer& pb) {
            return pb.isPersistent;
        }), bufferPool.end());
    }

    void renderTargetManager::garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames) {
        texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(), [&](PooledTexture& pt) {
            return pt.isFree && !pt.isPersistent && (currentFrame - pt.lastUsedFrame > maxUnusedFrames);
        }), texturePool.end());

        bufferPool.erase(std::remove_if(bufferPool.begin(), bufferPool.end(), [&](PooledBuffer& pb) {
            return pb.isFree && !pb.isPersistent && (currentFrame - pb.lastUsedFrame > maxUnusedFrames);
        }), bufferPool.end());
    }
    // ==========================================

    gpuTexture* renderTargetManager::acquire(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (pt.isFree && !pt.isPersistent && pt.desc == desc) {
                pt.isFree = false;
                pt.texture->setName(name);
                return pt.texture.get(); 
            }
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        gpuTexture* result = newPt.texture.get();
        texturePool.push_back(std::move(newPt));
        return result;
    }

    gpuTexture* renderTargetManager::getPersistentTarget(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (!pt.isPersistent || pt.texture->getName() != name) continue;

            // Matched by name, but a persistent target is still sized. The TAA
            // histories are looked up this way and are sized to the render
            // resolution, so returning the existing one after that resolution
            // changed hands back a target of the wrong size -- which is bound
            // alongside correctly sized ones and removes the device. Rebuilding
            // in place keeps the name stable for the next lookup.
            if (pt.desc == desc) return pt.texture.get();

            PooledTexture rebuilt = createTextureInternal(desc, name);
            rebuilt.isPersistent = true;
            pt = std::move(rebuilt);
            return pt.texture.get();
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        newPt.isPersistent = true;
        gpuTexture* result = newPt.texture.get();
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

    gpuBuffer* renderTargetManager::acquireBuffer(const bufferDesc& desc, const std::string& name) {
        for (auto& pb : bufferPool) {
            if (pb.isFree && !pb.isPersistent && pb.desc == desc) {
                pb.isFree = false;
                pb.buffer->setName(name);
                return pb.buffer.get(); 
            }
        }

        PooledBuffer newPb = createBufferInternal(desc, name);
        gpuBuffer* result = newPb.buffer.get();
        bufferPool.push_back(std::move(newPb));
        return result;
    }

    gpuBuffer* renderTargetManager::getPersistentBuffer(const bufferDesc& desc, const std::string& name) {
        for (auto& pb : bufferPool) {
            if (pb.isPersistent && pb.buffer->getName() == name) {
                return pb.buffer.get();
            }
        }

        PooledBuffer newPb = createBufferInternal(desc, name);
        newPb.isPersistent = true;
        gpuBuffer* result = newPb.buffer.get();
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