#include "renderer/memory/renderTargetManager.h"

namespace renderer {

    renderTargetManager::PooledTexture renderTargetManager::createTextureInternal(const textureDesc& desc, const std::string& name) {
        PooledTexture newPt;
        newPt.texture = std::make_unique<gpuTexture>();
        newPt.desc = desc;
        newPt.isFree = false;

        D3D12_CLEAR_VALUE clearVal = {};
        clearVal.Format = desc.format;

        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
        if (!desc.isDepthStencil) flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (desc.allowUAV) flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (!desc.isDepthStencil) {
            std::copy(std::begin(desc.clearColor), std::end(desc.clearColor), clearVal.Color);
            newPt.texture->createTexture2D(
                device->getAllocator(), desc.width, desc.height, 
                desc.format, D3D12_RESOURCE_STATE_COMMON, 
                flags, &clearVal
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
            
            if (desc.allowUAV) {
                newPt.uav = registry->allocate();
                registry->createUavTexture2D(device->getNativeDevice(), newPt.texture->getNative(), desc.format, newPt.uav);
            }
        }
        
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
        for (auto& pt : texturePool) {
            if (pt.rtv.isValid()) rtvHeap->free(pt.rtv);
            if (pt.srv.isValid()) registry->free(pt.srv);
            if (pt.uav.isValid()) registry->free(pt.uav);
        }
        texturePool.clear(); 

        for (auto& pb : bufferPool) {
            if (pb.srv.isValid()) registry->free(pb.srv);
            if (pb.uav.isValid()) registry->free(pb.uav);
        }
        bufferPool.clear();
    }

    managedRenderTarget renderTargetManager::acquire(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (pt.isFree && !pt.isPersistent && pt.desc == desc) {
                pt.isFree = false;
                pt.texture->setName(name);
                return { pt.texture.get(), pt.rtv, pt.srv, pt.uav }; 
            }
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        managedRenderTarget result = { newPt.texture.get(), newPt.rtv, newPt.srv, newPt.uav };
        texturePool.push_back(std::move(newPt));
        
        return result;
    }

    managedRenderTarget renderTargetManager::getPersistentTarget(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (pt.isPersistent && pt.texture->getName() == name) {
                return { pt.texture.get(), pt.rtv, pt.srv, pt.uav };
            }
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        newPt.isPersistent = true;
        
        managedRenderTarget result = { newPt.texture.get(), newPt.rtv, newPt.srv, newPt.uav };
        texturePool.push_back(std::move(newPt));
        
        return result;
    }

    void renderTargetManager::clearPersistent() {
        texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(), [&](PooledTexture& pt) {
            if (pt.isPersistent) {
                if (pt.rtv.isValid()) rtvHeap->free(pt.rtv);
                if (pt.srv.isValid()) registry->free(pt.srv);
                if (pt.uav.isValid()) registry->free(pt.uav);
                return true; 
            }
            return false;
        }), texturePool.end());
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
                return { pb.buffer.get(), pb.srv, pb.uav }; 
            }
        }

        PooledBuffer newPb;
        newPb.buffer = std::make_unique<gpuBuffer>();
        newPb.desc = desc;
        newPb.isFree = false;

        size_t bufferSize = static_cast<size_t>(desc.numElements) * desc.elementStride;
        
        D3D12_RESOURCE_FLAGS flags = desc.isUAV ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

        newPb.buffer->create(
            device->getAllocator(), 
            bufferSize, 
            D3D12_HEAP_TYPE_DEFAULT, 
            D3D12_RESOURCE_STATE_COMMON, 
            flags
        );
        newPb.buffer->setName(name);

        if (registry) {
            newPb.srv = registry->allocate();
            registry->createSrvBuffer(device->getNativeDevice(), newPb.buffer->getNative(), desc.numElements, desc.elementStride, newPb.srv);

            if (desc.isUAV) {
                newPb.uav = registry->allocate();
                registry->createUavBuffer(device->getNativeDevice(), newPb.buffer->getNative(), desc.numElements, desc.elementStride, newPb.uav);
            }
        }

        managedBuffer result = { newPb.buffer.get(), newPb.srv, newPb.uav };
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

    void renderTargetManager::garbageCollect(uint64_t currentFrame, uint64_t maxUnusedFrames) {
        texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(), [&](PooledTexture& pt) {
            if (pt.isFree && !pt.isPersistent && (currentFrame - pt.lastUsedFrame > maxUnusedFrames)) {
                if (pt.rtv.isValid()) rtvHeap->free(pt.rtv);
                if (pt.srv.isValid()) registry->free(pt.srv);
                if (pt.uav.isValid()) registry->free(pt.uav);
                return true; 
            }
            return false;
        }), texturePool.end());

        bufferPool.erase(std::remove_if(bufferPool.begin(), bufferPool.end(), [&](PooledBuffer& pb) {
            if (pb.isFree && (currentFrame - pb.lastUsedFrame > maxUnusedFrames)) {
                if (pb.srv.isValid()) registry->free(pb.srv);
                if (pb.uav.isValid()) registry->free(pb.uav);
                return true; 
            }
            return false;
        }), bufferPool.end());
    }
}