#include "core/assetManager.h"
#include "core/hash.h"
#include <iostream>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace core {

    void AssetManager::initialize(rhi::graphicsDevice* dev, rhi::stagingManager* st, uint32_t fallbackTexIdx) {
        device = dev;
        stager = st;
        fallbackTextureIndex = fallbackTexIdx;
    }

    void AssetManager::destroy() {
        std::lock_guard<std::mutex> lock(cacheMutex);
        assetCache.clear();
    }

    std::shared_ptr<AssetHandle> AssetManager::registerProceduralAsset(
        const std::string& uri, std::unique_ptr<rhi::gpuTexture> texture, uint32_t texBindlessIndex,
        std::unique_ptr<rhi::gpuBuffer> vb, std::unique_ptr<rhi::gpuBuffer> ib, 
        uint32_t vbIndex, uint32_t ibIndex, uint32_t indexCount) 
    {
        size_t uriHash = 0;
        core::hash_combine(uriHash, std::wstring(uri.begin(), uri.end())); 
        uint64_t id = static_cast<uint64_t>(uriHash);

        auto handle = std::make_shared<AssetHandle>();
        handle->uri = uri;
        handle->id = id;
        handle->state = AssetState::Ready;
        
        handle->texture = std::move(texture);
        handle->textureIndex = texBindlessIndex;
        
        handle->vertexBuffer = std::move(vb);
        handle->indexBuffer = std::move(ib);
        handle->vbIndex = vbIndex;
        handle->ibIndex = ibIndex;
        handle->indexCount = indexCount;

        std::lock_guard<std::mutex> lock(cacheMutex);
        assetCache[id] = handle;
        
        return handle;
    }

    std::shared_ptr<AssetHandle> AssetManager::getAsset(const std::string& uri) {
        size_t uriHash = 0;
        core::hash_combine(uriHash, std::wstring(uri.begin(), uri.end())); 
        uint64_t id = static_cast<uint64_t>(uriHash);

        std::lock_guard<std::mutex> lock(cacheMutex);
        auto it = assetCache.find(id);
        return (it != assetCache.end()) ? it->second : nullptr;
    }

    void AssetManager::workerLoadTexture(std::string uri, std::shared_ptr<AssetHandle> handle) {
        std::string filepath = uri;
        const std::string prefix = "file://";
        if (uri.find(prefix) == 0) {
            filepath = uri.substr(prefix.length());
        }

        int width, height, channels;
        stbi_uc* pixels = stbi_load(filepath.c_str(), &width, &height, &channels, 4); 
        
        if (!pixels) {
            std::cerr << "[AssetManager] Failed to load texture: " << filepath << std::endl;
            handle->state = AssetState::Failed;
            return;
        }

        GPUUploadTask task;
        task.handle = handle;
        task.width = width;
        task.height = height;
        task.channels = 4;
        task.isTexture = true;
        
        size_t dataSize = width * height * 4;
        task.rawData.assign(pixels, pixels + dataSize);
        stbi_image_free(pixels);

        handle->state = AssetState::UploadingGPU;

        {
            std::lock_guard<std::mutex> lock(uploadMutex);
            uploadQueue.push_back(std::move(task));
        }
    }

    std::shared_ptr<AssetHandle> AssetManager::loadTextureAsync(const std::string& uri) {
        size_t uriHash = 0;
        core::hash_combine(uriHash, std::wstring(uri.begin(), uri.end())); 
        uint64_t id = static_cast<uint64_t>(uriHash);

        std::lock_guard<std::mutex> lock(cacheMutex);

        auto it = assetCache.find(id);
        if (it != assetCache.end()) {
            return it->second;
        }

        auto handle = std::make_shared<AssetHandle>();
        handle->uri = uri;
        handle->id = id;
        handle->textureIndex = fallbackTextureIndex;
        handle->state = AssetState::LoadingCPU;

        assetCache[id] = handle;

        std::thread(&AssetManager::workerLoadTexture, this, uri, handle).detach();

        return handle;
    }

    void AssetManager::update() {
        std::vector<GPUUploadTask> tasksToProcess;
        
        {
            std::lock_guard<std::mutex> lock(uploadMutex);
            if (uploadQueue.empty()) return;
            tasksToProcess = std::move(uploadQueue);
        }

        for (auto& task : tasksToProcess) {
            if (task.handle->state == AssetState::Failed) continue;

            if (task.isTexture) {
                task.handle->texture = std::make_unique<rhi::gpuTexture>();
                task.handle->texture->createTexture2D(device->getAllocator(), task.width, task.height, DXGI_FORMAT_R8G8B8A8_UNORM);
                
                stager->uploadTexture(task.handle->texture.get(), task.rawData.data(), task.width, task.height, task.channels);
                stager->submitAndWait();

                rhi::bindlessIndex bIndex = device->getRegistry()->allocate();
                device->getRegistry()->createSrvTexture2D(device->getNativeDevice(), task.handle->texture->getNative(), task.handle->texture->getFormat(), bIndex);
                
                task.handle->textureIndex = bIndex.index;
            }

            task.handle->state = AssetState::Ready;
            std::cout << "[AssetManager] Asset Ready: " << task.handle->uri << std::endl;
        }
    }

    void AssetManager::garbageCollect() {
        std::lock_guard<std::mutex> lock(cacheMutex);
        
        for (auto it = assetCache.begin(); it != assetCache.end();) {
            if (it->second.use_count() == 1) {
                std::cout << "[AssetManager] Garbage Collecting: " << it->second->uri << std::endl;
                
                if (it->second->textureIndex != fallbackTextureIndex) {
                    rhi::bindlessIndex idx; idx.index = it->second->textureIndex;
                    device->getRegistry()->free(idx);
                }
                
                it = assetCache.erase(it);
            } else {
                ++it;
            }
        }
    }
}