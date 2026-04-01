#include "renderer/vertex.h"
#include "assets/assetManager.h"
#include "core/hash.h"
#include <iostream>
#include <fstream>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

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

    std::shared_ptr<AssetHandle> AssetManager::loadMeshAsync(const std::string& uri) {
        size_t uriHash = 0;
        core::hash_combine(uriHash, std::wstring(uri.begin(), uri.end())); 
        uint64_t id = static_cast<uint64_t>(uriHash);

        std::lock_guard<std::mutex> lock(cacheMutex);
        auto it = assetCache.find(id);
        if (it != assetCache.end()) return it->second;

        auto handle = std::make_shared<AssetHandle>();
        handle->uri = uri;
        handle->id = id;
        handle->state = AssetState::LoadingCPU;

        assetCache[id] = handle;

        // Запускаем фоновый парсинг меша
        std::thread(&AssetManager::workerLoadGLTF, this, uri, handle).detach();

        return handle; 
    }

    void AssetManager::workerLoadGLTF(std::string uri, std::shared_ptr<AssetHandle> handle) {
        std::string filepath = uri;
        const std::string prefix = "file://";
        if (uri.find(prefix) == 0) filepath = uri.substr(prefix.length());

        cgltf_options options = {};
        cgltf_data* data = nullptr;
        
        // Читаем JSON и бинарные .bin файлы
        if (cgltf_parse_file(&options, filepath.c_str(), &data) != cgltf_result_success ||
            cgltf_load_buffers(&options, data, filepath.c_str()) != cgltf_result_success) {
            std::cerr << "[AssetManager] Failed to load glTF: " << filepath << std::endl;
            handle->state = AssetState::Failed;
            if (data) cgltf_free(data);
            return;
        }

        // Берем первый меш и первый примитив (пока делаем просто!)
        if (data->meshes_count == 0 || data->meshes[0].primitives_count == 0) {
            cgltf_free(data);
            handle->state = AssetState::Failed;
            return;
        }

        cgltf_primitive* primitive = &data->meshes[0].primitives[0];

        std::vector<renderer::vertex> vertices;
        std::vector<uint32_t> indices;

        // 1. Извлекаем индексы
        if (primitive->indices != nullptr) {
            size_t iCount = primitive->indices->count;
            indices.resize(iCount);
            for (size_t i = 0; i < iCount; ++i) {
                // cgltf сам разберется, там uint16 или uint32, и вернет нам size_t
                indices[i] = static_cast<uint32_t>(cgltf_accessor_read_index(primitive->indices, i));
            }
        }

        // 2. Ищем атрибуты вершин
        cgltf_accessor* posAcc = nullptr;
        cgltf_accessor* uvAcc = nullptr;
        cgltf_accessor* normAcc = nullptr;

        for (cgltf_size i = 0; i < primitive->attributes_count; ++i) {
            if (primitive->attributes[i].type == cgltf_attribute_type_position) posAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_texcoord) uvAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_normal) normAcc = primitive->attributes[i].data;
        }

        // 3. Собираем Fat Vertex
        if (posAcc) {
            vertices.resize(posAcc->count);
            for (size_t i = 0; i < posAcc->count; ++i) {
                cgltf_accessor_read_float(posAcc, i, &vertices[i].position.x, 3);
                vertices[i].color = {1.0f, 1.0f, 1.0f, 1.0f}; // Белый цвет по дефолту
                
                if (uvAcc) cgltf_accessor_read_float(uvAcc, i, &vertices[i].uv.x, 2);
                if (normAcc) cgltf_accessor_read_float(normAcc, i, &vertices[i].normal.x, 3);
            }
        }

        cgltf_free(data);

        // 4. Пакуем в GPUUploadTask
        GPUUploadTask task;
        task.handle = handle;
        task.isTexture = false;
        task.vertexStride = sizeof(renderer::vertex);
        task.indexCount = static_cast<uint32_t>(indices.size());

        size_t vSize = vertices.size() * sizeof(renderer::vertex);
        size_t iSize = indices.size() * sizeof(uint32_t);

        task.rawData.resize(vSize);
        memcpy(task.rawData.data(), vertices.data(), vSize);

        task.indexData.resize(iSize);
        memcpy(task.indexData.data(), indices.data(), iSize);

        handle->state = AssetState::UploadingGPU;

        {
            std::lock_guard<std::mutex> lock(uploadMutex);
            uploadQueue.push_back(std::move(task));
        }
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
            else { // --- ОБРАБОТКА МЕШЕЙ ---
                auto vb = std::make_unique<rhi::gpuBuffer>();
                auto ib = std::make_unique<rhi::gpuBuffer>();

                vb->create(device->getAllocator(), task.rawData.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                ib->create(device->getAllocator(), task.indexData.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

                stager->uploadBuffer(vb.get(), task.rawData.data(), task.rawData.size());
                stager->uploadBuffer(ib.get(), task.indexData.data(), task.indexData.size());
                
                stager->submitAndWait(); // Ждем окончания копирования в VRAM

                // Создаем Bindless SRV для нового меша
                rhi::bindlessRegistry* reg = device->getRegistry();
                rhi::bindlessIndex vIdx = reg->allocate();
                rhi::bindlessIndex iIdx = reg->allocate();

                uint32_t vertexCount = static_cast<uint32_t>(task.rawData.size() / task.vertexStride);
                reg->createSrvBuffer(device->getNativeDevice(), vb->getNative(), vertexCount, task.vertexStride, vIdx);
                reg->createSrvBuffer(device->getNativeDevice(), ib->getNative(), task.indexCount, sizeof(uint32_t), iIdx);

                // Заполняем Handle
                task.handle->vertexBuffer = std::move(vb);
                task.handle->indexBuffer = std::move(ib);

                task.handle->vbView.BufferLocation = task.handle->vertexBuffer->getGpuAddress();
                task.handle->vbView.StrideInBytes = task.vertexStride;
                task.handle->vbView.SizeInBytes = static_cast<UINT>(task.rawData.size());

                task.handle->ibView.BufferLocation = task.handle->indexBuffer->getGpuAddress();
                task.handle->ibView.Format = DXGI_FORMAT_R32_UINT;
                task.handle->ibView.SizeInBytes = static_cast<UINT>(task.indexData.size());

                task.handle->indexCount = task.indexCount;

                // Атомарно обновляем индексы (в этот момент меш "поп-апится" на экране)
                task.handle->vbIndex = vIdx.index;
                task.handle->ibIndex = iIdx.index;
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

    std::vector<uint8_t> AssetManager::readRawBytesSync(const std::wstring& path) {
            std::ifstream file(path, std::ios::ate | std::ios::binary);
            if (!file.is_open()) {
                return {}; 
            }
            
            size_t fileSize = (size_t)file.tellg();
            std::vector<uint8_t> buffer(fileSize);
            file.seekg(0);
            file.read(reinterpret_cast<char*>(buffer.data()), fileSize);
            file.close();
            
            return buffer;
        }
}