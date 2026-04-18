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
        cgltf_accessor* tanAcc = nullptr;

        for (cgltf_size i = 0; i < primitive->attributes_count; ++i) {
            if (primitive->attributes[i].type == cgltf_attribute_type_position) posAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_texcoord) uvAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_normal) normAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_tangent) tanAcc = primitive->attributes[i].data; // [NEW] Находим тангенсы
        }

        // 3. Собираем Fat Vertex
        if (posAcc) {
            vertices.resize(posAcc->count);

            float minX = 3.402823466e+38F, minY = 3.402823466e+38F, minZ = 3.402823466e+38F;
            float maxX = -3.402823466e+38F, maxY = -3.402823466e+38F, maxZ = -3.402823466e+38F;

            for (size_t i = 0; i < posAcc->count; ++i) {
                cgltf_accessor_read_float(posAcc, i, &vertices[i].position.x, 3);

                float vx = vertices[i].position.x;
                float vy = vertices[i].position.y;
                float vz = vertices[i].position.z;
                
                if (vx < minX) minX = vx; if (vy < minY) minY = vy; if (vz < minZ) minZ = vz;
                if (vx > maxX) maxX = vx; if (vy > maxY) maxY = vy; if (vz > maxZ) maxZ = vz;

                vertices[i].color = {1.0f, 1.0f, 1.0f, 1.0f}; // Белый цвет по дефолту
                
                if (uvAcc) cgltf_accessor_read_float(uvAcc, i, &vertices[i].uv.x, 2);
                if (normAcc) cgltf_accessor_read_float(normAcc, i, &vertices[i].normal.x, 3);
                
                // [NEW] Читаем 3 компоненты тангенса (игнорируя 4-й знак битангенса, если он есть)
                if (tanAcc) {
                    cgltf_accessor_read_float(tanAcc, i, &vertices[i].tangent.x, 3);
                } else {
                    // Фолбэк на случай, если 3D-художник забыл экспортировать тангенсы в glTF
                    vertices[i].tangent = { 1.0f, 0.0f, 0.0f }; 
                }
            }

            handle->aabbMin = { minX, minY, minZ };
            handle->aabbMax = { maxX, maxY, maxZ };
        }

        // 4. [NEW] ВЫЧИСЛЯЕМ ТАНГЕНСЫ, если их не было в файле
        if (!tanAcc && !indices.empty() && uvAcc && normAcc) {
            // Проходим по каждому треугольнику
            for (size_t i = 0; i < indices.size(); i += 3) {
                uint32_t i0 = indices[i];
                uint32_t i1 = indices[i + 1];
                uint32_t i2 = indices[i + 2];

                auto& v0 = vertices[i0];
                auto& v1 = vertices[i1];
                auto& v2 = vertices[i2];

                // Векторы сторон треугольника
                float e1x = v1.position.x - v0.position.x;
                float e1y = v1.position.y - v0.position.y;
                float e1z = v1.position.z - v0.position.z;

                float e2x = v2.position.x - v0.position.x;
                float e2y = v2.position.y - v0.position.y;
                float e2z = v2.position.z - v0.position.z;

                // Разницы UV координат
                float du1 = v1.uv.x - v0.uv.x;
                float dv1 = v1.uv.y - v0.uv.y;
                float du2 = v2.uv.x - v0.uv.x;
                float dv2 = v2.uv.y - v0.uv.y;

                float det = (du1 * dv2 - du2 * dv1);
                float f = (det == 0.0f) ? 0.0f : 1.0f / det;

                // Вычисляем сам тангенс
                float tx = f * (dv2 * e1x - dv1 * e2x);
                float ty = f * (dv2 * e1y - dv1 * e2y);
                float tz = f * (dv2 * e1z - dv1 * e2z);

                // Плюсуем его ко всем трем вершинам (позже мы их усредним)
                v0.tangent.x += tx; v0.tangent.y += ty; v0.tangent.z += tz;
                v1.tangent.x += tx; v1.tangent.y += ty; v1.tangent.z += tz;
                v2.tangent.x += tx; v2.tangent.y += ty; v2.tangent.z += tz;
            }

            // Усредняем, ортогонализируем (Грам-Шмидт) и нормализуем
            for (auto& v : vertices) {
                float nx = v.normal.x, ny = v.normal.y, nz = v.normal.z;
                float tx = v.tangent.x, ty = v.tangent.y, tz = v.tangent.z;

                // Скалярное произведение N * T
                float dotNT = nx * tx + ny * ty + nz * tz;

                // Делаем тангенс строго перпендикулярным нормали
                tx -= nx * dotNT;
                ty -= ny * dotNT;
                tz -= nz * dotNT;

                // Нормализуем длину вектора
                float len = std::sqrt(tx * tx + ty * ty + tz * tz);
                if (len > 0.0001f) {
                    v.tangent.x = tx / len;
                    v.tangent.y = ty / len;
                    v.tangent.z = tz / len;
                } else {
                    v.tangent = { 1.0f, 0.0f, 0.0f }; // Фолбэк для вырожденных вершин
                }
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

                DXGI_FORMAT fmt = (task.format == DXGI_FORMAT_UNKNOWN) ? DXGI_FORMAT_R8G8B8A8_UNORM : task.format;

                uint16_t mipLevels = static_cast<uint16_t>(std::floor(std::log2(std::max(task.width, task.height)))) + 1;

                // [NEW] 2. Используем RAII: текстура сама создаст себе SRV и массив UAV для каждого мипа!
                task.handle->texture->createTexture2DWithViews(
                    device->getNativeDevice(),
                    device->getAllocator(),
                    device->getRegistry(),
                    nullptr, // Нам не нужен RTV
                    task.width, task.height, 
                    fmt, 
                    true, // createUAV = true (Обязательно для Compute Shader'а!)
                    D3D12_RESOURCE_STATE_COMMON, 
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, // Разрешаем запись из Compute Shader
                    nullptr, 
                    mipLevels,
                    task.isShared
                );
                
                // 3. Загружаем нулевой мип из оперативной памяти
                stager->uploadTexture(task.handle->texture.get(), task.rawData.data(), task.width, task.height, task.channels);
                
                // [NEW] 4. Генерируем остальные мипы на GPU
                stager->generateMips(task.handle->texture.get());

                // 5. Ждем завершения (пока синхронно)
                stager->submitAndWait();

                // [ИЗМЕНЕНО] 6. Просто берем готовый индекс из текстуры!
                // (Старый код ручного создания SRV удален)
                task.handle->textureIndex = task.handle->texture->getSrv().index;}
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

        // [NEW] Проверяем, не загрузились ли ресурсы, ожидающие вокселизацию
        {
            std::lock_guard<std::mutex> lk(m_voxelPendingMutex);
            for (auto it = m_voxelPending.begin(); it != m_voxelPending.end(); ) {
                auto& req = it->second;
                
                if (req.handle->state.load() == AssetState::Ready) {
                    // Текстура готова! Запускаем асинхронную вокселизацию на GPU
                    req.voxelizer->voxelizeHeightmap(req.heightmapTex, req.opts);
                    it = m_voxelPending.erase(it);
                } 
                else if (req.handle->state.load() == AssetState::Failed) {
                    // Если загрузка сломалась, удаляем заявку, чтобы не висела вечно
                    it = m_voxelPending.erase(it);
                } 
                else { 
                    ++it; // Все еще грузится, ждем следующего кадра
                }
            }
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

    // ==========================================
    // HEIGHTMAP LOADER
    // ==========================================
    std::shared_ptr<AssetHandle> AssetManager::loadHeightmapAsync(const std::string& uri, uint32_t width, uint32_t height) {
        size_t uriHash = 0;
        core::hash_combine(uriHash, std::wstring(uri.begin(), uri.end())); 
        uint64_t id = static_cast<uint64_t>(uriHash);

        std::lock_guard<std::mutex> lock(cacheMutex);
        auto it = assetCache.find(id);
        if (it != assetCache.end()) return it->second;

        auto handle = std::make_shared<AssetHandle>();
        handle->uri = uri;
        handle->id = id;
        handle->textureIndex = fallbackTextureIndex;
        handle->state = AssetState::LoadingCPU;

        assetCache[id] = handle;
        std::thread(&AssetManager::workerLoadHeightmap, this, uri, handle, width, height).detach();
        return handle;
    }

    void AssetManager::workerLoadHeightmap(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t width, uint32_t height) {
        std::string filepath = uri;
        const std::string prefix = "file://";
        if (uri.find(prefix) == 0) filepath = uri.substr(prefix.length());

        std::ifstream file(filepath, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            std::cerr << "[AssetManager] Failed to open heightmap: " << filepath << std::endl;
            handle->state = AssetState::Failed;
            return;
        }

        size_t fileSize = file.tellg();
        file.seekg(0);

        std::vector<float> heightData(width * height);
        file.read(reinterpret_cast<char*>(heightData.data()), fileSize);
        file.close();

        // Нормализация (0.0 -> 1.0)
        float minH = heightData[0], maxH = heightData[0];
        for (float h : heightData) {
            if (h < minH) minH = h;
            if (h > maxH) maxH = h;
        }
        for (float& h : heightData) {
            h = (h - minH) / (maxH - minH);
        }

        handle->aabbMin = { 0.0f, minH, 0.0f };
        handle->aabbMax = { 0.0f, maxH, 0.0f };

        GPUUploadTask task;
        task.handle = handle;
        task.isTexture = true;
        task.isShared = true;
        task.width = width;
        task.height = height;
        task.channels = 4; // float = 4 байта
        task.format = DXGI_FORMAT_R32_FLOAT; 

        size_t dataSize = width * height * sizeof(float);
        task.rawData.resize(dataSize);
        memcpy(task.rawData.data(), heightData.data(), dataSize);

        handle->state = AssetState::UploadingGPU;

        {
            std::lock_guard<std::mutex> lock(uploadMutex);
            uploadQueue.push_back(std::move(task));
        }
    }

    // ==========================================
    // GRID GENERATOR
    // ==========================================
    std::shared_ptr<AssetHandle> AssetManager::loadGridAsync(const std::string& uri, uint32_t sizeX, uint32_t sizeZ, float width, float depth) {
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
        std::thread(&AssetManager::workerCreateGrid, this, uri, handle, sizeX, sizeZ, width, depth).detach();
        return handle;
    }

    void AssetManager::workerCreateGrid(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t sizeX, uint32_t sizeZ, float width, float depth) {
        std::vector<renderer::vertex> vertices;
        std::vector<uint32_t> indices;

        float halfW = width * 0.5f, halfD = depth * 0.5f;
        float dx = width / (sizeX - 1), dz = depth / (sizeZ - 1);
        float du = 1.0f / (sizeX - 1), dv = 1.0f / (sizeZ - 1);

        vertices.reserve(sizeX * sizeZ);
        for (uint32_t i = 0; i < sizeZ; ++i) {
            float z = halfD - i * dz;
            for (uint32_t j = 0; j < sizeX; ++j) {
                float x = -halfW + j * dx;
                renderer::vertex v;
                v.position = { x, 0.0f, z };
                v.normal = { 0.0f, 1.0f, 0.0f };
                v.tangent = { 1.0f, 0.0f, 0.0f };
                v.color = { 1.0f, 1.0f, 1.0f, 1.0f };
                v.uv = { j * du, 1.0f - (i * dv) };
                vertices.push_back(v);
            }
        }

        indices.reserve((sizeX - 1) * (sizeZ - 1) * 6);
        for (uint32_t i = 0; i < sizeZ - 1; ++i) {
            for (uint32_t j = 0; j < sizeX - 1; ++j) {
                indices.push_back(i * sizeX + j);
                indices.push_back(i * sizeX + j + 1);
                indices.push_back((i + 1) * sizeX + j);
                indices.push_back((i + 1) * sizeX + j);
                indices.push_back(i * sizeX + j + 1);
                indices.push_back((i + 1) * sizeX + j + 1);
            }
        }

        handle->aabbMin = { -halfW, 0.0f, -halfD };
        handle->aabbMax = {  halfW, 0.0f,  halfD };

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

    void AssetManager::requestVoxelization(
        std::shared_ptr<AssetHandle>  handle,
        compute::svo::Voxelizer* voxelizer,
        CUtexObject                   heightmapTex,
        compute::svo::VoxelizeOptions opts) 
    {
        if (!handle || !voxelizer) return;
        
        std::lock_guard<std::mutex> lk(m_voxelPendingMutex);
        m_voxelPending[handle->id] = {handle, voxelizer, opts, heightmapTex};
    }
}