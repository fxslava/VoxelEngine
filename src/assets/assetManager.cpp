#include "geometry/mesh.h"
#include "core/assetInput.h"
#include "renderer/vertex.h"
#include "assets/assetManager.h"
#include "core/hash.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <set>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace core {
    std::vector<std::string> AssetManager::catalogueFiles(const std::string& root) {
        namespace fs = std::filesystem;
        std::set<std::string> paths;
        const fs::path directory = fs::path(root) / "assets";
        std::error_code ec;
        for (fs::recursive_directory_iterator it(directory,fs::directory_options::skip_permission_denied,ec), end;
             it != end; it.increment(ec)) {
            if (it->is_regular_file(ec))
                paths.insert(it->path().lexically_relative(root).generic_string());
        }
#ifdef _WIN32
        wchar_t* env = nullptr;
        size_t length = 0;
        if (!_wdupenv_s(&env,&length,L"ISOLITH_ASSET_MAP") && env) {
            const fs::path manifest(env);
            std::free(env);
            std::ifstream file(manifest);
            std::string line;
            while (std::getline(file,line)) {
                const auto tab = line.find('\t');
                if (tab == std::string::npos) continue;
                auto key = fs::u8path(line.substr(0,tab)).lexically_normal();
                if (!key.empty() && *key.begin() == "assets") paths.insert(key.generic_string());
            }
        }
#endif
        return {paths.begin(),paths.end()};
    }

    void AssetManager::initialize(rhi::graphicsDevice* dev, rhi::stagingManager* st, uint32_t fallbackTexIdx) {
        device = dev;
        stager = st;
        fallbackTextureIndex = fallbackTexIdx;
    }

    void AssetManager::destroy() {
        std::lock_guard<std::mutex> lock(cacheMutex);
        // Wait without holding uploadMutex. A final glTF, thumbnail or
        // heightmap decode can still be publishing while the editor closes.
        for (auto& task : decoders) task.wait();
        decoders.clear();
        {
            std::lock_guard<std::mutex> uploads(uploadMutex);
            for (auto& task : uploadQueue) task.handle->state = AssetState::Failed;
            uploadQueue.clear();
        }
        assetCache.clear();
    }

    template<class Worker,class... Args>
    void AssetManager::decode(Worker worker,const std::shared_ptr<AssetHandle>& handle,Args... args) {
        decoders.erase(std::remove_if(decoders.begin(), decoders.end(), [](auto& task) {
            return task.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        }), decoders.end());
        try {
            decoders.push_back(std::async(std::launch::async, [this,worker,handle,args...] {
                try {
                    (this->*worker)(handle->uri,handle,args...);
                } catch (...) {
                    handle->state = AssetState::Failed;
                    std::cerr << "[AssetManager] Decode failed: " << handle->uri << std::endl;
                }
            }));
        } catch (...) {
            handle->state = AssetState::Failed;
            std::cerr << "[AssetManager] Could not schedule: " << handle->uri << std::endl;
        }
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
        filepath = core::assetInput(filepath).string();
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

        loadsStarted.fetch_add(1, std::memory_order_relaxed);
        decode(&AssetManager::workerLoadTexture, handle);

        return handle;
    }

    std::shared_ptr<AssetHandle> AssetManager::registerGeometry(const geometry::Mesh& mesh) {
        const std::string uri = "geometry://" + mesh.id;
        if (auto existing = getAsset(uri)) return existing;
        if (mesh.indices.size() > UINT32_MAX / sizeof(renderer::vertex)) return {};
        auto handle = std::make_shared<AssetHandle>();
        size_t id = 0;
        core::hash_combine(id, std::wstring(uri.begin(), uri.end()));
        handle->uri = uri;
        handle->id = id;
        handle->aabbMin = mesh.minimum;
        handle->aabbMax = mesh.maximum;
        GPUUploadTask task;
        task.handle = handle;
        task.vertexStride = sizeof(renderer::vertex);
        task.indexCount = static_cast<uint32_t>(mesh.indices.size());
        task.rawData.resize(mesh.indices.size() * sizeof(renderer::vertex));
        task.indexData.resize(mesh.indices.size() * sizeof(uint32_t));
        // Expand attribute seams only in the GPU copy. Keep the welded topology for CSG.
        using namespace DirectX;
        for (uint32_t i = 0; i < task.indexCount; i += 3) {
            const auto point = [&](unsigned j) { return XMLoadFloat3(&mesh.positions[mesh.indices[i+j]]); };
            const auto n = XMVector3Normalize(XMVector3Cross(XMVectorSubtract(point(1),point(0)),
                                                             XMVectorSubtract(point(2),point(0))));
            for (uint32_t j = i; j < i + 3; ++j) {
                renderer::vertex v{};
                v.color = {1,1,1,1};
                v.position = mesh.positions[mesh.indices[j]];
                if (!mesh.normalIndices.empty() && mesh.normalIndices[j] != UINT32_MAX)
                    v.normal = mesh.normals[mesh.normalIndices[j]];
                else XMStoreFloat3(&v.normal, n);
                if (!mesh.texcoordIndices.empty() && mesh.texcoordIndices[j] != UINT32_MAX) {
                    const auto& uv = mesh.texcoords[mesh.texcoordIndices[j]];
                    v.uv = {uv.x, uv.y};
                }
                v.tangent.x = 1;
                memcpy(task.rawData.data() + j * sizeof(v), &v, sizeof(v));
                memcpy(task.indexData.data() + j * sizeof(j), &j, sizeof(j));
            }
        }
        std::scoped_lock lock(cacheMutex, uploadMutex);
        auto result = assetCache.emplace(id, handle);
        if (!result.second) return result.first->second;
        handle->state = AssetState::UploadingGPU;
        uploadQueue.push_back(std::move(task));
        loadsStarted.fetch_add(1, std::memory_order_relaxed);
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

        loadsStarted.fetch_add(1, std::memory_order_relaxed);
        decode(&AssetManager::workerLoadGLTF, handle);

        return handle;
    }

    void AssetManager::workerLoadGLTF(std::string uri, std::shared_ptr<AssetHandle> handle) {
        std::string filepath = uri;
        const std::string prefix = "file://";
        if (uri.find(prefix) == 0) filepath = uri.substr(prefix.length());
        filepath = core::assetInput(filepath).string();

        cgltf_options options = {};
        cgltf_data* data = nullptr;

        if (cgltf_parse_file(&options, filepath.c_str(), &data) != cgltf_result_success ||
            cgltf_load_buffers(&options, data, filepath.c_str()) != cgltf_result_success) {
            std::cerr << "[AssetManager] Failed to load glTF: " << filepath << std::endl;
            handle->state = AssetState::Failed;
            if (data) cgltf_free(data);
            return;
        }

        if (cgltf_validate(data) != cgltf_result_success || data->meshes_count == 0 ||
            data->meshes[0].primitives_count == 0 ||
            data->meshes[0].primitives[0].type != cgltf_primitive_type_triangles) {
            cgltf_free(data);
            handle->state = AssetState::Failed;
            return;
        }

        cgltf_primitive* primitive = &data->meshes[0].primitives[0];

        std::vector<renderer::vertex> vertices;
        std::vector<uint32_t> indices;

        if (primitive->indices != nullptr) {
            size_t iCount = primitive->indices->count;
            indices.resize(iCount);
            for (size_t i = 0; i < iCount; ++i) {
                indices[i] = static_cast<uint32_t>(cgltf_accessor_read_index(primitive->indices, i));
            }
        }

        cgltf_accessor* posAcc = nullptr;
        cgltf_accessor* uvAcc = nullptr;
        cgltf_accessor* normAcc = nullptr;
        cgltf_accessor* tanAcc = nullptr;

        for (cgltf_size i = 0; i < primitive->attributes_count; ++i) {
            if (primitive->attributes[i].type == cgltf_attribute_type_position) posAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_texcoord) uvAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_normal) normAcc = primitive->attributes[i].data;
            else if (primitive->attributes[i].type == cgltf_attribute_type_tangent) tanAcc = primitive->attributes[i].data;
        }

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

                vertices[i].color = {1.0f, 1.0f, 1.0f, 1.0f};

                if (uvAcc) cgltf_accessor_read_float(uvAcc, i, &vertices[i].uv.x, 2);
                if (normAcc) cgltf_accessor_read_float(normAcc, i, &vertices[i].normal.x, 3);

                if (tanAcc) {
                    cgltf_accessor_read_float(tanAcc, i, &vertices[i].tangent.x, 3);
                } else {
                    vertices[i].tangent = { 1.0f, 0.0f, 0.0f };
                }
            }

            handle->aabbMin = { minX, minY, minZ };
            handle->aabbMax = { maxX, maxY, maxZ };
        }

        if (!primitive->indices) {
            indices.resize(vertices.size());
            std::iota(indices.begin(), indices.end(), 0u);
        }
        if (indices.empty() || indices.size() % 3 ||
            *std::max_element(indices.begin(), indices.end()) >= vertices.size()) {
            cgltf_free(data);
            handle->state = AssetState::Failed;
            return;
        }
        if (!tanAcc && !indices.empty() && uvAcc && normAcc) {
            for (size_t i = 0; i < indices.size(); i += 3) {
                uint32_t i0 = indices[i];
                uint32_t i1 = indices[i + 1];
                uint32_t i2 = indices[i + 2];

                auto& v0 = vertices[i0];
                auto& v1 = vertices[i1];
                auto& v2 = vertices[i2];

                float e1x = v1.position.x - v0.position.x;
                float e1y = v1.position.y - v0.position.y;
                float e1z = v1.position.z - v0.position.z;

                float e2x = v2.position.x - v0.position.x;
                float e2y = v2.position.y - v0.position.y;
                float e2z = v2.position.z - v0.position.z;

                float du1 = v1.uv.x - v0.uv.x;
                float dv1 = v1.uv.y - v0.uv.y;
                float du2 = v2.uv.x - v0.uv.x;
                float dv2 = v2.uv.y - v0.uv.y;

                float det = (du1 * dv2 - du2 * dv1);
                float f = (det == 0.0f) ? 0.0f : 1.0f / det;

                float tx = f * (dv2 * e1x - dv1 * e2x);
                float ty = f * (dv2 * e1y - dv1 * e2y);
                float tz = f * (dv2 * e1z - dv1 * e2z);

                v0.tangent.x += tx; v0.tangent.y += ty; v0.tangent.z += tz;
                v1.tangent.x += tx; v1.tangent.y += ty; v1.tangent.z += tz;
                v2.tangent.x += tx; v2.tangent.y += ty; v2.tangent.z += tz;
            }

            for (auto& v : vertices) {
                float nx = v.normal.x, ny = v.normal.y, nz = v.normal.z;
                float tx = v.tangent.x, ty = v.tangent.y, tz = v.tangent.z;

                float dotNT = nx * tx + ny * ty + nz * tz;

                tx -= nx * dotNT;
                ty -= ny * dotNT;
                tz -= nz * dotNT;

                float len = std::sqrt(tx * tx + ty * ty + tz * tz);
                if (len > 0.0001f) {
                    v.tangent.x = tx / len;
                    v.tangent.y = ty / len;
                    v.tangent.z = tz / len;
                } else {
                    v.tangent = { 1.0f, 0.0f, 0.0f };
                }
            }
        }

        cgltf_free(data);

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
#ifdef VOXEL_DX12_ONLY
        handle->previewVertices.reserve(vertices.size());
        for (const auto& v : vertices)
            handle->previewVertices.push_back({v.position.x, v.position.y, v.position.z});
        handle->previewIndices = std::move(indices);
#endif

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

                task.handle->texture->createTexture2DWithViews(
                    device->getNativeDevice(),
                    device->getAllocator(),
                    device->getRegistry(),
                    nullptr,
                    task.width, task.height,
                    fmt,
                    true,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    nullptr,
                    mipLevels,
                    task.isShared
                );

                const bool uploaded = stager->uploadTexture(
                    task.handle->texture.get(), task.rawData.data(),
                    task.width, task.height, task.channels);

                if (!uploaded) {
                    LOG_ERROR("[AssetManager] Upload of '{}' failed; the asset is marked failed.",
                              task.handle->uri);
                    task.handle->texture.reset();
                    task.handle->state = AssetState::Failed;
                    continue;
                }

                stager->generateMips(task.handle->texture.get());

                stager->submitAndWait();

                task.handle->textureIndex = task.handle->texture->getSrv().index;}
            else {
                auto vb = std::make_unique<rhi::gpuBuffer>();
                auto ib = std::make_unique<rhi::gpuBuffer>();

                vb->create(device->getAllocator(), task.rawData.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                ib->create(device->getAllocator(), task.indexData.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

                const bool uploaded = vb->getNative() && ib->getNative() &&
                    stager->uploadBuffer(vb.get(), task.rawData.data(), task.rawData.size()) &&
                    stager->uploadBuffer(ib.get(), task.indexData.data(), task.indexData.size());
                stager->submitAndWait();
                if (!uploaded) {
                    LOG_ERROR("[AssetManager] Mesh upload failed for '{}'.", task.handle->uri);
                    task.handle->state = AssetState::Failed;
                    continue;
                }

                rhi::bindlessRegistry* reg = device->getRegistry();
                rhi::bindlessIndex vIdx = reg->allocate();
                rhi::bindlessIndex iIdx = reg->allocate();

                uint32_t vertexCount = static_cast<uint32_t>(task.rawData.size() / task.vertexStride);
                reg->createSrvBuffer(device->getNativeDevice(), vb->getNative(), vertexCount, task.vertexStride, vIdx);
                reg->createSrvBuffer(device->getNativeDevice(), ib->getNative(), task.indexCount, sizeof(uint32_t), iIdx);

                task.handle->vertexBuffer = std::move(vb);
                task.handle->indexBuffer = std::move(ib);

                task.handle->vbView.BufferLocation = task.handle->vertexBuffer->getGpuAddress();
                task.handle->vbView.StrideInBytes = task.vertexStride;
                task.handle->vbView.SizeInBytes = static_cast<UINT>(task.rawData.size());

                task.handle->ibView.BufferLocation = task.handle->indexBuffer->getGpuAddress();
                task.handle->ibView.Format = DXGI_FORMAT_R32_UINT;
                task.handle->ibView.SizeInBytes = static_cast<UINT>(task.indexData.size());

                task.handle->indexCount = task.indexCount;

                task.handle->vbIndex = vIdx.index;
                task.handle->ibIndex = iIdx.index;
            }

            task.handle->state = AssetState::Ready;
            std::cout << "[AssetManager] Asset Ready: " << task.handle->uri << std::endl;
        }

#ifndef VOXEL_DX12_ONLY
        {
            std::lock_guard<std::mutex> lk(m_voxelPendingMutex);
            for (auto it = m_voxelPending.begin(); it != m_voxelPending.end(); ) {
                auto& req = it->second;

                if (req.handle->state.load() == AssetState::Ready) {
                    req.voxelizer->voxelizeHeightmap(req.heightmapTex, req.opts);
                    it = m_voxelPending.erase(it);
                }
                else if (req.handle->state.load() == AssetState::Failed) {
                    it = m_voxelPending.erase(it);
                }
                else {
                    ++it;
                }
            }
        }
#endif
    }

    AssetLoadProgress AssetManager::loadProgress() const {
        AssetLoadProgress progress;
        progress.started = loadsStarted.load(std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(cacheMutex));
            for (const auto& [id, handle] : assetCache) {
                (void)id;
                if (!handle) continue;

                const AssetState state = handle->state.load(std::memory_order_acquire);
                if (state == AssetState::LoadingCPU || state == AssetState::UploadingGPU) {
                    ++progress.inFlight;
                }
            }
        }

        return progress;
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
        loadsStarted.fetch_add(1, std::memory_order_relaxed);
        decode(&AssetManager::workerLoadHeightmap, handle, width, height);
        return handle;
    }

    std::pair<float,float> AssetManager::normalizeHeightSamples(std::vector<float>& data) {
        if (data.empty()) return {};
        const auto range = std::minmax_element(data.begin(), data.end());
        const float low = *range.first, high = *range.second;
        for (auto& sample : data)
            sample = high == low ? 0.0f : (sample - low) / (high - low);
        return {low,high};
    }

    void AssetManager::workerLoadHeightmap(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t width, uint32_t height) {
        std::string filepath = uri;
        const std::string prefix = "file://";
        if (uri.find(prefix) == 0) filepath = uri.substr(prefix.length());
        filepath = core::assetInput(filepath).string();

        std::ifstream file(filepath, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            std::cerr << "[AssetManager] Failed to open heightmap: " << filepath << std::endl;
            handle->state = AssetState::Failed;
            return;
        }

        size_t fileSize = file.tellg();
        file.seekg(0);

        std::vector<float> heightData(width * height);
        if (fileSize != heightData.size() * sizeof(float) ||
            !file.read(reinterpret_cast<char*>(heightData.data()), fileSize)) {
            handle->state = AssetState::Failed;
            return;
        }
        const auto [minH,maxH] = normalizeHeightSamples(heightData);

        handle->aabbMin = { 0.0f, minH, 0.0f };
        handle->aabbMax = { 0.0f, maxH, 0.0f };

        GPUUploadTask task;
        task.handle = handle;
        task.isTexture = true;
        task.isShared = true;
        task.width = width;
        task.height = height;
        task.channels = 4;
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
        loadsStarted.fetch_add(1, std::memory_order_relaxed);
        decode(&AssetManager::workerCreateGrid, handle, sizeX, sizeZ, width, depth);
        return handle;
    }

    void AssetManager::workerCreateGrid(std::string , std::shared_ptr<AssetHandle> handle, uint32_t sizeX, uint32_t sizeZ, float width, float depth) {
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

#ifndef VOXEL_DX12_ONLY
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
#endif
}
