#pragma once
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <atomic>

#include "core/iAssetSource.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h"

#include "compute/svo/voxelizer.h"

namespace core {

    enum class AssetState {
        Unloaded,
        LoadingCPU,  
        UploadingGPU,
        Ready,       
        Failed       
    };

    struct AssetHandle {
        std::string uri; // ("file://textures/rock.png")
        uint64_t id;
        std::atomic<AssetState> state{AssetState::Unloaded};

        DirectX::XMFLOAT3 aabbMin = { 3.402823466e+38F,  3.402823466e+38F,  3.402823466e+38F}; // FLT_MAX
        DirectX::XMFLOAT3 aabbMax = {-3.402823466e+38F, -3.402823466e+38F, -3.402823466e+38F}; // -FLT_MAX
        
        std::atomic<uint32_t> textureIndex{0}; 
        std::atomic<uint32_t> vbIndex{0};
        std::atomic<uint32_t> ibIndex{0};
        uint32_t indexCount = 0;

        D3D12_VERTEX_BUFFER_VIEW vbView{};
        D3D12_INDEX_BUFFER_VIEW ibView{};

        std::unique_ptr<rhi::gpuTexture> texture;
        std::unique_ptr<rhi::gpuBuffer> vertexBuffer;
        std::unique_ptr<rhi::gpuBuffer> indexBuffer;

        ~AssetHandle() {
            if (texture) texture->destroy();
            if (vertexBuffer) vertexBuffer->destroy();
            if (indexBuffer) indexBuffer->destroy();
        }
    };

    struct VoxelizationRequest {
        std::shared_ptr<AssetHandle>  handle;
        compute::svo::Voxelizer* voxelizer;
        compute::svo::VoxelizeOptions opts;
        CUtexObject                   heightmapTex;
    };

    struct GPUUploadTask {
        std::shared_ptr<AssetHandle> handle;
        bool isTexture = false;
        bool isShared = false;
        
        // for textures
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t channels = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        
        // for meshes
        uint32_t vertexStride = 0;
        uint32_t indexCount = 0;
        
        std::vector<uint8_t> rawData;
        std::vector<uint8_t> indexData;
    };

    class AssetManager : public IAssetSource {
    private:
        rhi::graphicsDevice* device;
        rhi::stagingManager* stager;

        std::unordered_map<uint64_t, std::shared_ptr<AssetHandle>> assetCache;
        std::mutex cacheMutex;

        std::unordered_map<uint64_t, VoxelizationRequest> m_voxelPending;
        std::mutex m_voxelPendingMutex;

        std::vector<GPUUploadTask> uploadQueue;
        std::mutex uploadMutex;

        uint32_t fallbackTextureIndex = 0;

        void workerLoadTexture(std::string uri, std::shared_ptr<AssetHandle> handle);
        void workerLoadGLTF(std::string uri, std::shared_ptr<AssetHandle> handle);
        void workerLoadHeightmap(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t width, uint32_t height);
        void workerCreateGrid(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t sizeX, uint32_t sizeZ, float width, float depth);

    public:
        void initialize(rhi::graphicsDevice* dev, rhi::stagingManager* st, uint32_t fallbackTexIdx);
        void destroy();

        void setFallbackTextureIndex(uint32_t index) {
            fallbackTextureIndex = index;
        }

        // What to sample while a texture is still streaming, and for a material
        // slot that names no texture at all. MaterialLibrary needs it to bake a
        // MaterialData without going back through getAsset("sys://...") on every
        // draw.
        uint32_t getFallbackTextureIndex() const {
            return fallbackTextureIndex;
        }
        
        void update(); 
        void garbageCollect();

        std::shared_ptr<AssetHandle> registerProceduralAsset(
            const std::string& uri,
            std::unique_ptr<rhi::gpuTexture> texture,
            uint32_t texBindlessIndex,
            std::unique_ptr<rhi::gpuBuffer> vb = nullptr,
            std::unique_ptr<rhi::gpuBuffer> ib = nullptr,
            uint32_t vbIndex = 0,
            uint32_t ibIndex = 0,
            uint32_t indexCount = 0
        );
        
        std::shared_ptr<AssetHandle> getAsset(const std::string& uri);

        std::shared_ptr<AssetHandle> loadTextureAsync(const std::string& uri);
        std::shared_ptr<AssetHandle> loadMeshAsync(const std::string& uri);
        std::shared_ptr<AssetHandle> loadHeightmapAsync(const std::string& uri, uint32_t width, uint32_t height);
        std::shared_ptr<AssetHandle> loadGridAsync(const std::string& uri, uint32_t sizeX, uint32_t sizeZ, float width, float depth);

        std::vector<uint8_t> readRawBytesSync(const std::wstring& path) override;

        void requestVoxelization(
            std::shared_ptr<AssetHandle>  handle,
            compute::svo::Voxelizer* voxelizer,
            CUtexObject                   heightmapTex,
            compute::svo::VoxelizeOptions opts
        );
    };
}